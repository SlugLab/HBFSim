#include "graph_replay.hpp"

#include <algorithm>
#include <cstring>

namespace hbfsim::graph_replay {
namespace gl = hbfsim::graph_launches;

std::vector<void*> KernelNode::arguments()
{
    std::vector<void*> pointers;
    pointers.reserve(offsets.size());
    for (const auto offset : offsets) pointers.push_back(bytes.data() + offset);
    return pointers;
}

namespace {

// The argument buffer of a launch's 'extra' list.
bool packed(void* const* extra, const std::byte*& buffer, std::size_t& size)
{
    const void* data = nullptr;
    const std::size_t* length = nullptr;
    for (std::size_t i = 0; i < 32 && extra[i] != CU_LAUNCH_PARAM_END; i += 2) {
        if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) data = extra[i + 1];
        if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE) length = static_cast<const std::size_t*>(extra[i + 1]);
    }
    if (data == nullptr || length == nullptr) return false;
    buffer = static_cast<const std::byte*>(data);
    size = *length;
    return true;
}

}  // namespace

KernelNode copy_node(CUgraphNode node, const CUDA_KERNEL_NODE_PARAMS& p, Driver driver, const ParameterSizes& sizes)
{
    KernelNode k;
    k.node = node;
    k.function = p.func;
    if (k.function == nullptr && p.kern != nullptr) {
        const auto get = reinterpret_cast<decltype(&cuKernelGetFunction)>(driver("cuKernelGetFunction"));
        if (get == nullptr || get(&k.function, p.kern) != CUDA_SUCCESS) k.function = nullptr;
    }
    k.grid = {p.gridDimX, p.gridDimY, p.gridDimZ};
    k.block = {p.blockDimX, p.blockDimY, p.blockDimZ};
    k.shared_memory = p.sharedMemBytes;
    const auto layout = k.function != nullptr ? sizes(k.function) : std::nullopt;
    if (!layout) return k;
    std::size_t end = 0;
    for (const auto& [offset, size] : *layout) end = std::max(end, offset + size);
    k.bytes.resize(end);
    const std::byte* buffer = nullptr;
    std::size_t length = 0;
    const bool whole = p.kernelParams == nullptr && p.extra != nullptr && packed(p.extra, buffer, length);
    for (std::size_t i = 0; i < layout->size(); ++i) {
        const auto [offset, size] = (*layout)[i];
        const void* from = nullptr;
        if (p.kernelParams != nullptr) from = p.kernelParams[i];
        else if (whole && offset + size <= length) from = buffer + offset;
        if (from == nullptr) return k;
        std::memcpy(k.bytes.data() + offset, from, size);
        k.offsets.push_back(offset);
    }
    k.readable = true;
    return k;
}

Contents read_graph(Driver driver, CUgraph graph, const ParameterSizes& sizes)
{
    const auto list = reinterpret_cast<decltype(&cuGraphGetNodes)>(driver("cuGraphGetNodes"));
    const auto type_of = reinterpret_cast<decltype(&cuGraphNodeGetType)>(driver("cuGraphNodeGetType"));
    const auto params_of = reinterpret_cast<decltype(&cuGraphKernelNodeGetParams)>(driver("cuGraphKernelNodeGetParams_v2"));
    const auto child_of = reinterpret_cast<decltype(&cuGraphChildGraphNodeGetGraph)>(driver("cuGraphChildGraphNodeGetGraph"));
    Contents c;
    if (list == nullptr || type_of == nullptr || params_of == nullptr || child_of == nullptr) return c;
    std::vector<CUgraph> open{graph};
    while (!open.empty()) {
        const auto g = open.back();
        open.pop_back();
        std::size_t count = 0;
        if (list(g, nullptr, &count) != CUDA_SUCCESS) return c;
        std::vector<CUgraphNode> nodes(count);
        if (count != 0 && list(g, nodes.data(), &count) != CUDA_SUCCESS) return c;
        c.nodes += count;
        for (const auto node : nodes) {
            CUgraphNodeType type{};
            if (type_of(node, &type) != CUDA_SUCCESS) return c;
            if (type == CU_GRAPH_NODE_TYPE_KERNEL) {
                CUDA_KERNEL_NODE_PARAMS p{};
                if (params_of(node, &p) != CUDA_SUCCESS) return c;
                c.kernels.push_back(copy_node(node, p, driver, sizes));
            } else if (type == CU_GRAPH_NODE_TYPE_GRAPH) {
                CUgraph child = nullptr;
                if (child_of(node, &child) != CUDA_SUCCESS) return c;
                open.push_back(child);
            } else if (type == CU_GRAPH_NODE_TYPE_CONDITIONAL) {
                c.conditional = true;
            }
        }
    }
    c.complete = true;
    return c;
}

bool Numbering::fail(std::string why)
{
    failure_ = std::move(why);
    return false;
}

std::optional<std::uint64_t> Numbering::launch_id()
{
    const auto launch = call<decltype(&cuLaunchKernel)>("cuLaunchKernel");
    const auto wait = call<decltype(&cuStreamSynchronize)>("cuStreamSynchronize");
    void* arguments[] = {&id_};
    *static_cast<volatile std::uint64_t*>(id_) = 0;
    if (launch(launch_id_, 1, 1, 1, 1, 1, 1, 0, stream_, arguments, nullptr) != CUDA_SUCCESS ||
        wait(stream_) != CUDA_SUCCESS)
        return std::nullopt;
    const auto id = *static_cast<volatile std::uint64_t*>(id_);
    return id != 0 ? std::optional{id} : std::nullopt;
}

bool Numbering::prepare()
{
    if (checked_) return true;
    if (number_ == nullptr || launch_id_ == nullptr) return fail("the module has no numbering kernel");
    for (const char* name : {"cuLaunchKernel", "cuStreamSynchronize", "cuStreamCreate", "cuMemAlloc_v2", "cuMemsetD8_v2",
                             "cuMemAllocHost_v2", "cuMemcpyHtoD_v2", "cuMemcpyDtoH_v2", "cuGraphCreate", "cuGraphDestroy",
                             "cuGraphAddKernelNode_v2", "cuGraphAddDependencies_v2", "cuGraphGetRootNodes", "cuGraphGetNodes",
                             "cuGraphNodeGetType", "cuGraphKernelNodeGetParams_v2", "cuGraphKernelNodeSetParams_v2",
                             "cuGraphDestroyNode", "cuGraphInstantiateWithParams", "cuGraphLaunch", "cuGraphExecDestroy",
                             "cuCtxSynchronize"}) {
        if (driver_(name) == nullptr) return fail(std::string("the driver has no ") + name);
    }
    if (table_ == 0) {
        CUdeviceptr table = 0;
        if (call<CUresult (*)(CUdeviceptr*, std::size_t)>("cuMemAlloc_v2")(&table, sizeof(gl::Table)) != CUDA_SUCCESS)
            return fail("no GPU memory for the table of graph launches");
        table_ = table;
    }
    if (call<CUresult (*)(CUdeviceptr, unsigned char, std::size_t)>("cuMemsetD8_v2")(table_, 0, sizeof(gl::Table)) != CUDA_SUCCESS ||
        (stream_ == nullptr && call<decltype(&cuStreamCreate)>("cuStreamCreate")(&stream_, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) ||
        (id_ == nullptr && call<CUresult (*)(void**, std::size_t)>("cuMemAllocHost_v2")(reinterpret_cast<void**>(&id_), 64) != CUDA_SUCCESS))
        return fail("cannot set up the table of graph launches");
    return check_driver();
}

// The numbers rely on what the driver does with %gridid. Two nodes, replayed
// twice: each must have a %gridid of its own, between those of the launches
// around the instantiation, and keep it.
bool Numbering::check_driver()
{
    CUgraph graph = nullptr;
    CUgraphExec exec = nullptr;
    if (call<decltype(&cuGraphCreate)>("cuGraphCreate")(&graph, 0) != CUDA_SUCCESS) return fail("cuGraphCreate failed");
    CUgraphNode node = nullptr;
    bool good = true;
    std::uint64_t* out[2] = {id_ + 2, id_ + 3};
    for (auto& word : out) {
        CUDA_KERNEL_NODE_PARAMS p{};
        void* arguments[] = {&word};
        p.func = launch_id_;
        p.gridDimX = p.gridDimY = p.gridDimZ = p.blockDimX = p.blockDimY = p.blockDimZ = 1;
        p.kernelParams = arguments;
        const auto before = node;
        good = good && call<decltype(&cuGraphAddKernelNode)>("cuGraphAddKernelNode_v2")(
                           &node, graph, before != nullptr ? &before : nullptr, before != nullptr ? 1 : 0, &p) == CUDA_SUCCESS;
    }
    std::uint64_t seen[2][2]{};
    CUDA_GRAPH_INSTANTIATE_PARAMS how{};
    const auto first = good ? launch_id() : std::nullopt;
    good = good && first &&
           call<decltype(&cuGraphInstantiateWithParams)>("cuGraphInstantiateWithParams")(&exec, graph, &how) == CUDA_SUCCESS;
    const auto last = good ? launch_id() : std::nullopt;
    for (auto& replay : seen) {
        good = good && last && call<decltype(&cuGraphLaunch)>("cuGraphLaunch")(exec, stream_) == CUDA_SUCCESS &&
               call<decltype(&cuStreamSynchronize)>("cuStreamSynchronize")(stream_) == CUDA_SUCCESS;
        for (int i = 0; i < 2; ++i) replay[i] = *static_cast<volatile std::uint64_t*>(out[i]);
    }
    if (exec != nullptr) (void)call<decltype(&cuGraphExecDestroy)>("cuGraphExecDestroy")(exec);
    (void)call<decltype(&cuGraphDestroy)>("cuGraphDestroy")(graph);
    if (!good) return fail("the driver refused a graph of two launch-id kernels");
    for (int i = 0; i < 2; ++i) {
        if (seen[0][i] <= *first || seen[0][i] >= *last || seen[1][i] != seen[0][i])
            return fail("this driver does not give the nodes of a graph fixed launch numbers");
    }
    if (seen[0][0] == seen[0][1]) return fail("this driver gives several nodes of a graph the same launch number");
    checked_ = true;
    return true;
}

// Finds a slot of Table::graphs. Those of destroyed graphs are used again once
// nothing of them can run any more.
std::optional<std::uint32_t> Numbering::take_slot()
{
    if (graphs_.size() < gl::kGraphs) {
        graphs_.push_back({});
        return static_cast<std::uint32_t>(graphs_.size() - 1);
    }
    const auto unused = [&]() -> std::optional<std::uint32_t> {
        for (std::uint32_t i = 0; i < graphs_.size(); ++i)
            if (graphs_[i].count == 0 && std::ranges::find(released_, i) == released_.end()) return i;
        return std::nullopt;
    };
    if (const auto slot = unused()) return slot;
    if (released_.empty() || call<decltype(&cuCtxSynchronize)>("cuCtxSynchronize")() != CUDA_SUCCESS) return std::nullopt;
    for (const auto i : released_) graphs_[i] = {};
    released_.clear();
    return unused();
}

// Moves the context's launch counter on until the graph's nodes will share no
// entry of the table with another graph's.
bool Numbering::make_room(std::size_t nodes)
{
    const auto launch = call<decltype(&cuLaunchKernel)>("cuLaunchKernel");
    // Some more: the driver takes a number or two for itself.
    const std::uint64_t count = nodes + nodes / 4 + 64;
    if (count >= gl::kEntries / 2) return fail("the graph has too many nodes to be numbered");
    for (int round = 0; round < 8; ++round) {
        const auto now = launch_id();
        if (!now) return fail("the launch-id kernel failed");
        const gl::Nodes wanted{*now + 1, static_cast<std::uint32_t>(count), 0};
        std::uint64_t skip = 0;
        for (const auto& other : graphs_) {
            if (gl::share_entries(wanted, other))
                skip = std::max<std::uint64_t>(skip, gl::index_of(other.first + other.count - wanted.first));
        }
        if (skip == 0) return true;
        if (skip > gl::kEntries / 2) return fail("the graphs of this context have too many nodes to be numbered");
        void* arguments[] = {&id_};
        for (std::uint64_t i = 0; i < skip; ++i) {
            if (launch(launch_id_, 1, 1, 1, 1, 1, 1, 0, stream_, arguments, nullptr) != CUDA_SUCCESS)
                return fail("the launch-id kernel failed");
        }
    }
    return fail("the graphs of this context have too many nodes to be numbered");
}

bool Numbering::add(CUgraph graph, std::uint32_t slot, Added& added)
{
    CUDA_KERNEL_NODE_PARAMS p{};
    void* arguments[] = {&table_, &slot};
    p.func = number_;
    p.gridDimX = p.gridDimY = p.gridDimZ = p.blockDimY = p.blockDimZ = 1;
    p.blockDimX = 256;
    p.kernelParams = arguments;
    // A graph that owns memory cannot lose a node again: it has one already.
    std::size_t count = 0;
    const auto roots_of = call<decltype(&cuGraphGetRootNodes)>("cuGraphGetRootNodes");
    if (roots_of(graph, nullptr, &count) != CUDA_SUCCESS || count == 0) return fail("cannot read the graph's root nodes");
    std::vector<CUgraphNode> roots(count);
    if (roots_of(graph, roots.data(), &count) != CUDA_SUCCESS) return fail("cannot read the graph's root nodes");
    if (count == 1) {
        CUgraphNodeType type{};
        CUDA_KERNEL_NODE_PARAMS root{};
        if (call<decltype(&cuGraphNodeGetType)>("cuGraphNodeGetType")(roots[0], &type) == CUDA_SUCCESS &&
            type == CU_GRAPH_NODE_TYPE_KERNEL &&
            call<decltype(&cuGraphKernelNodeGetParams)>("cuGraphKernelNodeGetParams_v2")(roots[0], &root) == CUDA_SUCCESS &&
            root.func == number_) {
            added = {roots[0], false};
            return call<decltype(&cuGraphKernelNodeSetParams)>("cuGraphKernelNodeSetParams_v2")(roots[0], &p) == CUDA_SUCCESS ||
                   fail("cannot change the graph's numbering node");
        }
    }
    CUgraphNode node = nullptr;
    if (call<decltype(&cuGraphAddKernelNode)>("cuGraphAddKernelNode_v2")(&node, graph, nullptr, 0, &p) != CUDA_SUCCESS)
        return fail("cannot add the numbering node to the graph");
    added = {node, true};
    const std::vector<CUgraphNode> from(roots.size(), node);
    if (call<decltype(&cuGraphAddDependencies)>("cuGraphAddDependencies_v2")(graph, from.data(), roots.data(), nullptr,
                                                                          roots.size()) != CUDA_SUCCESS) {
        remove(added);
        return fail("cannot put the numbering node before the graph's other nodes");
    }
    return true;
}

void Numbering::remove(const Added& added)
{
    if (added.own) (void)call<decltype(&cuGraphDestroyNode)>("cuGraphDestroyNode")(added.node);
}

bool Numbering::instantiate(CUgraph graph, const Contents& contents, const std::function<bool()>& make, Graph& numbered,
                            bool& made)
{
    made = false;
    if (!prepare() || !make_room(contents.nodes)) return false;
    const auto slot = take_slot();
    if (!slot) return fail("too many graphs");
    Added added;
    if (!add(graph, *slot, added)) return false;
    const auto before = launch_id();
    made = before && make();
    const auto after = made ? launch_id() : std::nullopt;
    remove(added);
    if (!made) return fail(before ? "the graph could not be instantiated" : "the launch-id kernel failed");
    // Nodes that are no kernels may take a number, too.
    if (!after || *after - *before <= contents.kernels.size() || *after - *before > gl::kEntries / 2)
        return fail("the launch numbers of the graph's nodes are not known");
    const gl::Nodes ids{*before + 1, static_cast<std::uint32_t>(*after - *before - 1), 0};
    if (std::ranges::any_of(graphs_, [&](const auto& other) { return gl::share_entries(ids, other); }))
        return fail("the launch numbers of the graph's nodes are in use");
    if (call<CUresult (*)(CUdeviceptr, const void*, std::size_t)>("cuMemcpyHtoD_v2")(
            table_ + offsetof(gl::Table, graphs) + *slot * sizeof(ids), &ids, sizeof(ids)) != CUDA_SUCCESS)
        return fail("cannot write the table of graph launches");
    graphs_[*slot] = ids;
    last_ = *after;
    numbered.slot = *slot;
    return true;
}

bool Numbering::update(CUgraph graph, const Graph& numbered, const std::function<bool()>& make, bool& made)
{
    made = false;
    if (!numbered.numbered()) return fail("the executable graph is not numbered");
    Added added;
    if (!add(graph, numbered.slot, added)) return false;
    made = make();
    remove(added);
    return made || fail("the graph could not be updated");
}

void Numbering::release(Graph& numbered)
{
    if (numbered.numbered()) released_.push_back(numbered.slot);
    numbered = {};
}

gl::View Numbering::view() const
{
    if (last_ == 0) return {};
    return {table_ + offsetof(gl::Table, entries), last_};
}

std::pair<std::uint64_t, std::uint64_t> Numbering::replays() const
{
    std::uint64_t words[3]{};
    if (table_ == 0 || call<CUresult (*)(void*, CUdeviceptr, std::size_t)>("cuMemcpyDtoH_v2")(words, table_, sizeof(words)) != CUDA_SUCCESS)
        return {};
    return {words[1], words[2]};
}

bool Numbering::set_sequence(std::uint64_t sequence)
{
    return prepare() && call<CUresult (*)(CUdeviceptr, const void*, std::size_t)>("cuMemcpyHtoD_v2")(
                            table_ + offsetof(gl::Table, sequence), &sequence, sizeof(sequence)) == CUDA_SUCCESS;
}

}  // namespace hbfsim::graph_replay
