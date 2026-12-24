// GPU check of launches from CUDA graphs (include/hbfsim/graph_launches.hpp,
// src/cuda_runtime/graph_replay.hpp): each replay of a graph must model what the
// same launches by the application do. Pages claimed, waits, cache hits and
// outputs are compared launch by launch, for the in-kernel wait on a plain pool
// and behind the HBM cache, the computed stall and the settle rule.
// Run: flock <lock> <build>/tests/gpu/graph_live_test
// Exit 0 pass, 1 fail, 77 no CUDA device.
#include "transform.hpp"
#include "graph_replay.hpp"

#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_settle.hpp>
#include <hbfsim/graph_launches.hpp>

#include <cuda.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "settle_live_fixture.hpp"
#include "shared_pool_service.hpp"

#include <unistd.h>

namespace {

using namespace settle_live;
namespace fs = hbfsim::fast_settle;
namespace gl = hbfsim::graph_launches;
namespace gr = hbfsim::graph_replay;

int failures = 0;
void expect(bool ok, const std::string& what)
{
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

const Pool kPool{20'000, 1'536'000'000'000ULL};
constexpr unsigned kBlocks = 64, kThreads = 256, kWarps = kBlocks * kThreads / 32;

void* driver(const char* name)
{
    static void* library = dlopen("libcuda.so.1", RTLD_NOW);
    return dlsym(library, name);
}
std::optional<std::vector<std::pair<std::size_t, std::size_t>>> sizes(CUfunction function)
{
    std::vector<std::pair<std::size_t, std::size_t>> all;
    std::size_t offset = 0, size = 0;
    while (cuFuncGetParamInfo(function, all.size(), &offset, &size) == CUDA_SUCCESS) all.emplace_back(offset, size);
    return all;
}

// The numbering of the context, with the module that holds its kernels.
struct Runtime {
    CUmodule module{};
    CUfunction prefetch{}, routed{};
    std::unique_ptr<gr::Numbering> numbering;
    Runtime()
    {
        const auto ptx = read_file(HBFSIM_PREFETCH_LIVE_PTX);
        ck(cuModuleLoadData(&module, ptx.c_str()), "load the runtime's kernels");
        CUfunction number{}, id{};
        ck(cuModuleGetFunction(&number, module, "__hbfsim_graph_number_v1"), "numbering kernel");
        ck(cuModuleGetFunction(&id, module, "__hbfsim_launch_id_v1"), "launch-id kernel");
        ck(cuModuleGetFunction(&prefetch, module, "__hbfsim_prefetch_kernel_v1"), "prefetch kernel");
        ck(cuModuleGetFunction(&routed, module, "__hbfsim_prefetch_routed_v1"), "routed prefetch kernel");
        numbering = std::make_unique<gr::Numbering>(driver, number, id);
    }
    // Binds the module and the fixture's as the launch gate does.
    void bind(Fixture& f)
    {
        f.put(module, "__hbfsim_control", static_cast<unsigned long long>(f.control));
        f.put(module, "__hbfsim_control_generation", static_cast<unsigned long long>(kGeneration));
        const unsigned long long cache[3] = {0, 0, 0};
        f.put(module, "__hbfsim_device_state_cache", cache);
        if (f.waits) {
            CUdeviceptr from{};
            std::size_t bytes{};
            fs::WaitView view{};
            ck(cuModuleGetGlobal(&from, &bytes, f.settled, fs::kWaitViewSymbol), "view");
            ck(cuMemcpyDtoH(&view, from, sizeof(view)), "read view");
            f.put(module, fs::kWaitViewSymbol, view);
        }
        publish(f);
    }
    void publish(Fixture& f)
    {
        f.put(module, gl::kViewSymbol, numbering->view());
        f.put(f.settled, gl::kViewSymbol, numbering->view());
    }
    // numbered false: the graph as the driver replays it.
    CUgraphExec instantiate(Fixture& f, CUgraph graph, bool numbered = true, gr::Numbering::Graph* slot = nullptr)
    {
        CUgraphExec exec{};
        CUDA_GRAPH_INSTANTIATE_PARAMS how{};
        const auto make = [&] { return cuGraphInstantiateWithParams(&exec, graph, &how) == CUDA_SUCCESS; };
        if (!numbered) {
            ck(make() ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN, "instantiate");
            return exec;
        }
        const auto contents = gr::read_graph(driver, graph, sizes);
        expect(contents.complete && !contents.conditional, "the graph can be read");
        gr::Numbering::Graph own;
        bool made = false;
        const bool ok = numbering->instantiate(graph, contents, make, slot != nullptr ? *slot : own, made);
        expect(ok && made, "numbering: " + numbering->failure());
        publish(f);
        return exec;
    }
};

struct Node {
    const char* kernel;
    unsigned blocks, threads;
    unsigned first_page;       // of the data the kernel reads
    std::vector<unsigned> between;  // arguments between data and out
    unsigned pages;            // it claims
};

// Launches of a list of kernels, each with an output of its own.
struct Program {
    Fixture& f;
    std::vector<Node> nodes;
    std::vector<CUdeviceptr> data, out;
    Program(Fixture& fixture, std::vector<Node> list) : f(fixture), nodes(std::move(list))
    {
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            data.push_back(f.data + std::uint64_t{nodes[i].first_page} * kPage);
            out.push_back(f.out + i * std::uint64_t{kBlocks} * kThreads * 4);
        }
    }
    std::vector<void*> arguments(std::size_t i)
    {
        std::vector<void*> a{&data[i]};
        for (auto& word : nodes[i].between) a.push_back(&word);
        a.push_back(&out[i]);
        return a;
    }
    void launch(std::size_t i, CUstream stream, bool native = false)
    {
        CUfunction kernel{};
        ck(cuModuleGetFunction(&kernel, native ? f.native : f.settled, nodes[i].kernel), nodes[i].kernel);
        auto a = arguments(i);
        ck(cuLaunchKernel(kernel, nodes[i].blocks, 1, 1, nodes[i].threads, 1, 1, 0, stream, a.data(), nullptr), nodes[i].kernel);
    }
    void launch_all(CUstream stream, bool native = false)
    {
        for (std::size_t i = 0; i < nodes.size(); ++i) launch(i, stream, native);
    }
    std::vector<unsigned> output()
    {
        std::vector<unsigned> all(nodes.size() * kBlocks * kThreads);
        ck(cuMemcpyDtoH(all.data(), f.out, all.size() * 4), "read out");
        ck(cuMemsetD32(f.out, 0, all.size()), "clear out");
        return all;
    }
    [[nodiscard]] std::uint64_t pages() const
    {
        std::uint64_t sum = 0;
        for (const auto& n : nodes) sum += n.pages;
        return sum;
    }
    CUgraph capture(CUstream stream, const std::function<void()>& launches)
    {
        CUgraph graph{};
        ck(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "begin capture");
        launches();
        ck(cuStreamEndCapture(stream, &graph), "end capture");
        return graph;
    }
};

struct Sums {
    std::uint64_t pages, launches, delay_ns, critical_ns, hits, inflight, misses, evictions;
};
Sums sums(Fixture& f)
{
    ck(cuCtxSynchronize(), "synchronize");
    const auto t = f.totals();
    DeviceTimingState s{};
    ck(cuMemcpyDtoH(&s, f.state, sizeof(s)), "read state");
    const auto c = f.pool_counters();
    return {t.pages, t.launches, t.delay_ns, s.critical_wait_ns, c.cache_hits, c.cache_inflight_hits, c.cache_misses, c.cache_evictions};
}
Sums operator-(const Sums& a, const Sums& b)
{
    return {a.pages - b.pages, a.launches - b.launches, a.delay_ns - b.delay_ns, a.critical_ns - b.critical_ns, a.hits - b.hits,
            a.inflight - b.inflight, a.misses - b.misses, a.evictions - b.evictions};
}
Sums during(Fixture& f, const std::function<void()>& run)
{
    const auto before = sums(f);
    run();
    return sums(f) - before;
}
void show(const std::string& name, const Sums& s)
{
    std::printf("%-34s %2llu launches %6llu pages, delay %8.2f us, critical %8.2f us, hits %llu, in flight %llu, misses %llu\n",
                name.c_str(), static_cast<unsigned long long>(s.launches), static_cast<unsigned long long>(s.pages), s.delay_ns / 1e3,
                s.critical_ns / 1e3, static_cast<unsigned long long>(s.hits), static_cast<unsigned long long>(s.inflight),
                static_cast<unsigned long long>(s.misses));
    std::fflush(stdout);
}
bool near(double a, double b, double share, double slack_us) { return std::fabs(a - b) <= share * std::max(a, b) + slack_us * 1e3; }

std::vector<Node> settle_nodes()
{
    return {{"settle_chain", kBlocks, kThreads, 0, {4}, 4 * kWarps},
            {"settle_chain", kBlocks, kThreads, 0, {4}, 4 * kWarps},  // the same pages again
            {"settle_waves", kBlocks, kThreads, 2048, {}, kWarps},
            {"settle_shared", kBlocks, kThreads, 1000, {}, kWarps / 32}};
}

// Replays of one graph, single and mixed with launches by the application.
// least_us: the wait that the dependent reads of all launches add up to, less a
// margin for what overlaps with the kernels' own time.
void check_replays(Runtime& r, const std::string& name, const hbfsim::ptx::TransformRequest& request, std::uint32_t sets,
                   std::uint32_t stacks, double least_us, const std::vector<Node>& nodes)
{
    Fixture f(request);
    f.cache_sets = sets;
    f.cache_ways = 16;
    Pool pool = kPool;
    pool.interleaved_stacks = stacks;
    if (sets != 0) {
        pool.link_bandwidth = 48'000'000'000ULL;
        pool.link_rtt_ns = 300;
    }
    Program p(f, nodes);
    CUstream stream{};
    ck(cuStreamCreate(&stream, 0), "stream");
    const auto configure = [&](const Pool& with, bool zero) {
        (void)f.configure(with, zero, fs::Mode::Apply, {{0, kDataPages}});
        r.bind(f);
    };
    configure(pool, false);
    p.launch_all(stream, true);
    ck(cuCtxSynchronize(), "synchronize");
    const auto native = p.output();
    const auto graph = p.capture(stream, [&] { p.launch_all(stream); });
    const auto exec = r.instantiate(f, graph);
    const auto replay = [&](CUstream s) { ck(cuGraphLaunch(exec, s), "replay"); };

    // Launch by launch, from the same start (cold cache).
    std::vector<Sums> eager, replayed;
    configure(pool, false);
    for (int i = 0; i < 6; ++i) {
        eager.push_back(during(f, [&] { p.launch_all(stream); }));
        expect(p.output() == native, name + ": output of the launches");
    }
    configure(pool, false);
    for (int i = 0; i < 6; ++i) {
        replayed.push_back(during(f, [&] { replay(stream); }));
        expect(p.output() == native, name + ": output of the replays");
    }
    show(name + ", launches", eager[1]);
    show(name + ", replay", replayed[1]);
    for (std::size_t i = 0; i < eager.size(); ++i) {
        const auto& a = eager[i];
        const auto& b = replayed[i];
        const auto which = name + ", replay " + std::to_string(i);
        expect(b.launches == a.launches && a.launches == nodes.size(), which + ": launches");
        expect(b.pages == a.pages && (sets != 0 || a.pages == p.pages()), which + ": pages");
        expect(b.hits + b.inflight == a.hits + a.inflight && b.misses == a.misses && b.evictions == a.evictions, which + ": cache");
        expect(near(b.delay_ns, a.delay_ns, 0.06, 3), which + ": delay");
        expect(near(b.critical_ns, a.critical_ns, 0.06, 3), which + ": critical wait");
        expect(sets != 0 || b.critical_ns >= least_us * 1e3, which + ": every launch waits for its pages");
    }

    // The application's launches between the replays, on another stream too.
    configure(pool, false);
    CUstream second{};
    ck(cuStreamCreate(&second, 0), "stream");
    (void)during(f, [&] { p.launch_all(stream); });
    for (int i = 0; i < 6; ++i) {
        const auto s = during(f, [&] { i % 2 ? p.launch_all(stream) : replay(i % 4 ? second : stream); });
        expect(p.output() == native, name + ", mixed: output");
        expect(s.pages == eager[1].pages && s.hits + s.inflight == eager[1].hits + eager[1].inflight && s.misses == eager[1].misses,
               name + ", mixed: pages");
        expect(near(s.critical_ns, eager[1].critical_ns, 0.06, 3), name + ", mixed: critical wait");
    }

    // Many without a pause, on alternating streams: CUDA runs them one by one.
    const auto many = during(f, [&] {
        for (int i = 0; i < 100; ++i) replay(i % 2 ? second : stream);
    });
    expect(p.output() == native, name + ", 100 replays: output");
    expect(many.pages == 100 * eager[1].pages && many.launches == 100 * nodes.size(), name + ", 100 replays: pages");
    expect(near(many.critical_ns, 100.0 * eager[1].critical_ns, 0.06, 3), name + ", 100 replays: critical wait");

    // Runs with other parameters: the graph has none of its own.
    auto fast = pool;
    fast.latency_ns = 5'000;
    configure(fast, false);
    (void)during(f, [&] { replay(stream); });
    const auto quick = during(f, [&] { replay(stream); });
    configure(fast, false);
    (void)during(f, [&] { p.launch_all(stream); });
    const auto quick_eager = during(f, [&] { p.launch_all(stream); });
    expect(quick.pages == quick_eager.pages && near(quick.critical_ns, quick_eager.critical_ns, 0.1, 3) &&
               (sets != 0 || quick.critical_ns < eager[1].critical_ns / 2),
           name + ", 5 us: the new latency holds");
    configure(pool, true);
    (void)during(f, [&] { replay(stream); });
    const auto zero = during(f, [&] { replay(stream); });
    // The settle step's modes count the delay that they leave out.
    expect(zero.pages == eager[1].pages && (!f.waits || zero.critical_ns == 0), name + ", zero delay: pages, no wait");
    configure(pool, false);
    (void)during(f, [&] { replay(stream); });
    const auto again = during(f, [&] { replay(stream); });
    expect(again.pages == eager[1].pages && near(again.critical_ns, eager[1].critical_ns, 0.06, 3), name + ", 20 us again");

    // The end of the numbers, within these replays.
    ck(r.numbering->set_sequence(gl::kNumbers - 12) ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN, "set sequence");
    const auto restarts = r.numbering->replays().second;
    for (int i = 0; i < 8; ++i) {
        const auto s = during(f, [&] { replay(stream); });
        expect(p.output() == native && s.pages == eager[1].pages && near(s.critical_ns, eager[1].critical_ns, 0.06, 3),
               name + ", end of the numbers: replay " + std::to_string(i));
    }
    expect(r.numbering->replays().second == restarts + 1, name + ": the numbers started again");
    cuGraphExecDestroy(exec);
    cuGraphDestroy(graph);
    cuStreamDestroy(second);
    cuStreamDestroy(stream);
}

// What the driver does by itself: the reason for the numbering.
void check_unnumbered(Runtime& r, const std::string& ptx)
{
    Fixture f(Fixture::wait_request(ptx));
    // No page is read by two of the kernels.
    Program p(f, {settle_nodes()[0], settle_nodes()[2]});
    (void)f.configure(kPool, false, fs::Mode::Apply, {{0, kDataPages}});
    r.bind(f);
    CUstream stream{};
    ck(cuStreamCreate(&stream, 0), "stream");
    const auto graph = p.capture(stream, [&] { p.launch_all(stream); });
    const auto exec = r.instantiate(f, graph, false);
    std::vector<Sums> s;
    for (int i = 0; i < 3; ++i) s.push_back(during(f, [&] { ck(cuGraphLaunch(exec, stream), "replay"); }));
    show("not numbered, first replay", s[0]);
    show("not numbered, second replay", s[1]);
    expect(s[0].pages == p.pages() && s[1].pages == 0 && s[2].pages == 0,
           "without numbers all replays count as one launch (if this fails, the driver has changed)");
    cuGraphExecDestroy(exec);
    cuGraphDestroy(graph);
    cuStreamDestroy(stream);
}

// Nodes and graphs that run at the same time, child graphs, updates.
void check_shapes(Runtime& r, const std::string& ptx)
{
    Fixture f(Fixture::wait_request(ptx));
    // Pages of their own, since launches that run together take pages from each other.
    Program p(f, {{"settle_chain", kBlocks, kThreads, 0, {2}, 2 * kWarps},
                  {"settle_chain", kBlocks, kThreads, 1024, {2}, 2 * kWarps},
                  {"settle_chain", kBlocks, kThreads, 2048, {2}, 2 * kWarps},
                  {"settle_waves", kBlocks, kThreads, 3072, {}, kWarps}});
    const auto configure = [&] {
        (void)f.configure(kPool, false, fs::Mode::Apply, {{0, kDataPages}});
        r.bind(f);
    };
    configure();
    CUstream a{}, b{};
    ck(cuStreamCreate(&a, 0), "stream");
    ck(cuStreamCreate(&b, 0), "stream");
    CUevent split{}, join{};
    ck(cuEventCreate(&split, 0), "event");
    ck(cuEventCreate(&join, 0), "event");
    p.launch_all(a, true);
    ck(cuCtxSynchronize(), "synchronize");
    const auto native = p.output();
    const auto one = during(f, [&] { p.launch_all(a); });
    expect(p.output() == native && one.pages == p.pages(), "shapes: launches");

    // 0, then 1 and 2 side by side, then 3.
    const auto fork = p.capture(a, [&] {
        p.launch(0, a);
        ck(cuEventRecord(split, a), "record");
        ck(cuStreamWaitEvent(b, split, 0), "wait");
        p.launch(1, a);
        p.launch(2, b);
        ck(cuEventRecord(join, b), "record");
        ck(cuStreamWaitEvent(a, join, 0), "wait");
        p.launch(3, a);
    });
    const auto forked = r.instantiate(f, fork);
    for (int i = 0; i < 20; ++i) {
        const auto s = during(f, [&] { ck(cuGraphLaunch(forked, a), "replay"); });
        expect(p.output() == native && s.pages == one.pages && s.launches == 4, "side by side: pages");
        expect(near(s.critical_ns, one.critical_ns, 0.08, 3), "side by side: critical wait");
    }

    // Two graphs at the same time, and the application beside them.
    const auto left = p.capture(a, [&] { p.launch(0, a); });
    const auto right = p.capture(a, [&] {
        p.launch(1, a);
        p.launch(2, a);
    });
    const auto left_exec = r.instantiate(f, left), right_exec = r.instantiate(f, right);
    const auto both = during(f, [&] {
        for (int i = 0; i < 100; ++i) {
            ck(cuGraphLaunch(left_exec, a), "replay");
            ck(cuGraphLaunch(right_exec, b), "replay");
            p.launch(3, i % 2 ? a : b);
        }
    });
    expect(p.output() == native, "two graphs: output");
    expect(both.launches == 400 && both.pages == 100 * one.pages, "two graphs: pages");

    // Graphs in a graph.
    CUgraph parent{};
    CUgraphNode first{}, second{};
    ck(cuGraphCreate(&parent, 0), "graph");
    ck(cuGraphAddChildGraphNode(&first, parent, nullptr, 0, left), "child");
    ck(cuGraphAddChildGraphNode(&second, parent, &first, 1, right), "child");
    expect(gr::read_graph(driver, parent, sizes).kernels.size() == 3, "child graphs: three kernels");
    gr::Numbering::Graph slot;
    const auto nested = r.instantiate(f, parent, true, &slot);
    for (int i = 0; i < 5; ++i) {
        const auto s = during(f, [&] { ck(cuGraphLaunch(nested, a), "replay"); });
        expect(s.launches == 3 && s.pages == 6 * kWarps, "child graphs: pages");
    }
    std::size_t before = 0;
    ck(cuGraphGetNodes(parent, nullptr, &before), "nodes");
    expect(before == 2, "the application's graph is as it was");

    // An update from a graph of the same shape.
    const auto other = p.capture(a, [&] {
        p.launch(2, a);
        p.launch(0, a);
    });
    gr::Numbering::Graph updated;
    const auto exec = r.instantiate(f, right, true, &updated);
    CUgraphExecUpdateResultInfo info{};
    bool made = false;
    expect(r.numbering->update(other, updated, [&] { return cuGraphExecUpdate(exec, other, &info) == CUDA_SUCCESS; }, made) && made,
           "update: " + r.numbering->failure());
    for (int i = 0; i < 5; ++i) {
        const auto s = during(f, [&] { ck(cuGraphLaunch(exec, a), "replay"); });
        expect(s.launches == 2 && s.pages == 4 * kWarps, "updated graph: pages");
    }

    // Destroyed graphs leave their slots; the driver's launch numbers go on.
    cuGraphExecDestroy(exec);
    r.numbering->release(updated);
    cuGraphExecDestroy(nested);
    r.numbering->release(slot);
    const auto s = during(f, [&] { ck(cuGraphLaunch(forked, b), "replay"); });
    expect(s.pages == one.pages, "after the others are gone: pages");
    for (auto g : {fork, left, right, parent, other}) cuGraphDestroy(g);
    for (auto e : {forked, left_exec, right_exec}) cuGraphExecDestroy(e);
    cuEventDestroy(split);
    cuEventDestroy(join);
    cuStreamDestroy(a);
    cuStreamDestroy(b);
}

// A prefetch recorded in the graph before the kernel that reads the pages.
void check_prefetch(Runtime& r, const std::string& ptx)
{
    Fixture f(Fixture::wait_request(ptx, {.cache = true}));
    f.cache_sets = 1024;
    f.cache_ways = 16;
    Pool pool = kPool;
    pool.link_bandwidth = 48'000'000'000ULL;
    pool.link_rtt_ns = 300;
    Program p(f, {{"settle_chain", kBlocks, kThreads, 0, {1}, kWarps}});
    const auto configure = [&] {
        (void)f.configure(pool, false, fs::Mode::Apply, {{0, kDataPages}});
        r.bind(f);
    };
    CUstream stream{};
    ck(cuStreamCreate(&stream, 0), "stream");
    const auto launches = [&] {
        std::uint64_t address = f.data, bytes = std::uint64_t{kWarps} * kPage;
        void* a[] = {&address, &bytes};
        ck(cuLaunchKernel(r.prefetch, 1, 1, 1, 32, 1, 1, 0, stream, a, nullptr), "prefetch");
        p.launch_all(stream);
    };
    configure();
    const auto graph = p.capture(stream, launches);
    const auto exec = r.instantiate(f, graph);
    std::vector<Sums> eager, replayed;
    configure();
    for (int i = 0; i < 3; ++i) eager.push_back(during(f, launches));
    const auto requests = f.pool_counters();
    configure();
    for (int i = 0; i < 3; ++i) replayed.push_back(during(f, [&] { ck(cuGraphLaunch(exec, stream), "replay"); }));
    const auto same = f.pool_counters();
    show("prefetch, launches", eager[0]);
    show("prefetch, replay", replayed[0]);
    for (int i = 0; i < 3; ++i) {
        expect(replayed[i].misses == eager[i].misses && replayed[i].hits + replayed[i].inflight == eager[i].hits + eager[i].inflight &&
                   near(replayed[i].critical_ns, eager[i].critical_ns, 0.1, 5),
               "prefetch, replay " + std::to_string(i));
    }
    expect(same.prefetch_requests == kWarps && same.prefetch_requests == requests.prefetch_requests &&
               same.prefetch_already_present == requests.prefetch_already_present,
           "prefetch: requested once, present afterwards");
    cuGraphExecDestroy(exec);
    cuGraphDestroy(graph);
    cuStreamDestroy(stream);
}

// A prefetch of rows that a routing result names. The graph holds the pointer to
// the result, so each replay fetches the rows of its own step.
void check_routed_prefetch(Runtime& r, const std::string& ptx)
{
    Fixture f(Fixture::wait_request(ptx, {.cache = true}));
    f.cache_sets = 1024;
    f.cache_ways = 16;
    Pool pool = kPool;
    pool.link_bandwidth = 48'000'000'000ULL;
    pool.link_rtt_ns = 300;
    (void)f.configure(pool, false, fs::Mode::Apply, {{0, kDataPages}});
    r.bind(f);
    CUstream stream{};
    ck(cuStreamCreate(&stream, 0), "stream");
    CUdeviceptr ids{};
    ck(cuMemAlloc(&ids, 8), "ids");
    std::uint64_t base = f.data, stride = 32ULL * kPage, second = 0, second_stride = 0;
    unsigned count = 2, rows = 64, best = 0;
    Program p(f, {});
    const auto graph = p.capture(stream, [&] {
        void* a[] = {&base, &stride, &ids, &count, &rows, &second, &second_stride, &best};
        ck(cuLaunchKernel(r.routed, 1, 1, 1, 512, 1, 1, 0, stream, a, nullptr), "routed prefetch");
    });
    const auto exec = r.instantiate(f, graph);
    std::uint64_t requested = 0;
    for (const auto& [first, other, fresh] : {std::array{3, 7, 64}, std::array{7, 9, 32}, std::array{3, 9, 0}}) {
        const int chosen[] = {first, other};
        ck(cuMemcpyHtoD(ids, chosen, sizeof(chosen)), "write ids");
        ck(cuGraphLaunch(exec, stream), "replay");
        ck(cuCtxSynchronize(), "synchronize");
        const auto now = f.pool_counters().prefetch_requests;
        expect(now - requested == static_cast<std::uint64_t>(fresh), "routed prefetch: the rows of this replay's result");
        requested = now;
        const auto state = f.cache_state();
        for (const int row : chosen)
            for (int page = 0; page < 32; ++page)
                expect((state.words[row * 32 + page] & hbfsim::arch::kDirectoryInstalled) != 0, "routed prefetch: row installed");
    }
    cuGraphExecDestroy(exec);
    cuGraphDestroy(graph);
    cuMemFree(ids);
    cuStreamDestroy(stream);
}

// A graph with an allocation of its own cannot lose the numbering node again. And
// a conditional node is seen: its kernels cannot be numbered.
void check_other_nodes(Runtime& r, const std::string& ptx)
{
    Fixture f(Fixture::wait_request(ptx));
    Program p(f, {{"settle_waves", kBlocks, kThreads, 0, {}, kWarps}});
    (void)f.configure(kPool, false, fs::Mode::Apply, {{0, kDataPages}});
    r.bind(f);
    CUcontext context{};
    CUdevice device{};
    ck(cuCtxGetCurrent(&context), "context");
    ck(cuCtxGetDevice(&device), "device");
    CUgraph graph{};
    CUgraphNode allocation{}, kernel{}, release{};
    ck(cuGraphCreate(&graph, 0), "graph");
    CUDA_MEM_ALLOC_NODE_PARAMS memory{};
    memory.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    memory.poolProps.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
    memory.bytesize = 1 << 20;
    ck(cuGraphAddMemAllocNode(&allocation, graph, nullptr, 0, &memory), "allocation node");
    CUDA_KERNEL_NODE_PARAMS params{};
    auto arguments = p.arguments(0);
    ck(cuModuleGetFunction(&params.func, f.settled, "settle_waves"), "kernel");
    params.gridDimX = kBlocks;
    params.blockDimX = kThreads;
    params.gridDimY = params.gridDimZ = params.blockDimY = params.blockDimZ = 1;
    params.kernelParams = arguments.data();
    ck(cuGraphAddKernelNode(&kernel, graph, &allocation, 1, &params), "kernel node");
    ck(cuGraphAddMemFreeNode(&release, graph, &kernel, 1, memory.dptr), "free node");
    for (int i = 0; i < 2; ++i) {  // one executable graph after the other
        gr::Numbering::Graph slot;
        const auto exec = r.instantiate(f, graph, true, &slot);
        for (int k = 0; k < 3; ++k) {
            const auto s = during(f, [&] { ck(cuGraphLaunch(exec, nullptr), "replay"); });
            expect(s.launches == 1 && s.pages == kWarps, "graph with memory: pages");
        }
        cuGraphExecDestroy(exec);
        r.numbering->release(slot);
    }
    cuGraphDestroy(graph);

    CUgraphConditionalHandle handle{};
    ck(cuGraphCreate(&graph, 0), "graph");
    ck(cuGraphConditionalHandleCreate(&handle, graph, context, 0, 0), "condition");
    CUgraphNodeParams conditional{};
    conditional.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
    conditional.conditional.handle = handle;
    conditional.conditional.type = CU_GRAPH_COND_TYPE_IF;
    conditional.conditional.size = 1;
    conditional.conditional.ctx = context;
    CUgraphNode node{};
    ck(cuGraphAddNode(&node, graph, nullptr, nullptr, 0, &conditional), "conditional node");
    const auto contents = gr::read_graph(driver, graph, sizes);
    expect(contents.complete && contents.conditional, "a conditional node is seen");
    cuGraphDestroy(graph);
}

// The link of a pool that another client uses, too: each replay asks the link's
// host for its place, as each launch does.
void check_shared_link(Runtime& r, const std::string& ptx)
{
    auto request = Fixture::wait_request(ptx);
    request.fast_shared_link = true;
    Fixture f(request);
    f.shared = true;
    const Pool pool{2'000, 1'536'000'000'000ULL, 300, 1'000'000'000};  // 512 pages: 2.1 ms on the link
    Program p(f, {{"settle_waves", kBlocks, kThreads, 0, {}, kWarps}, {"settle_waves", kBlocks, kThreads, 1024, {}, kWarps}});
    CUstream stream{};
    ck(cuStreamCreate(&stream, 0), "stream");
    char path[] = "/tmp/hbfsim-graph-XXXXXX";
    const int file = mkstemp(path);
    if (file < 0) throw std::runtime_error("mkstemp");
    close(file);
    const auto d = f.configure(pool, false, fs::Mode::Apply, {{0, kDataPages}});
    const hbfsim::shared_pool::Link link{kPage, d.link_transfer_ps, d.link_rtt_ns};
    const auto graph = p.capture(stream, [&] { p.launch_all(stream); });
    const auto exec = r.instantiate(f, graph);
    const auto measure = [&](const std::function<void()>& run) {
        (void)f.configure(pool, false, fs::Mode::Apply, {{0, kDataPages}});
        r.bind(f);
        hbfsim::shared_pool::Client other(path, link);
        hbfsim::shared_pool::Service service(path, link);
        if (!service.bind(f.area)) throw std::runtime_error("bind");
        usleep(2000);  // until the service has told the GPU of the other client
        std::vector<Sums> all;
        for (int i = 0; i < 4; ++i) all.push_back(during(f, run));
        expect(service.launches == 8, "shared link: one reservation for each launch");
        return all;
    };
    const auto eager = measure([&] { p.launch_all(stream); });
    const auto replayed = measure([&] { ck(cuGraphLaunch(exec, stream), "replay"); });
    show("shared link, launches", eager[1]);
    show("shared link, replay", replayed[1]);
    for (std::size_t i = 0; i < eager.size(); ++i) {
        expect(replayed[i].pages == 2 * kWarps && eager[i].pages == 2 * kWarps, "shared link: pages");
        expect(near(replayed[i].critical_ns, eager[i].critical_ns, 0.05, 50), "shared link: wait");
    }
    unlink(path);
    cuGraphExecDestroy(exec);
    cuGraphDestroy(graph);
    cuStreamDestroy(stream);
}

}  // namespace

int main()
{
    if (cuInit(0) != CUDA_SUCCESS) return 77;
    CUdevice device{};
    if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) return 77;
    CUcontext context{};
    try {
        ck(cuDevicePrimaryCtxRetain(&context, device), "context");
        ck(cuCtxSetCurrent(context), "context");
        Runtime r;
        const auto ptx = read_file(HBFSIM_SETTLE_LIVE_PTX), copies = read_file(HBFSIM_CONSUME_LIVE_PTX);
        check_unnumbered(r, ptx);
        const auto nodes = settle_nodes();
        check_replays(r, "wait", Fixture::wait_request(ptx), 0, 0, 180, nodes);
        check_replays(r, "wait, cache", Fixture::wait_request(ptx, {.cache = true}), 1024, 0, 0, nodes);
        check_replays(r, "wait, small cache", Fixture::wait_request(ptx, {.cache = true}), 4, 0, 0, {nodes[0], nodes[2]});
        check_replays(r, "wait, eight stacks", Fixture::wait_request(ptx, {.stacks = true}), 0, 8, 180, nodes);
        check_replays(r, "wait, copies", Fixture::wait_request(copies), 0, 0, 80,
                      {{"consume_pair", kBlocks, kThreads, 0, {}, 2 * kWarps},
                       {"consume_pipeline", kBlocks, kThreads, 0, {6}, 6 * kWarps},
                       {"consume_overlap", kBlocks, kThreads, 1024, {1000}, kWarps}});
        check_replays(r, "computed stall", Fixture::build_request(ptx, true, true), 0, 0, 180, nodes);
        check_replays(r, "settle", Fixture::build_request(ptx, false, false), 0, 0, 180, nodes);
        check_shapes(r, ptx);
        check_prefetch(r, ptx);
        check_routed_prefetch(r, ptx);
        check_other_nodes(r, ptx);
        check_shared_link(r, ptx);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("graph_live: %s\n", failures == 0 ? "pass" : "FAIL");
    return failures == 0 ? 0 : 1;
}
