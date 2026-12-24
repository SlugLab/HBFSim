#pragma once

// Runtime side of the launch numbers of CUDA graphs
// (include/hbfsim/graph_launches.hpp), and what the launch gate has to know about
// the kernels of a graph.
//
// Numbering adds a node to a graph for as long as the graph is instantiated or
// updated: __hbfsim_graph_number_v1 (device/prefetch_kernel.cu), on which all
// former root nodes depend. The executable graph keeps it, the application's
// graph does not. At a replay it costs the host nothing and the GPU one small
// kernel. The %gridid's of the nodes are found by launching a kernel that reads
// its own directly before and after the instantiation.

#include <hbfsim/graph_launches.hpp>

#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace hbfsim::graph_replay {

// The driver's own entry point of this name.
using Driver = void* (*)(const char* name);

// A kernel node with a copy of its arguments.
struct KernelNode {
    CUgraphNode node{nullptr};
    CUfunction function{nullptr};
    std::array<unsigned, 3> grid{}, block{};
    unsigned shared_memory{0};
    bool readable{false};                // the arguments are known
    std::vector<std::byte> bytes;        // by the offsets of the kernel's parameters
    std::vector<std::size_t> offsets;
    // Pointers to the arguments, as cuLaunchKernel takes them.
    [[nodiscard]] std::vector<void*> arguments();
};
// Offset and size of each parameter; nothing if the driver does not tell.
using ParameterSizes = std::function<std::optional<std::vector<std::pair<std::size_t, std::size_t>>>(CUfunction)>;
[[nodiscard]] KernelNode copy_node(CUgraphNode node, const CUDA_KERNEL_NODE_PARAMS& params,
                                   Driver driver, const ParameterSizes& sizes);

struct Contents {
    std::vector<KernelNode> kernels;  // also those of child graphs
    std::size_t nodes{0};
    bool conditional{false};  // a node whose kernels may run several times, or not at all, in a replay
    bool complete{false};     // false: the driver refused to list the nodes
};
[[nodiscard]] Contents read_graph(Driver driver, CUgraph graph, const ParameterSizes& sizes);

// The numbered graphs of one CUDA context, which is current in every call. The
// caller serializes the calls and keeps other launches out meanwhile.
class Numbering {
  public:
    // The kernels __hbfsim_graph_number_v1 and __hbfsim_launch_id_v1.
    Numbering(Driver driver, CUfunction number, CUfunction launch_id)
        : driver_(driver), number_(number), launch_id_(launch_id)
    {
    }
    // The memory stays with the context.
    ~Numbering() = default;
    Numbering(const Numbering&) = delete;
    Numbering& operator=(const Numbering&) = delete;

    struct Graph {
        std::uint32_t slot{graph_launches::kGraphs};  // in Table::graphs
        [[nodiscard]] bool numbered() const { return slot < graph_launches::kGraphs; }
    };

    // Runs make(), which instantiates 'graph', with the numbering node in the
    // graph. False: the graph could not be numbered (failure() says why). made
    // tells whether make() ran and succeeded all the same.
    bool instantiate(CUgraph graph, const Contents& contents, const std::function<bool()>& make, Graph& numbered,
                     bool& made);
    // The same for make() updating the executable graph 'numbered' from 'graph'.
    bool update(CUgraph graph, const Graph& numbered, const std::function<bool()>& make, bool& made);
    // The executable graph was destroyed; a replay of it may still run.
    void release(Graph& numbered);

    // For the constant memory of the rewritten modules. Changes with every
    // instantiation.
    [[nodiscard]] graph_launches::View view() const;
    [[nodiscard]] const std::string& failure() const { return failure_; }
    [[nodiscard]] CUfunction number_kernel() const { return number_; }
    // Replays so far, and how often the numbers started again.
    [[nodiscard]] std::pair<std::uint64_t, std::uint64_t> replays() const;
    // For tests: numbers given out so far.
    bool set_sequence(std::uint64_t sequence);

  private:
    struct Added {
        CUgraphNode node{nullptr};
        bool own{false};  // put into the graph now
    };
    [[nodiscard]] bool fail(std::string why);
    bool prepare();
    bool check_driver();
    std::optional<std::uint64_t> launch_id();
    bool add(CUgraph graph, std::uint32_t slot, Added& added);
    void remove(const Added& added);
    bool make_room(std::size_t nodes);
    std::optional<std::uint32_t> take_slot();
    template <class T> [[nodiscard]] T call(const char* name) const { return reinterpret_cast<T>(driver_(name)); }

    Driver driver_;
    CUfunction number_, launch_id_;
    CUdeviceptr table_{0};
    CUstream stream_{nullptr};
    std::uint64_t* id_{nullptr};  // host memory that the GPU writes
    std::uint64_t last_{0};
    bool checked_{false};
    std::vector<graph_launches::Nodes> graphs_;  // by slot; count 0: not in use
    std::vector<std::uint32_t> released_;
    std::string failure_;
};

}  // namespace hbfsim::graph_replay
