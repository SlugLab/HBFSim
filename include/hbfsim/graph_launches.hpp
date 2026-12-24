#pragma once

// Launch numbers of kernels that run from a CUDA graph.
//
// Everything HBFSim keeps per launch (which launch read a page last, a launch's
// longest wait, its settle slot) is keyed by a number that no other launch of
// the CUDA context has. For a launch by the application this is %gridid. A
// kernel node of an executable graph is given its %gridid when the graph is
// instantiated and shows the same one at every replay, so its replays would be
// taken for one launch.
//
// The runtime therefore adds one node to a graph while it is instantiated
// (src/cuda_runtime/graph_replay.hpp). It runs before all others at each replay
// and writes a new number for every node into the table below. A kernel looks
// itself up there if its %gridid is not above View::last, the largest that a
// graph node has. A launch by the application always has a larger one, unless it
// was submitted before the graph was made; it then finds no entry of its own
// and keeps its %gridid.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define HBFSIM_GRAPH_HD __host__ __device__
#else
#define HBFSIM_GRAPH_HD
#endif

namespace hbfsim::graph_launches {

// Constant memory of every rewritten module, written by the launch gate.
inline constexpr char kViewSymbol[] = "__hbfsim_graph_launches";
struct View {
    std::uint64_t entries;  // device address of Table::entries
    std::uint64_t last;     // 0: the context has no numbered graph
};
static_assert(sizeof(View) == 16);

inline constexpr std::uint32_t kEntries = 1U << 20;  // a power of two
inline constexpr std::uint32_t kGraphs = 4096;

// Numbers of graph launches: the upper half of 32 bits, so that they meet
// %gridid only after 2^31 launches, and so that the epochs made from them
// (fast_settle::epoch_of) are below kNever. They grow from replay to replay and
// start again when they are used up.
inline constexpr std::uint64_t kFirstNumber = 1ULL << 31;
inline constexpr std::uint64_t kNumbers = (1ULL << 31) - 2;

// The %gridid's of an executable graph's nodes: count of them from first on.
struct Nodes {
    std::uint64_t first;
    std::uint32_t count;
    std::uint32_t reserved;
};
static_assert(sizeof(Nodes) == 16);

// Device memory of one CUDA context.
struct alignas(64) Table {
    std::uint64_t sequence;  // numbers given out
    std::uint64_t replays;
    std::uint64_t restarts;  // of the numbers at kFirstNumber
    std::uint64_t reserved[5];
    Nodes graphs[kGraphs];
    // Entry index_of(node): number << 32 | low half of the node's %gridid.
    std::uint64_t entries[kEntries];
};

HBFSIM_GRAPH_HD constexpr std::uint32_t index_of(std::uint64_t node) noexcept
{
    return static_cast<std::uint32_t>(node) & (kEntries - 1);
}
HBFSIM_GRAPH_HD constexpr std::uint64_t entry_of(std::uint64_t node, std::uint64_t number) noexcept
{
    return number << 32 | static_cast<std::uint32_t>(node);
}

// The number of a launch with this %gridid. load: reads entry i.
template <class Load>
HBFSIM_GRAPH_HD constexpr std::uint64_t launch_number(std::uint64_t gridid, std::uint64_t last, Load load)
{
    if (gridid > last) return gridid;
    const std::uint64_t entry = load(index_of(gridid));
    return static_cast<std::uint32_t>(entry) == static_cast<std::uint32_t>(gridid) ? entry >> 32 : gridid;
}

// The turn of a replay of 'count' nodes when 'sequence' numbers are given out.
// A replay does not go across the end of the numbers: it starts again instead.
struct Turn {
    std::uint64_t first;     // number of the first node; the others follow
    std::uint64_t sequence;  // given out behind this replay
    bool restarted;
};
HBFSIM_GRAPH_HD constexpr Turn take_turn(std::uint64_t sequence, std::uint32_t count) noexcept
{
    const auto place = sequence % kNumbers;
    const bool full = place + count > kNumbers;
    const auto start = full ? sequence + (kNumbers - place) : sequence;
    return {kFirstNumber + start % kNumbers, start + count, start != 0 && start % kNumbers == 0};
}

// Whether two graphs have an entry in common. The runtime keeps them apart: they
// may run at the same time.
constexpr bool share_entries(const Nodes& a, const Nodes& b) noexcept
{
    if (a.count == 0 || b.count == 0) return false;
    if (a.count >= kEntries || b.count >= kEntries) return true;
    return index_of(b.first - a.first) < a.count || index_of(a.first - b.first) < b.count;
}

}  // namespace hbfsim::graph_launches
