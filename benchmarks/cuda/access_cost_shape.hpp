#pragma once

// Launch shape and address layout shared by the access-cost kernel and its
// host driver (which recomputes the expected checksum on the CPU).

#include <cstdint>

#if defined(__CUDACC__)
#define HBFSIM_BENCH_HD __host__ __device__
#else
#define HBFSIM_BENCH_HD
#endif

namespace hbfsim::bench {

inline constexpr std::uint32_t kWarps = 4096;
inline constexpr std::uint32_t kThreadsPerBlock = 256;
inline constexpr std::uint32_t kBlocks = kWarps * 32U / kThreadsPerBlock;
inline constexpr std::uint32_t kIterations = 128;
inline constexpr std::uint64_t kPageBytes = 16384;
inline constexpr std::uint32_t kWordsPerPage = kPageBytes / 4U;
inline constexpr std::uint64_t kBytes =
    std::uint64_t{kWarps} * 32U * kIterations * 4U;
inline constexpr std::uint32_t kPages = kBytes / kPageBytes;
inline constexpr std::uint64_t kLaneAccessesPerLaunch =
    std::uint64_t{kWarps} * 32U * kIterations;
static_assert(kBytes == 64ULL << 20, "the benchmark touches 64 MiB");
static_assert(kPages == kWarps, "layout 0 gives every warp its own page");
static_assert(kWordsPerPage == 32U * kIterations,
              "layout 0 reads each page exactly once");

// Word index read by global thread `thread` at iteration `k`.
HBFSIM_BENCH_HD constexpr std::uint32_t access_cost_word(
    std::uint32_t layout, std::uint32_t thread, std::uint32_t k)
{
    if (layout == 0) {
        const std::uint32_t warp = thread >> 5U;
        const std::uint32_t lane = thread & 31U;
        return warp * kWordsPerPage + k * 32U + lane;
    }
    // Consecutive threads take consecutive pages, so the 32 lanes of a warp
    // are on 32 different pages; slot selects a 128-word slice of the page.
    const std::uint32_t page = thread % kPages;
    const std::uint32_t slot = thread / kPages;
    return page * kWordsPerPage + slot * kIterations + k;
}

HBFSIM_BENCH_HD constexpr std::uint32_t access_cost_value(std::uint32_t word)
{
    std::uint32_t value = word * 0x9e3779b1U;
    value ^= value >> 15U;
    value *= 0x85ebca77U;
    return value ^ (value >> 13U);
}

}  // namespace hbfsim::bench
