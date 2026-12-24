#pragma once

// FAST-path pre-filter (R-C).
//
// The PTX pass can emit, before each rewritten global access, an inline check
// that skips the call to __hbfsim_resolve when the outcome of that call is
// already fixed for the current launch:
//   - the access lies in a range whose pages are charged at most once per
//     launch (the per-launch charge filter of the architecture pools), and a
//     call for the same page has already returned in this launch; or
//   - the access lies outside every range, and a call for an out-of-range
//     access has already returned in this launch while request accounting and
//     the eval-delay experiment were off.
// The helper stays the only place that charges or waits; the check only
// removes calls whose result is known.
//
// State: one device allocation per context, a Descriptor followed by one
// 64-bit word per cell of 2^shift bytes over [lo, lo + cells << shift). A word
// holds 0 (never marked), the epoch (launch number + 1) of the last launch that
// marked it, or kCellNever (always call). Accesses outside the hull use
// Descriptor::oob_epoch as their word. The host (context.cpp) rebuilds the
// allocation whenever the range table changes and publishes its address in
// ControlSnapshotHead::fast_area_address; the helper returns kMarkAllowed in
// ResolveResult::reserved when the caller may mark its word.

#include <cstddef>
#include <cstdint>

#if !defined(__CUDA_ARCH__)
#include <algorithm>
#include <vector>
#endif

#if defined(__CUDACC__)
#define HBFSIM_PREFILTER_HD __host__ __device__
#else
#define HBFSIM_PREFILTER_HD
#endif

namespace hbfsim::fast_prefilter {

inline constexpr std::uint64_t kDescriptorMagic = 0x4842465046494c54ULL;  // HBFPFILT
inline constexpr std::uint64_t kCellNever = ~std::uint64_t{1};
inline constexpr std::uint32_t kMarkAllowed = 1;
inline constexpr std::uint32_t kDescriptorBytes = 64;
inline constexpr std::uint32_t kOobEpochOffset = 8;
inline constexpr std::uint32_t kLoOffset = 16;
inline constexpr std::uint32_t kCellsOffset = 24;
inline constexpr std::uint32_t kShiftOffset = 32;
// Byte offset, from the start of the device timing state allocation, of
// ControlSnapshotHead::fast_area_address: sizeof(DeviceTimingState) (128) +
// sizeof(DeviceWaitTrack) (524,800) + 56. Checked against the structures by
// static_assert in context.cpp and hbf_device.cu.
inline constexpr std::uint64_t kStatePrefilterAddressOffset = 524984;
// 64 Mi cells (512 MiB of words) at most; a larger hull is not pre-filtered.
inline constexpr std::uint64_t kDefaultMaxCells = 64ULL << 20;
// Smallest cell: an access never straddles two cells when its size (at most
// 16 bytes, naturally aligned) divides the cell.
inline constexpr std::uint64_t kMinCellBytes = 16;

struct alignas(64) Descriptor {
    std::uint64_t magic;
    std::uint64_t oob_epoch;
    std::uint64_t lo;
    std::uint64_t cells;
    std::uint32_t shift;
    std::uint32_t reserved0;
    std::uint64_t generation;
    std::uint64_t reserved[2];
};
static_assert(sizeof(Descriptor) == kDescriptorBytes);
static_assert(offsetof(Descriptor, oob_epoch) == kOobEpochOffset);
static_assert(offsetof(Descriptor, lo) == kLoOffset);
static_assert(offsetof(Descriptor, cells) == kCellsOffset);
static_assert(offsetof(Descriptor, shift) == kShiftOffset);

// What one lane's call decided, as far as the pre-filter is concerned.
enum class LaneOutcome : std::uint32_t {
    Other = 0,          // anything not listed below: never mark
    FilteredReady = 1,  // modeled, Ready, page went through the per-launch filter
    OutOfRange = 2,     // no range contains the access (not an overlap)
};

HBFSIM_PREFILTER_HD constexpr bool mark_allowed(bool accounting,
                                                bool eval_delay_active,
                                                LaneOutcome outcome) noexcept
{
    return !accounting && !eval_delay_active && outcome != LaneOutcome::Other;
}

HBFSIM_PREFILTER_HD constexpr std::uint64_t cell_of(std::uint64_t lo,
                                                    std::uint32_t shift,
                                                    std::uint64_t address) noexcept
{
    return (address - lo) >> shift;
}

#if !defined(__CUDA_ARCH__)
struct RangeShape {
    std::uint64_t base{0};
    std::uint64_t length{0};
    std::uint64_t page_bytes{0};
    std::uint32_t mode{0};
};

struct CellInterval {
    std::uint64_t first{0};
    std::uint64_t last{0};  // exclusive
};

struct Plan {
    bool enabled{false};
    std::uint64_t lo{0};
    std::uint64_t cells{0};
    std::uint32_t shift{0};
    std::vector<CellInterval> never;  // sorted, merged
};

// Cells of 2^shift bytes, 2^shift = the smallest page of the FAST (mode 1)
// ranges. A cell may be marked only if every byte of it lies in one FAST range
// whose pages are whole multiples of the cell and start on a cell boundary, or
// in no range at all. Everything else is NEVER.
inline Plan make_plan(const RangeShape* ranges, std::size_t count,
                      std::uint64_t max_cells = kDefaultMaxCells)
{
    Plan plan{};
    if (ranges == nullptr || count == 0) return plan;
    std::uint64_t cell_bytes = 0;
    std::uint64_t lowest = UINT64_MAX;
    std::uint64_t highest = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = ranges[i];
        if (r.length == 0 || r.length > UINT64_MAX - r.base) return plan;
        lowest = std::min(lowest, r.base);
        highest = std::max(highest, r.base + r.length);
        if (r.mode == 1 && r.page_bytes != 0 &&
            (cell_bytes == 0 || r.page_bytes < cell_bytes)) {
            cell_bytes = r.page_bytes;
        }
    }
    if (cell_bytes < kMinCellBytes || (cell_bytes & (cell_bytes - 1)) != 0) {
        return plan;
    }
    std::uint32_t shift = 0;
    while ((std::uint64_t{1} << shift) < cell_bytes) ++shift;
    const auto lo = lowest & ~(cell_bytes - 1);
    const auto span = highest - lo;
    const auto cells = (span >> shift) + ((span & (cell_bytes - 1)) != 0 ? 1 : 0);
    if (cells == 0 || cells > max_cells) return plan;
    std::vector<CellInterval> never;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = ranges[i];
        const auto end = r.base + r.length;
        const auto first = cell_of(lo, shift, r.base);
        const auto last = cell_of(lo, shift, end - 1) + 1;
        const bool clean = r.mode == 1 && r.page_bytes != 0 &&
                           r.page_bytes % cell_bytes == 0 &&
                           (r.base & (cell_bytes - 1)) == 0;
        if (!clean) {
            never.push_back({first, last});
        } else if ((end & (cell_bytes - 1)) != 0) {
            never.push_back({last - 1, last});
        }
    }
    std::sort(never.begin(), never.end(),
              [](const CellInterval& a, const CellInterval& b) { return a.first < b.first; });
    for (const auto& interval : never) {
        if (!plan.never.empty() && interval.first <= plan.never.back().last) {
            plan.never.back().last = std::max(plan.never.back().last, interval.last);
        } else {
            plan.never.push_back(interval);
        }
    }
    plan.enabled = true;
    plan.lo = lo;
    plan.cells = cells;
    plan.shift = shift;
    return plan;
}
#endif

}  // namespace hbfsim::fast_prefilter

#undef HBFSIM_PREFILTER_HD