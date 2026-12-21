#pragma once

// FAST capacity: capacity ranges (hbfsim_map_file, HBFSIM_RANGE_MODE_CAPACITY)
// inside the FAST settle mode.
//
// A capacity range is a reserved CUDA virtual-address span with no memory
// behind it; its pages live in a backing file and, while resident, in frames
// of the HBM frame pool (src/cuda_runtime/hbm_cache.cpp). On the reference
// path every access asks the host for the page's frame. Here the frame of a
// resident page is read from a page table in device memory, so a hit never
// leaves the GPU:
//
//   * The PTX pass (src/ptxpass_hbf/capacity_emit.cpp) emits, before each
//     global load of a settle entry, an inline translation: the address is
//     tested against the capacity hull; inside it, the thread reuses the
//     frame of the page it translated last, or records the full grid tag in
//     the page's touch word, fences, and reads the page-table entry; an empty
//     entry calls __hbfsim_capacity_miss, which posts the page to the miss
//     mailbox and spins until the host answers. The load is then issued at
//     the frame address. The first-touch claim of the settle mode keeps the
//     logical address, so the modeled time is the settle charge of the
//     logical page (placement latency table, pool and link transfer); a frame
//     hit or miss by itself charges nothing.
//   * The host engine (src/cuda_runtime/capacity_fast.cpp) answers misses
//     through the capacity page service (backing read, copy into a frame) and
//     invalidates the entry of a page before its frame is reused. A frame is
//     reused only when every possible reader has retired. A launch that
//     needs more distinct pages than there are frames fails loudly.
//   * Only modules built with the capacity sequence can read capacity ranges
//     (TransformRequest::fast_capacity, set by the plugin when
//     HBFSIM_CAPACITY=1). A module built without it loads the unmapped
//     logical address and faults; timing-only modules are emitted exactly as
//     before.
//
// Read-only ranges only: stores are not translated (settle mode does not
// rewrite them), so the runtime refuses HBFSIM_RANGE_READ_WRITE here
// (map_route below decides, at map time, which path a range takes).

#include <hbfsim/fast_settle.hpp>

#include <cstddef>
#include <cstdint>

#if !defined(__CUDACC_RTC__) && !defined(__CUDA_ARCH__)
#include <atomic>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <vector>
#endif

namespace hbfsim::fast_capacity {

inline constexpr std::uint64_t kAreaMagic = 0x4842464341504632ULL;  // HBFCAPF2
inline constexpr std::uint64_t kPteValid = 1;  // entry = frame address | valid
inline constexpr std::uint64_t kSlotBytes = 64;
inline constexpr std::uint64_t kMailboxSlots = 256;

// Full grid ID + 1, or zero when idle. Slot collisions trap before
// translation, never replacing the tag of a running reader.
struct Readers {
    std::uint64_t active[fast_settle::kLaunchSlots];
};

// Device memory, one per context, rebuilt when the capacity ranges change.
// Field offsets are read by the emitted PTX (kHullOffset, ...).
struct alignas(64) CapacityArea {
    std::uint64_t magic;
    std::uint32_t page_shift;    // log2(page bytes)
    std::uint32_t reserved0;
    // Version 1 did not check magic. Leave its hull empty so it can
    // never use a frame without registering a reader. Logical addresses
    // have no memory backing and a stale module faults on its first load.
    std::uint64_t legacy_empty_hull[2];
    std::uint64_t hull_begin;    // address of hull page 0 (16-byte aligned pair)
    std::uint64_t hull_span;     // hull bytes (pages << page_shift)
    std::uint64_t page_table;    // device address of uint64[hull pages]
    std::uint64_t touch;         // device address of uint64[hull pages]
    std::uint64_t page_mask;     // page bytes - 1
    std::uint64_t mailbox;       // device address of the host-mapped MissSlot ring
    std::uint64_t mailbox_mask;  // slots - 1 (slots a power of two, at least 4)
    std::uint64_t timeout_ns;    // a miss waits at most this long, then traps
    std::uint64_t tail;          // next ticket (device atomics)
    std::uint64_t misses;        // calls of __hbfsim_capacity_miss
    std::uint64_t closed;  // new readers must touch above this host-published tag
    std::uint64_t reserved;
    Readers readers;
    std::uint64_t arrived[fast_settle::kLaunchSlots];
};
static_assert(offsetof(CapacityArea, readers) == 128);

inline constexpr std::uint64_t kShiftOffset = 8;
inline constexpr std::uint64_t kHullOffset = offsetof(CapacityArea, hull_begin);
inline constexpr std::uint64_t kTablesOffset = offsetof(CapacityArea, page_table);
inline constexpr std::uint64_t kMaskOffset = offsetof(CapacityArea, page_mask);
inline constexpr std::uint64_t kMailboxOffset = offsetof(CapacityArea, mailbox);
inline constexpr std::uint64_t kMailboxMaskOffset = offsetof(CapacityArea, mailbox_mask);
inline constexpr std::uint64_t kTimeoutOffset = offsetof(CapacityArea, timeout_ns);
inline constexpr std::uint64_t kTailOffset = offsetof(CapacityArea, tail);
inline constexpr std::uint64_t kMissesOffset = offsetof(CapacityArea, misses);

// The settle area word holding the capacity area's device address (0: no
// capacity ranges).
inline constexpr std::uint64_t kSettleAreaWord =
    sizeof(fast_settle::Descriptor) + 112;
static_assert(offsetof(fast_settle::Totals, capacity_area) == 112);

// One mailbox slot (host-mapped). sequence: ticket (free for that ticket),
// ticket + 1 (posted, page valid), ticket + 2 (answered, result valid); the
// device then stores ticket + slots (free for the next round).
struct alignas(64) MissSlot {
    std::uint64_t sequence;
    std::uint64_t page;    // hull page
    std::uint64_t result;  // page-table entry; 0 = the page could not be filled
    std::uint64_t reserved[5];
};
static_assert(sizeof(MissSlot) == kSlotBytes);

HBFSIM_SETTLE_HD constexpr std::uint64_t pte_entry(std::uint64_t frame) noexcept
{
    return frame | kPteValid;
}
HBFSIM_SETTLE_HD constexpr std::uint64_t pte_frame(std::uint64_t entry) noexcept
{
    return entry & ~kPteValid;
}
HBFSIM_SETTLE_HD constexpr bool pte_valid(std::uint64_t entry) noexcept
{
    return (entry & kPteValid) != 0;
}

#if !defined(__CUDACC_RTC__) && !defined(__CUDA_ARCH__)

// HBFSIM_CAPACITY=1 declares, before the PTX pass rewrites a module, that
// the run maps capacity ranges: the pass then emits the translation.
inline bool capacity_declared(const char* value) noexcept
{
    return value != nullptr && std::string_view{value} == "1";
}

// hbfsim_map_file's path for a capacity range (src/cuda_runtime/context.cpp).
//   Reference  the reference path, as without this mode (a daemon built with
//              MQSim; the range is read through the per-access helper, so it
//              serves helper modules: HBFSIM_FAST_IMPL=helper, the helper the
//              pass chose by itself, or the reference and hybrid models).
//   Fast       the FAST capacity path (this file).
//   Refuse     the run's modules are settle modules that cannot read this
//              range, and the reference path does not reach settle modules:
//              hbfsim_map_file returns HBFSIM_UNSUPPORTED and prints reason.
// The cases the PTX pass can see (pool claims, program obligations) are
// refused only when HBFSIM_FAST_IMPL=settle forced settle modules: the
// automatic choice takes the helper for them (fast_impl::capacity_fallback),
// and then the route is Reference.
enum class MapRoute { Reference, Fast, Refuse };
struct MapDecision {
    MapRoute route;
    const char* reason;
};
struct MapInputs {
    bool fast_model;   // the context's timing model is HBFSIM_MODEL_FAST
    bool declared;     // HBFSIM_CAPACITY=1
    bool settle;       // fast_impl::choose_from_environment().settle
    bool cache;        // ... with the HBM-cache claim (Choice::cache)
    bool interleaved;  // ... with the interleaved claim (Choice::interleaved)
    bool read_only;    // HBFSIM_RANGE_READ
    bool programs;     // the context keeps capacity program obligations
};
inline MapDecision map_route(const MapInputs& in) noexcept
{
    if (!in.fast_model || !in.declared || !in.settle) return {MapRoute::Reference, ""};
    if (in.cache) return {MapRoute::Refuse, "capacity_on_cached_pool"};
    if (in.interleaved) return {MapRoute::Refuse, "capacity_on_interleaved_pool"};
    if (in.programs) return {MapRoute::Refuse, "capacity_program_obligations"};
    if (!in.read_only) return {MapRoute::Refuse, "capacity_read_write"};
    return {MapRoute::Fast, ""};
}
// What to change for a refused range (printed with the reason).
inline const char* map_refusal_hint(std::string_view reason) noexcept
{
    if (reason == "capacity_read_write") {
        return "settle modules do not translate stores; map it read-only, or run with "
               "HBFSIM_FAST_IMPL=helper (reference path, daemon built with MQSim)";
    }
    if (reason == "capacity_on_cached_pool" || reason == "capacity_on_interleaved_pool") {
        return "HBFSIM_FAST_IMPL=settle built the modules with the pool's claim, which has no "
               "capacity translation; leave HBFSIM_FAST_IMPL unset (the pass then takes the "
               "helper and the range the reference path) or set it to helper";
    }
    if (reason == "capacity_program_obligations") {
        return "program obligations exist only on the reference path; leave HBFSIM_FAST_IMPL "
               "unset or set it to helper";
    }
    return "";
}

// One capacity range as the engine needs it.
struct Range {
    std::uint64_t base;
    std::uint64_t length;
    std::uint64_t file_offset;  // the range table's synthetic offset (bytes)
    std::uint32_t range_id;
};

struct Hull {
    bool ok{false};
    std::uint64_t begin{0};
    std::uint64_t pages{0};
    std::uint32_t shift{0};
};

// The capacity hull: page-aligned span of every capacity range.
inline Hull plan_hull(const std::vector<Range>& ranges, std::uint64_t page_bytes)
{
    Hull hull{};
    if (ranges.empty() || page_bytes == 0 || (page_bytes & (page_bytes - 1)) != 0) {
        return hull;
    }
    std::uint64_t low = UINT64_MAX, high = 0;
    for (const auto& r : ranges) {
        if (r.length == 0 || r.base > UINT64_MAX - r.length || r.base % page_bytes != 0 ||
            r.file_offset % page_bytes != 0) {
            return hull;
        }
        low = r.base < low ? r.base : low;
        high = r.base + r.length > high ? r.base + r.length : high;
    }
    while ((1ULL << hull.shift) != page_bytes) ++hull.shift;
    hull.begin = low;
    hull.pages = (high - low + page_bytes - 1) >> hull.shift;
    hull.ok = true;
    return hull;
}

// Hull page -> global logical page (file offset / page + page in the range),
// none for a hole between ranges or a page past the hull.
inline std::optional<std::uint64_t> logical_page_of(const std::vector<Range>& ranges,
                                                    const Hull& hull, std::uint64_t page)
{
    if (!hull.ok || page >= hull.pages) return std::nullopt;
    const auto address = hull.begin + (page << hull.shift);
    for (const auto& r : ranges) {
        if (address >= r.base && address - r.base < r.length) {
            return (r.file_offset >> hull.shift) + ((address - r.base) >> hull.shift);
        }
    }
    return std::nullopt;
}

// The entry of a hull page that lies between capacity ranges: its "frame" is
// the page's own address, so a load there keeps its address (memory that
// sits in a gap of the capacity hull, for example another allocation, is read
// in place). None for a page of a range or past the hull.
inline std::optional<std::uint64_t> gap_entry(const std::vector<Range>& ranges, const Hull& hull,
                                              std::uint64_t page)
{
    if (!hull.ok || page >= hull.pages || logical_page_of(ranges, hull, page)) {
        return std::nullopt;
    }
    return pte_entry(hull.begin + (page << hull.shift));
}

// Global logical page -> hull page (inverse of logical_page_of).
inline std::optional<std::uint64_t> hull_page_of(const std::vector<Range>& ranges,
                                                 const Hull& hull, std::uint64_t logical)
{
    if (!hull.ok) return std::nullopt;
    for (const auto& r : ranges) {
        const auto first = r.file_offset >> hull.shift;
        const auto count = (r.length + (1ULL << hull.shift) - 1) >> hull.shift;
        if (logical >= first && logical - first < count) {
            return ((r.base - hull.begin) >> hull.shift) + (logical - first);
        }
    }
    return std::nullopt;
}

// Mailbox, host and protocol side (the device half is the emitted
// __hbfsim_capacity_miss; these mirror it for tests).
inline void init_mailbox(MissSlot* slots, std::uint64_t n) noexcept
{
    for (std::uint64_t i = 0; i < n; ++i) {
        slots[i] = MissSlot{};
        slots[i].sequence = i;
    }
}
constexpr bool device_slot_free(std::uint64_t sequence, std::uint64_t ticket) noexcept
{
    return sequence == ticket;
}
constexpr bool device_slot_done(std::uint64_t sequence, std::uint64_t ticket) noexcept
{
    return sequence == ticket + 2;
}
constexpr std::uint64_t device_release_value(std::uint64_t ticket, std::uint64_t n) noexcept
{
    return ticket + n;
}
// The host takes tickets in order: the slot of 'cursor' once it is posted.
inline bool host_take(MissSlot* slots, std::uint64_t mask, std::uint64_t cursor,
                      std::uint64_t& page) noexcept
{
    auto& slot = slots[cursor & mask];
    if (std::atomic_ref<std::uint64_t>(slot.sequence).load(std::memory_order_acquire) !=
        cursor + 1) {
        return false;
    }
    page = std::atomic_ref<std::uint64_t>(slot.page).load(std::memory_order_relaxed);
    return true;
}
inline void host_complete(MissSlot* slots, std::uint64_t mask, std::uint64_t& cursor,
                          std::uint64_t result) noexcept
{
    auto& slot = slots[cursor & mask];
    std::atomic_ref<std::uint64_t>(slot.result).store(result, std::memory_order_relaxed);
    std::atomic_ref<std::uint64_t>(slot.sequence).store(cursor + 2, std::memory_order_release);
    ++cursor;
}

// Every grid still holding a translation published its tag before the
// page-table load. The page stores the largest such tag, so a smaller
// reader can still hold the frame even after a later reader has retired.
// Ignore gaps, settle-ring overruns and the timing filter's 32-bit wrap.
// A live older grid can conservatively pin a page it did not read.
inline bool reclaim_allowed(std::uint64_t touch, const Readers& readers)
{
    if (!touch) return true;
    for (auto tag : readers.active)
        if (tag && tag <= touch) return false;
    return true;
}

// Entries the host writes after a resolve (FastCapacity::prefill): the
// resolve runs without the engine's lock (the page service's lock is taken
// first on the eviction path), so a frame reuse can empty the page's entry,
// and give its frame to another page, between the resolve and the write.
// begin() before the resolve, invalidate() from the eviction veto when it
// empties an entry, finish() after the resolve: true when the page was not
// invalidated since its begin(), i.e. the frame the resolve returned still
// holds the page. Not thread-safe: the engine calls it under its lock.
class InstallGuard {
  public:
    std::uint64_t begin(std::uint64_t page)
    {
        ++pending_[page].count;
        return ++clock_;
    }
    void invalidate(std::uint64_t page)
    {
        const auto found = pending_.find(page);
        if (found != pending_.end()) found->second.invalidated = ++clock_;
    }
    bool finish(std::uint64_t page, std::uint64_t token)
    {
        const auto found = pending_.find(page);
        if (found == pending_.end()) return false;
        const bool valid = found->second.invalidated < token;
        if (--found->second.count == 0) pending_.erase(found);
        return valid;
    }
    [[nodiscard]] std::size_t pending() const noexcept { return pending_.size(); }

  private:
    struct Entry {
        std::uint64_t count{0};
        std::uint64_t invalidated{0};
    };
    std::unordered_map<std::uint64_t, Entry> pending_;
    std::uint64_t clock_{0};
};

#endif

}  // namespace hbfsim::fast_capacity