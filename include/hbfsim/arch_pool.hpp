#pragma once

// Architecture pools for the GPU-local timing fast path.
//
// One HBFSim context can model several non-native memory pools (HBF stacks on
// package, an off-package HBF device behind a link, an NVMe drive or array),
// an optional set-associative HBM cache in front of them, and an optional
// per-launch page filter that approximates the GPU L2 (one charge per page per
// kernel launch). Everything here is pure arithmetic and tag-array logic, so
// the same code runs in the device helper (with device atomics) and in the CPU
// unit tests (with sequential or std::atomic operations).
//
// Memory operations are passed in as an "Ops" object with this interface:
//   uint64 load64(const uint64*), void store64(uint64*, uint64),
//   bool cas64(uint64*, uint64& expected, uint64 desired),
//   void add64(uint64*, uint64), uint64 fetch_add64(uint64*, uint64) (returns
//   the old value), void fetch_max64(uint64*, uint64), uint32 load32(const uint32*),
//   void store32(uint32*, uint32), void lock(uint32*), void unlock(uint32*).
// DeviceArchOps below is the device implementation.
//
// Profile keys, ABI, and what has not been run on a GPU:
// docs/reference/arch-pools.md.

#include <atomic>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#include <cuda/atomic>
#define HBFSIM_HD __host__ __device__
#else
#define HBFSIM_HD
#endif

namespace hbfsim::arch {

inline constexpr std::uint64_t kTableMagic = 0x48424641504f4f31ULL;  // HBFAPOO1
inline constexpr std::uint32_t kTableVersion = 1;
inline constexpr std::uint32_t kMaxPools = 8;
inline constexpr std::uint32_t kMaxStacks = 16;
inline constexpr std::uint32_t kMaxWays = 32;
inline constexpr std::uint32_t kFilterWays = 4;
inline constexpr std::uint32_t kDefaultFilterSlots = 1U << 20;

// SharedControlHeader::reserved_device_state[] slots that publish the table.
// Both zero = no pools = the legacy single fast_channel_tail_ns path.
inline constexpr std::size_t kHeaderTableAddressSlot = 0;
inline constexpr std::size_t kHeaderTableBytesSlot = 1;

// SharedRangeRecord::reserved1 bits [7:0] select the range's pool:
// 0 = the profile's default pool, k = pool id k-1. Bits [63:8] must be zero.
inline constexpr std::uint64_t kRangePoolSelectorMask = 0xffULL;

enum class PoolKind : std::uint32_t { Hbf = 1, Nvme = 2, LinkRemote = 3 };
enum class ReplacementPolicy : std::uint32_t { Clock = 0, Random = 1 };

inline constexpr std::uint32_t kPoolPresent = 1U << 0;
inline constexpr std::uint32_t kPoolHasLink = 1U << 1;
inline constexpr std::uint32_t kPoolSharedWithNative = 1U << 2;
inline constexpr std::uint32_t kPoolHbmCached = 1U << 3;
inline constexpr std::uint32_t kPoolInterleaved = 1U << 4;

inline constexpr std::uint32_t kTableCacheEnabled = 1U << 0;
inline constexpr std::uint32_t kTableFilterEnabled = 1U << 1;

// Read-only after publication.
struct alignas(8) PoolParams {
    std::uint64_t read_latency_ns;
    std::uint64_t program_latency_ns;
    std::uint64_t bandwidth_bytes_per_s;  // whole pool; each stack gets 1/stacks
    std::uint64_t link_rtt_ns;
    std::uint64_t link_bandwidth_bytes_per_s;
    std::uint32_t stacks;
    std::uint32_t page_bytes;
    std::uint32_t kind;
    std::uint32_t flags;
    std::uint32_t id;
    std::uint32_t reserved;
};

// Mutated only by reserve_tail (fetch_max then fetch_add).
struct alignas(64) PoolTails {
    std::uint64_t stack_tail_ns[kMaxStacks];
    std::uint64_t link_tail_ns;
    std::uint64_t reserved[7];
};

// Mutated only by atomic add. service_ns is the unscaled no-queue service
// time summed over pool reservations; it excludes queueing delay.
struct alignas(64) PoolCounters {
    std::uint64_t requests;            // pool reservations (demand + prefetch)
    std::uint64_t demand_requests;
    std::uint64_t prefetch_requests;
    std::uint64_t bytes;
    std::uint64_t service_ns;
    std::uint64_t link_bytes;
    std::uint64_t shared_native_bytes;  // bytes on a link shared with native I/O
    std::uint64_t cache_hits;
    std::uint64_t cache_inflight_hits;  // hit on a page whose fill is in flight
    std::uint64_t cache_misses;         // demand misses
    std::uint64_t cache_evictions;
    std::uint64_t filter_repeats;       // repeat touches in one launch
    std::uint64_t prefetch_already_present;
    std::uint64_t reserved[3];
};

struct alignas(8) TagArrayDesc {
    std::uint64_t sets_address;     // TagSet[sets]
    std::uint64_t entries_address;  // TagEntry[sets * ways]
    std::uint32_t sets;
    std::uint32_t ways;
    std::uint32_t policy;
    std::uint32_t page_bytes;
    std::uint64_t seed;
};

// Per-set state, guarded by lock. hand is the CLOCK hand, or the access
// counter that seeds random replacement.
struct alignas(16) TagSet {
    std::uint32_t lock;
    std::uint32_t hand;
    // Low 32 bits: CLOCK references. High 32: sequence, odd during an
    // install. A speculative reader must not mark a different generation.
    std::uint64_t clock;
};

// tag = logical page + 1 (0 = empty). epoch is 0 for the HBM cache and the
// kernel launch id (%gridid) for the per-launch filter.
struct alignas(8) TagEntry {
    std::uint64_t tag;
    std::uint64_t ready_ns;
    std::uint64_t epoch;
};

struct alignas(64) ArchPoolTable {
    std::uint64_t magic;
    std::uint32_t version;
    std::uint32_t table_bytes;
    std::uint64_t generation;  // must equal SharedControlHeader::control_generation
    std::uint64_t allocation_bytes;
    std::uint32_t pool_count;
    std::uint32_t flags;
    std::uint32_t default_pool;
    std::uint32_t reserved0;
    TagArrayDesc cache;
    TagArrayDesc filter;
    PoolParams pools[kMaxPools];
    PoolTails tails[kMaxPools];
    PoolCounters counters[kMaxPools];
};

static_assert(sizeof(PoolParams) == 64);
static_assert(sizeof(PoolTails) == 192);
static_assert(sizeof(PoolCounters) == 128);
static_assert(sizeof(TagArrayDesc) == 40);
static_assert(sizeof(TagSet) == 16);
static_assert(sizeof(TagEntry) == 24);
static_assert(offsetof(ArchPoolTable, cache) == 48);
static_assert(offsetof(ArchPoolTable, pools) == 128);
static_assert(offsetof(ArchPoolTable, tails) == 640);
static_assert(offsetof(ArchPoolTable, counters) == 2176);
static_assert(sizeof(ArchPoolTable) == 3200);

// ------------------------------------------------------------- arithmetic

HBFSIM_HD constexpr std::uint64_t sat_add(std::uint64_t left,
                                          std::uint64_t right) noexcept
{
    return right > UINT64_MAX - left ? UINT64_MAX : left + right;
}

HBFSIM_HD constexpr std::uint64_t sat_mul(std::uint64_t left,
                                          std::uint32_t right) noexcept
{
    return right != 0 && left > UINT64_MAX / right ? UINT64_MAX : left * right;
}

HBFSIM_HD constexpr std::uint64_t max_u64(std::uint64_t left,
                                          std::uint64_t right) noexcept
{
    return left > right ? left : right;
}

HBFSIM_HD constexpr std::uint64_t mix64(std::uint64_t value) noexcept
{
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

// ceil(bytes * 1e9 / bandwidth); same rounding as device::fast_transfer_ns.
HBFSIM_HD constexpr std::uint64_t transfer_ns(
    std::uint32_t bytes, std::uint64_t bandwidth_bytes_per_s) noexcept
{
    if (bytes == 0 || bandwidth_bytes_per_s == 0) {
        return 0;
    }
    const auto numerator =
        static_cast<std::uint64_t>(bytes) * 1'000'000'000ULL;
    return (numerator + bandwidth_bytes_per_s - 1) / bandwidth_bytes_per_s;
}

// Transfer time of one page on one stack of a pool whose bandwidth is split
// evenly over stacks: ceil(bytes * stacks * 1e9 / pool bandwidth).
HBFSIM_HD constexpr std::uint64_t stack_transfer_ns(
    std::uint32_t bytes, std::uint32_t stacks,
    std::uint64_t pool_bandwidth_bytes_per_s) noexcept
{
    if (bytes == 0 || stacks == 0 || pool_bandwidth_bytes_per_s == 0) {
        return 0;
    }
    const auto scaled = static_cast<std::uint64_t>(bytes) * stacks;  // < 2^36
    if (scaled > UINT64_MAX / 1'000'000'000ULL) {
        return UINT64_MAX;
    }
    const auto numerator = scaled * 1'000'000'000ULL;
    return numerator / pool_bandwidth_bytes_per_s +
           (numerator % pool_bandwidth_bytes_per_s != 0 ? 1 : 0);
}

HBFSIM_HD constexpr std::uint64_t wait_ns(std::uint64_t ready_ns,
                                          std::uint64_t now_ns) noexcept
{
    return ready_ns > now_ns ? ready_ns - now_ns : 0;
}

struct ServiceBreakdown {
    std::uint64_t latency_ns{0};
    std::uint64_t media_transfer_ns{0};
    std::uint64_t link_transfer_ns{0};
    std::uint64_t link_rtt_ns{0};
    std::uint64_t service_ns{0};
    bool valid{false};
};

// Unloaded service time of one page: max(tR, page / (pool bandwidth / stacks))
// for the media (latency overlaps transfer, as in device::fast_service_ns),
// then the link transfer and one round trip if the pool sits behind a link.
HBFSIM_HD constexpr ServiceBreakdown pool_service(const PoolParams& pool,
                                                  std::uint32_t bytes,
                                                  std::uint32_t operation) noexcept
{
    if (operation > 1 || (pool.flags & kPoolPresent) == 0 || pool.stacks == 0 ||
        pool.stacks > kMaxStacks) {
        return {};
    }
    const bool has_link = (pool.flags & kPoolHasLink) != 0;
    ServiceBreakdown result{};
    result.latency_ns =
        operation == 0 ? pool.read_latency_ns : pool.program_latency_ns;
    result.media_transfer_ns =
        stack_transfer_ns(bytes, pool.stacks, pool.bandwidth_bytes_per_s);
    result.link_transfer_ns =
        has_link ? transfer_ns(bytes, pool.link_bandwidth_bytes_per_s) : 0;
    result.link_rtt_ns = has_link ? pool.link_rtt_ns : 0;
    if (result.latency_ns == 0 || result.media_transfer_ns == 0 ||
        (has_link && result.link_transfer_ns == 0)) {
        return {};
    }
    result.service_ns =
        sat_add(sat_add(max_u64(result.latency_ns, result.media_transfer_ns),
                        result.link_transfer_ns),
                result.link_rtt_ns);
    result.valid = true;
    return result;
}

// Bytes that cross a link shared with the GPU's native memory traffic (the
// HBM-side I/O in the daisy-chain topology). Native traffic itself is not
// slowed by the model; this count lets the analysis charge the contention.
HBFSIM_HD constexpr std::uint64_t shared_native_bytes(const PoolParams& pool,
                                                      std::uint32_t bytes) noexcept
{
    return (pool.flags & kPoolSharedWithNative) != 0 ? bytes : 0;
}

struct TailStep {
    std::uint64_t start{0};
    std::uint64_t end{0};
};

// FIFO reservation on one channel: start at the later of the channel tail and
// the earliest start; idle gaps before the tail are not back-filled.
HBFSIM_HD constexpr TailStep tail_step(std::uint64_t tail,
                                       std::uint64_t earliest_start,
                                       std::uint64_t duration) noexcept
{
    const auto start = max_u64(tail, earliest_start);
    return {start, sat_add(start, duration)};
}

// The reservation the device runs on a tail word, without a retry loop (the
// rule of hbfsim::device::reserve_channel): raise an idle tail to the
// earliest start, then take the duration with one fetch_add. Run sequentially
// it is tail_step. Under concurrency every reservation is a disjoint interval
// that starts at or after its own earliest start, and a busy channel is exact
// FIFO; requests that race on an idle tail all queue behind the largest
// earliest start among them (at most that spread of channel time is lost
// once per idle-to-busy transition). A compare-and-swap loop here made all
// first touches of a launch spin on one word (milliseconds per launch).
template <class Ops>
HBFSIM_HD TailStep reserve_tail(Ops& ops, std::uint64_t* tail,
                                std::uint64_t earliest_start,
                                std::uint64_t duration)
{
    if (ops.load64(tail) < earliest_start) {
        ops.fetch_max64(tail, earliest_start);
    }
    const auto start = ops.fetch_add64(tail, duration);
    return {start, sat_add(start, duration)};
}

struct PoolSchedule {
    std::uint64_t media_start{0};
    std::uint64_t media_end{0};
    std::uint64_t media_ready{0};
    std::uint64_t link_start{0};
    std::uint64_t link_end{0};
    std::uint64_t ready_ns{0};
    ServiceBreakdown service{};
    std::uint32_t stack{0};
    bool valid{false};
};

// Reserve one page on a pool. The page goes to stack (page mod stacks); the
// media stage reserves the per-stack transfer on that stack's tail and is done
// at max(arrival + tR, transfer end). A linked pool then reserves the link
// transfer on the pool's single link tail starting at media ready, and the
// round trip is added once. Every duration is multiplied by time_scale.
template <class Ops>
HBFSIM_HD PoolSchedule reserve_pool(Ops& ops, ArchPoolTable& table,
                                    std::uint32_t pool, std::uint64_t page,
                                    std::uint32_t bytes, std::uint32_t operation,
                                    std::uint64_t arrival,
                                    std::uint32_t time_scale)
{
    if (pool >= kMaxPools || time_scale == 0) {
        return {};
    }
    const auto& params = table.pools[pool];
    PoolSchedule schedule{};
    schedule.service = pool_service(params, bytes, operation);
    if (!schedule.service.valid) {
        return {};
    }
    schedule.stack = static_cast<std::uint32_t>(page % params.stacks);
    auto& tails = table.tails[pool];
    const auto media = reserve_tail(
        ops, &tails.stack_tail_ns[schedule.stack], arrival,
        sat_mul(schedule.service.media_transfer_ns, time_scale));
    schedule.media_start = media.start;
    schedule.media_end = media.end;
    schedule.media_ready = max_u64(
        sat_add(arrival, sat_mul(schedule.service.latency_ns, time_scale)),
        media.end);
    if ((params.flags & kPoolHasLink) != 0) {
        const auto link = reserve_tail(
            ops, &tails.link_tail_ns, schedule.media_ready,
            sat_mul(schedule.service.link_transfer_ns, time_scale));
        schedule.link_start = link.start;
        schedule.link_end = link.end;
        schedule.ready_ns =
            sat_add(link.end, sat_mul(schedule.service.link_rtt_ns, time_scale));
    } else {
        schedule.link_start = schedule.media_ready;
        schedule.link_end = schedule.media_ready;
        schedule.ready_ns = schedule.media_ready;
    }
    schedule.valid = true;
    return schedule;
}

// ------------------------------------------------------------- pool choice

HBFSIM_HD constexpr std::uint64_t encode_range_pool(std::uint32_t pool_id) noexcept
{
    return static_cast<std::uint64_t>(pool_id) + 1;
}

struct PoolSelection {
    std::uint32_t index{0};
    bool valid{false};
};

HBFSIM_HD constexpr PoolSelection select_pool(const ArchPoolTable& table,
                                              std::uint64_t reserved1) noexcept
{
    if ((reserved1 & ~kRangePoolSelectorMask) != 0) {
        return {};
    }
    const auto selector = reserved1 & kRangePoolSelectorMask;
    const auto id = selector == 0 ? static_cast<std::uint64_t>(table.default_pool)
                                  : selector - 1;
    if (id >= kMaxPools ||
        (table.pools[static_cast<std::uint32_t>(id)].flags & kPoolPresent) == 0) {
        return {};
    }
    return {static_cast<std::uint32_t>(id), true};
}

enum class TableState : std::uint32_t { Absent = 0, Valid = 1, Invalid = 2 };

// Classify the header slots. Absent keeps the legacy path; Invalid must make
// the access Unsupported (never silently fall back to the legacy path).
HBFSIM_HD constexpr TableState classify_table(
    std::uint64_t address, std::uint64_t bytes, const ArchPoolTable* table,
    std::uint64_t expected_generation) noexcept
{
    if (address == 0 && bytes == 0) {
        return TableState::Absent;
    }
    if (address == 0 || bytes != sizeof(ArchPoolTable) || table == nullptr ||
        address % alignof(ArchPoolTable) != 0) {
        return TableState::Invalid;
    }
    return table->magic == kTableMagic && table->version == kTableVersion &&
                   table->table_bytes == sizeof(ArchPoolTable) &&
                   table->generation == expected_generation &&
                   table->default_pool < kMaxPools
               ? TableState::Valid
               : TableState::Invalid;
}

// ------------------------------------------------------------- tag arrays

enum class TagOutcome : std::uint32_t { Miss = 0, Hit = 1, Failed = 2 };

struct FillResult {
    std::uint64_t ready_ns{0};
    bool valid{false};
};

struct TagResult {
    TagOutcome outcome{TagOutcome::Failed};
    std::uint64_t ready_ns{0};
    std::uint64_t evicted_tag{0};
    bool evicted{false};
};

// Demand and prefetch writers both hold the set lock. Bracket a tag
// replacement with a sequence change for FAST readers outside that lock.
// A reader that observes any new field must also see the odd sequence
// (or a later value) on its final check. Filter entries have no such readers.
HBFSIM_HD inline void tag_release_fence()
{
#if defined(__CUDA_ARCH__)
    cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_device);
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

inline constexpr std::uint64_t kInstalling = 1ULL << 32;
inline constexpr std::uint64_t kSequenceMask = 0xffffffff00000000ULL;

// Mark a hit only in the generation that supplied its tag and ready time.
// A concurrent OR may change other bits, but cannot invalidate the hit.
// A writer changing the sequence forces a retry under the set lock.
template <class Ops>
HBFSIM_HD bool mark_reference(Ops& ops, TagSet& header, std::uint64_t snapshot,
                              std::uint32_t way)
{
    const auto bit = 1ULL << way;
    auto observed = ops.load64(&header.clock);
    while (((snapshot ^ observed) & kSequenceMask) == 0) {
        if ((observed & bit) != 0 || ops.cas64(&header.clock, observed, observed | bit)) return true;
    }
    return false;
}

// The writer owns the set lock. Atomically close the generation and take
// the latest reference bits before CLOCK scans the ways. A concurrent hit
// that wins the CAS is included. A later one cannot alter this generation.
template <class Ops>
HBFSIM_HD std::uint64_t begin_install(Ops& ops, TagSet& header, std::uint64_t snapshot)
{
    while (!ops.cas64(&header.clock, snapshot, snapshot | kInstalling)) {}
    tag_release_fence();
    return snapshot;
}

template <class Ops>
HBFSIM_HD void install_tag(Ops& ops, TagSet& header, TagEntry& entry,
                           std::uint64_t key, std::uint64_t ready, std::uint64_t epoch,
                           std::uint64_t snapshot, std::uint32_t refs)
{
    ops.store64(&entry.tag, key);
    ops.store64(&entry.ready_ns, ready);
    ops.store64(&entry.epoch, epoch);
    if (epoch == 0) {
        tag_release_fence();
        ops.store64(&header.clock, ((snapshot & kSequenceMask) + 2 * kInstalling) | refs);
    } else {
        ops.store64(&header.clock, refs);  // launch filter has no speculative readers
    }
}

// Look up (key, epoch) in a set-associative array under the set lock. A hit
// returns the entry's ready_ns (a fill still in flight has ready_ns > now). A
// miss calls fill() while holding the lock, so concurrent misses on the same
// page cannot both charge, then installs the entry with fill's ready_ns.
//
// Victim order: an empty way, then a way from an older epoch, then the
// policy. CLOCK (second chance) skips ways whose fill is still in flight
// while any filled way remains; random uses mix64(seed, key, set, counter).
template <class Ops, class Fill>
HBFSIM_HD TagResult tag_access(Ops& ops, const TagArrayDesc& desc,
                               std::uint64_t key, std::uint64_t epoch,
                               std::uint64_t now, const Fill& fill)
{
    if (desc.sets == 0 || desc.ways == 0 || desc.ways > kMaxWays || key == 0 ||
        desc.sets_address == 0 || desc.entries_address == 0) {
        return {};
    }
    const auto set = static_cast<std::uint32_t>(mix64(key) % desc.sets);
    auto* sets = reinterpret_cast<TagSet*>(
        static_cast<std::uintptr_t>(desc.sets_address));
    auto* entries = reinterpret_cast<TagEntry*>(
                        static_cast<std::uintptr_t>(desc.entries_address)) +
                    static_cast<std::uint64_t>(set) * desc.ways;
    auto& header = sets[set];
    ops.lock(&header.lock);
    auto snapshot = ops.load64(&header.clock);
    for (std::uint32_t way = 0; way < desc.ways; ++way) {
        if (ops.load64(&entries[way].tag) == key &&
            ops.load64(&entries[way].epoch) == epoch) {
            const auto ready = ops.load64(&entries[way].ready_ns);
            if (epoch == 0) (void)mark_reference(ops, header, snapshot, way);
            else ops.store64(&header.clock, snapshot | (1U << way));
            ops.unlock(&header.lock);
            return {TagOutcome::Hit, ready, 0, false};
        }
    }
    const FillResult filled = fill();
    if (!filled.valid) {
        ops.unlock(&header.lock);
        return {};
    }
    if (epoch == 0) snapshot = begin_install(ops, header, snapshot);
    auto ref_mask = static_cast<std::uint32_t>(snapshot);
    std::uint32_t victim = desc.ways;
    for (std::uint32_t way = 0; way < desc.ways && victim == desc.ways; ++way) {
        if (ops.load64(&entries[way].tag) == 0) {
            victim = way;
        }
    }
    for (std::uint32_t way = 0; way < desc.ways && victim == desc.ways; ++way) {
        if (ops.load64(&entries[way].epoch) != epoch) {
            victim = way;
        }
    }
    if (victim == desc.ways) {
        auto hand = ops.load32(&header.hand);
        if (desc.policy == static_cast<std::uint32_t>(ReplacementPolicy::Random)) {
            victim = static_cast<std::uint32_t>(
                mix64(desc.seed ^ key ^ (static_cast<std::uint64_t>(set) << 32) ^
                      hand) %
                desc.ways);
            ops.store32(&header.hand, hand + 1);
        } else {
            hand %= desc.ways;
            for (std::uint32_t scanned = 0; scanned < 2 * desc.ways; ++scanned) {
                const auto way = hand;
                hand = (hand + 1) % desc.ways;
                if (ops.load64(&entries[way].ready_ns) > now) {
                    continue;  // fill in flight: not evictable yet
                }
                if ((ref_mask & (1U << way)) != 0) {
                    ref_mask &= ~(1U << way);
                    continue;
                }
                victim = way;
                break;
            }
            if (victim == desc.ways) {  // every way still filling
                victim = hand;
                hand = (hand + 1) % desc.ways;
            }
            ops.store32(&header.hand, hand);
        }
    }
    const auto old_tag = ops.load64(&entries[victim].tag);
    const bool evicted =
        old_tag != 0 && ops.load64(&entries[victim].epoch) == epoch;
    install_tag(ops, header, entries[victim], key, filled.ready_ns, epoch,
                snapshot, ref_mask | (1U << victim));
    ops.unlock(&header.lock);
    return {TagOutcome::Miss, filled.ready_ns, evicted ? old_tag : 0, evicted};
}

// ------------------------------------------------------------- full access

enum class CacheOutcome : std::uint32_t {
    None = 0,         // no HBM cache in this profile
    Hit = 1,          // resident and filled: native, no charge
    InflightHit = 2,  // resident, fill in flight: wait until ready_ns
    Miss = 3,         // pool charge, then installed
    Bypass = 4,       // cache exists but not for this pool / this write
};

enum class FilterOutcome : std::uint32_t { None = 0, First = 1, Repeat = 2 };

struct AccessOutcome {
    bool valid{false};
    bool charged{false};          // a pool reservation was made
    std::uint64_t ready_ns{0};    // wait until this device time
    std::uint64_t service_ns{0};  // unscaled service of the reservation, if any
    CacheOutcome cache{CacheOutcome::None};
    FilterOutcome filter{FilterOutcome::None};
};

template <class Ops>
HBFSIM_HD void account_reservation(Ops& ops, ArchPoolTable& table,
                                   std::uint32_t pool,
                                   const PoolSchedule& schedule,
                                   std::uint32_t bytes, bool demand)
{
    auto& counters = table.counters[pool];
    const auto& params = table.pools[pool];
    ops.add64(&counters.requests, 1);
    ops.add64(demand ? &counters.demand_requests : &counters.prefetch_requests, 1);
    ops.add64(&counters.bytes, bytes);
    ops.add64(&counters.service_ns, schedule.service.service_ns);
    if ((params.flags & kPoolHasLink) != 0) {
        ops.add64(&counters.link_bytes, bytes);
    }
    const auto shared = shared_native_bytes(params, bytes);
    if (shared != 0) {
        ops.add64(&counters.shared_native_bytes, shared);
    }
}

// Fill functor for the HBM cache: reserve the pool and account it.
template <class Ops>
struct PoolFill {
    Ops* ops;
    ArchPoolTable* table;
    std::uint32_t pool;
    std::uint64_t page;
    std::uint32_t bytes;
    std::uint64_t now;
    std::uint32_t time_scale;
    bool demand;
    PoolSchedule* schedule;
    HBFSIM_HD FillResult operator()() const
    {
        *schedule = reserve_pool(*ops, *table, pool, page, bytes, 0, now,
                                 time_scale);
        if (!schedule->valid) {
            return {};
        }
        account_reservation(*ops, *table, pool, *schedule, bytes, demand);
        return {schedule->ready_ns, true};
    }
};

// Everything after the per-launch filter: HBM cache (reads of cached pools)
// or a direct pool reservation (uncached pools, and writes, which are
// write-through and do not allocate).
template <class Ops>
HBFSIM_HD AccessOutcome charge_access(Ops& ops, ArchPoolTable& table,
                                      std::uint32_t pool, std::uint64_t page,
                                      std::uint32_t bytes, std::uint32_t operation,
                                      std::uint64_t now, std::uint32_t time_scale)
{
    AccessOutcome out{};
    if (pool >= kMaxPools || (table.pools[pool].flags & kPoolPresent) == 0) {
        return out;
    }
    auto& counters = table.counters[pool];
    const bool cache_enabled = (table.flags & kTableCacheEnabled) != 0;
    const bool cached =
        cache_enabled && (table.pools[pool].flags & kPoolHbmCached) != 0;
    if (cached && operation == 0) {
        PoolSchedule schedule{};
        const PoolFill<Ops> fill{&ops, &table, pool, page, bytes,
                                 now, time_scale, true, &schedule};
        const auto result = tag_access(ops, table.cache, page + 1, 0, now, fill);
        if (result.outcome == TagOutcome::Failed) {
            return out;
        }
        out.valid = true;
        out.ready_ns = result.ready_ns;
        if (result.outcome == TagOutcome::Hit) {
            const bool inflight = result.ready_ns > now;
            out.cache = inflight ? CacheOutcome::InflightHit : CacheOutcome::Hit;
            ops.add64(inflight ? &counters.cache_inflight_hits
                               : &counters.cache_hits,
                      1);
            return out;
        }
        out.charged = true;
        out.service_ns = schedule.service.service_ns;
        out.cache = CacheOutcome::Miss;
        ops.add64(&counters.cache_misses, 1);
        if (result.evicted) {
            ops.add64(&counters.cache_evictions, 1);
        }
        return out;
    }
    const auto schedule = reserve_pool(ops, table, pool, page, bytes, operation,
                                       now, time_scale);
    if (!schedule.valid) {
        return out;
    }
    account_reservation(ops, table, pool, schedule, bytes, true);
    out.valid = true;
    out.charged = true;
    out.ready_ns = schedule.ready_ns;
    out.service_ns = schedule.service.service_ns;
    out.cache = cache_enabled ? CacheOutcome::Bypass : CacheOutcome::None;
    return out;
}

template <class Ops>
struct ChargeFill {
    Ops* ops;
    ArchPoolTable* table;
    std::uint32_t pool;
    std::uint64_t page;
    std::uint32_t bytes;
    std::uint32_t operation;
    std::uint64_t now;
    std::uint32_t time_scale;
    AccessOutcome* out;
    HBFSIM_HD FillResult operator()() const
    {
        *out = charge_access(*ops, *table, pool, page, bytes, operation, now,
                             time_scale);
        return {out->ready_ns, out->valid};
    }
};

// One demand access by a warp-instruction page group. page is the logical
// page (media logical address / page bytes); epoch is the kernel launch id.
// The caller waits until ready_ns unless the zero-injected-wait control is set.
template <class Ops>
HBFSIM_HD AccessOutcome arch_access(Ops& ops, ArchPoolTable& table,
                                    std::uint32_t pool, std::uint64_t page,
                                    std::uint32_t bytes, std::uint32_t operation,
                                    std::uint64_t now, std::uint64_t epoch,
                                    std::uint32_t time_scale)
{
    if (pool >= kMaxPools || (table.pools[pool].flags & kPoolPresent) == 0 ||
        operation > 1 || page == UINT64_MAX) {
        return {};
    }
    if ((table.flags & kTableFilterEnabled) == 0) {
        return charge_access(ops, table, pool, page, bytes, operation, now,
                             time_scale);
    }
    AccessOutcome out{};
    const ChargeFill<Ops> fill{&ops, &table, pool, page, bytes,
                               operation, now, time_scale, &out};
    const auto result = tag_access(ops, table.filter, page + 1, epoch, now, fill);
    if (result.outcome == TagOutcome::Failed) {
        return {};
    }
    if (result.outcome == TagOutcome::Hit) {
        ops.add64(&table.counters[pool].filter_repeats, 1);
        AccessOutcome repeat{};
        repeat.valid = true;
        repeat.ready_ns = result.ready_ns;  // wait for the first touch's data
        repeat.filter = FilterOutcome::Repeat;
        return repeat;
    }
    out.filter = FilterOutcome::First;
    return out;
}

struct PrefetchOutcome {
    bool valid{false};
    bool issued{false};  // false: page already resident or in flight
    std::uint64_t ready_ns{0};
};

// A hit, including an in-flight fill, updates CLOCK under the normal set
// lock. On a miss, leave the set untouched for ordered bandwidth reservation.
struct NoPrefetchFill {
    HBFSIM_HD FillResult operator()() const { return {}; }
};

template <class Ops>
HBFSIM_HD bool prefetch_hit(Ops& ops, ArchPoolTable& table,
                             std::uint32_t pool, std::uint64_t page)
{
    if (pool >= kMaxPools || (table.flags & kTableCacheEnabled) == 0 ||
        (table.pools[pool].flags & (kPoolPresent | kPoolHbmCached)) !=
            (kPoolPresent | kPoolHbmCached)) {
        return false;
    }
    if (tag_access(ops, table.cache, page + 1, 0, 0, NoPrefetchFill{}).outcome !=
        TagOutcome::Hit) {
        return false;
    }
    ops.add64(&table.counters[pool].prefetch_already_present, 1);
    return true;
}

// Device half of a prefetch: reserve pool bandwidth now and record the fill's
// completion time in the HBM cache tag, so a later demand access waits only
// for what is left. Only pools behind the HBM cache can be prefetched.
template <class Ops>
HBFSIM_HD PrefetchOutcome arch_prefetch_page(Ops& ops, ArchPoolTable& table,
                                             std::uint32_t pool, std::uint64_t page,
                                             std::uint32_t bytes, std::uint64_t now,
                                             std::uint32_t time_scale)
{
    if (pool >= kMaxPools || (table.pools[pool].flags & kPoolPresent) == 0 ||
        (table.flags & kTableCacheEnabled) == 0 ||
        (table.pools[pool].flags & kPoolHbmCached) == 0 || page == UINT64_MAX) {
        return {};
    }
    PoolSchedule schedule{};
    const PoolFill<Ops> fill{&ops, &table, pool, page, bytes,
                             now, time_scale, false, &schedule};
    const auto result = tag_access(ops, table.cache, page + 1, 0, now, fill);
    if (result.outcome == TagOutcome::Failed) {
        return {};
    }
    if (result.outcome == TagOutcome::Hit) {
        ops.add64(&table.counters[pool].prefetch_already_present, 1);
        return {true, false, result.ready_ns};
    }
    if (result.evicted) {
        ops.add64(&table.counters[pool].cache_evictions, 1);
    }
    return {true, true, result.ready_ns};
}

// ------------------------------------------------------------- layout

struct ArchPoolLayout {
    std::uint64_t cache_sets_offset{0};
    std::uint64_t cache_entries_offset{0};
    std::uint64_t filter_sets_offset{0};
    std::uint64_t filter_entries_offset{0};
    std::uint64_t total_bytes{0};
};

HBFSIM_HD constexpr std::uint64_t align64(std::uint64_t value) noexcept
{
    return (value + 63U) & ~std::uint64_t{63U};
}

// One device allocation: table, cache sets, cache entries, filter sets,
// filter entries, each 64-byte aligned.
HBFSIM_HD constexpr ArchPoolLayout arch_pool_layout(std::uint32_t cache_sets,
                                                    std::uint32_t cache_ways,
                                                    std::uint32_t filter_sets,
                                                    std::uint32_t filter_ways) noexcept
{
    ArchPoolLayout layout{};
    auto offset = align64(sizeof(ArchPoolTable));
    layout.cache_sets_offset = offset;
    offset = align64(offset + static_cast<std::uint64_t>(cache_sets) * sizeof(TagSet));
    layout.cache_entries_offset = offset;
    offset = align64(offset + static_cast<std::uint64_t>(cache_sets) * cache_ways *
                                  sizeof(TagEntry));
    layout.filter_sets_offset = offset;
    offset = align64(offset + static_cast<std::uint64_t>(filter_sets) * sizeof(TagSet));
    layout.filter_entries_offset = offset;
    offset = align64(offset + static_cast<std::uint64_t>(filter_sets) * filter_ways *
                                  sizeof(TagEntry));
    layout.total_bytes = offset;
    return layout;
}

// ------------------------------------------------------------- device ops

#if defined(__CUDACC__)
// Device-memory atomics for the table, tails, counters and tag arrays. All
// tag-array fields are read and written through relaxed device-scope atomics
// inside the set lock (acquire on lock, release on unlock), so no thread
// reads a stale L1 copy.
struct DeviceArchOps {
    __host__ __device__ std::uint64_t load64(const std::uint64_t* p) const
    {
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> value(
            *const_cast<std::uint64_t*>(p));
        return value.load(cuda::memory_order_relaxed);
    }
    __host__ __device__ void store64(std::uint64_t* p, std::uint64_t v) const
    {
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> value(*p);
        value.store(v, cuda::memory_order_relaxed);
    }
    __host__ __device__ bool cas64(std::uint64_t* p, std::uint64_t& expected,
                                   std::uint64_t desired) const
    {
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> value(*p);
        return value.compare_exchange_weak(expected, desired,
                                           cuda::memory_order_relaxed,
                                           cuda::memory_order_relaxed);
    }
    __host__ __device__ void add64(std::uint64_t* p, std::uint64_t v) const
    {
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> value(*p);
        (void)value.fetch_add(v, cuda::memory_order_relaxed);
    }
    __host__ __device__ std::uint64_t fetch_add64(std::uint64_t* p,
                                                  std::uint64_t v) const
    {
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> value(*p);
        return value.fetch_add(v, cuda::memory_order_relaxed);
    }
    __host__ __device__ void fetch_max64(std::uint64_t* p, std::uint64_t v) const
    {
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> value(*p);
        (void)value.fetch_max(v, cuda::memory_order_relaxed);
    }
    __host__ __device__ std::uint32_t load32(const std::uint32_t* p) const
    {
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> value(
            *const_cast<std::uint32_t*>(p));
        return value.load(cuda::memory_order_relaxed);
    }
    __host__ __device__ void store32(std::uint32_t* p, std::uint32_t v) const
    {
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> value(*p);
        value.store(v, cuda::memory_order_relaxed);
    }
    __host__ __device__ void or32(std::uint32_t* p, std::uint32_t bits) const
    {
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> word(*p);
        (void)word.fetch_or(bits, cuda::memory_order_relaxed);
    }
    __host__ __device__ void lock(std::uint32_t* p) const
    {
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> word(*p);
        for (;;) {
            std::uint32_t expected = 0;
            if (word.compare_exchange_weak(expected, 1U,
                                           cuda::memory_order_acquire,
                                           cuda::memory_order_relaxed)) {
                return;
            }
#if defined(__CUDA_ARCH__)
            __nanosleep(32);
#endif
        }
    }
    __host__ __device__ void unlock(std::uint32_t* p) const
    {
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> word(*p);
        word.store(0U, cuda::memory_order_release);
    }
};
#endif

}  // namespace hbfsim::arch

#undef HBFSIM_HD
