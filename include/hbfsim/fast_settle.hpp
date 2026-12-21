#pragma once

// FAST settle: the kernel only logs the first touch of each page in a launch
// (no call, no wait at the load), and the last warp of the launch settles the
// modeled HBF delay once, at the launch boundary.
//
// Device side: the PTX pass (src/ptxpass_hbf/transform.cpp, fast_settle
// mode) emits, before each global load, an inline test of the address
// against the page-state array described here; __hbfsim_settle_enter and
// __hbfsim_settle_exit (src/cuda_runtime/device/hbf_device.cu) bracket the
// kernel. Host side: the runtime builds the page-state array and the
// descriptor whenever the range table changes (src/cuda_runtime/context.cpp)
// and publishes the area through ControlSnapshotHead::fast_area_address.
//
// Delay rule for one launch that touched P distinct registered pages, whose
// longest sequence of first touches is K. A thread's sequence counts the pages
// it found untouched in this launch, in program order; a warp's is the longest
// of its threads'. K is the longest warp sequence times the launch's waves,
// counted over the blocks that read a registered page (busy threads / block
// threads, rounded up; blocks that return before any such load, like the
// padding blocks of vLLM's fused_moe_kernel, free their SM slot at once),
// ceil(busy blocks / (blocks per SM x SMs)) with blocks per SM limited by the SM's
// thread, block, shared-memory and register limits (later waves of blocks
// touch their pages after earlier ones end; the block's shared memory is read
// on the device, %total_smem_size, plus the per-block reservation; the
// registers are the NATIVE kernel's, which the PTX pass reads with ptxas on
// the unmodified module and passes to the exit call, so the waves are those
// of the kernel being modeled, not of the instrumented one; without ptxas the
// register limit is left out and the count is the fewest waves possible):
//   delay = max(K x page service, ceil(P / stacks) x per-stack transfer,
//               linked pool: P x link transfer + link round trip)
// with every time multiplied by time_scale. page service is
// arch::pool_service (max(tR, transfer) + link terms). This is the analytic
// value of the per-launch page filter with every request arriving at the
// launch start; the GPU's own overlap of the wait with the kernel's work is
// not modeled (the delay is added after the work), so a launch's modeled time
// can exceed the in-kernel-wait model by at most that launch's native time.

#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_latency.hpp>
#include <hbfsim/fast_settle_cache.hpp>

#include <cstddef>
#include <cstdint>

#if !defined(__CUDACC_RTC__) && !defined(__CUDA_ARCH__)
#include <algorithm>
#include <utility>
#include <vector>
#endif

#if defined(__CUDACC__)
#define HBFSIM_SETTLE_HD __host__ __device__
#else
#define HBFSIM_SETTLE_HD
#endif

namespace hbfsim::fast_settle {

inline constexpr std::uint64_t kDescriptorMagic = 0x484246534554'4c31ULL;  // HBFSETL1
inline constexpr std::uint32_t kNever = 0xffffffffU;  // page outside every range
inline constexpr std::uint32_t kLaunchSlots = 4096;
inline constexpr std::uint32_t kRecordSlots = 4096;
// Set in the registers argument of __hbfsim_settle_exit by a module built
// with the consume-point wait: its kernels already waited for their pages,
// so the launch is recorded with the settle rule but no delay is applied.
inline constexpr std::uint32_t kConsumeExitFlag = 0x80000000U;
// Set by a module built with the re-fetch option (TransformRequest::
// fast_refetch); bits 8..28 of the registers argument then carry the
// entry's signature hash (refetch_kernel_hash).
inline constexpr std::uint32_t kRefetchExitFlag = 0x20000000U;
inline constexpr std::uint32_t kRegistersMask = 0xffU;
// Set by a module built with the computed-stall variant: the chain argument
// of __hbfsim_settle_exit is the thread's stall in ns, and the launch delay is
// slack_delay_ns.
inline constexpr std::uint32_t kSlackExitFlag = 0x40000000U;
inline constexpr std::uint64_t kMaxStatePages = 1ULL << 28;  // 1 GiB of states
// Waves of a launch tracked one by one for the latency term: the first
// kWaveBuckets in the launch slot's buckets (Area::wave_latency), later ones
// in a run of the wave arena the first late writer reserves
// (Area::wave_arena, a ring of kWaveArena entries).
inline constexpr std::uint32_t kWaveBuckets = 32;
inline constexpr std::uint32_t kWaveArena = 1U << 16;
inline constexpr std::uint64_t kWaveArenaBusy = ~0ULL;  // wave_arena_base being reserved

enum class Mode : std::uint32_t { Apply = 0, Accumulate = 1 };

struct alignas(64) Descriptor {
    std::uint64_t magic;
    std::uint64_t generation;        // control generation it was built for
    std::uint64_t hull_begin;        // address of page 0
    std::uint64_t hull_pages;        // entries in page_states
    std::uint64_t page_states;       // device address of uint32[hull_pages]
    std::uint32_t page_shift;        // log2(page bytes)
    std::uint32_t mode;              // Mode
    std::uint32_t stacks;
    std::uint32_t has_link;
    std::uint64_t page_service_ns;   // scaled, one page, no queueing
    std::uint64_t stack_transfer_ns; // scaled, one page on one stack
    std::uint64_t link_transfer_ns;  // scaled
    std::uint64_t link_rtt_ns;       // scaled
    std::uint64_t unscaled_page_service_ns;
    std::uint64_t request_timeout_ns;
    std::uint32_t misaligned_ranges;
    std::uint32_t sm_count;           // device limits for the wave count;
    std::uint32_t max_threads_per_sm; // 0 = unknown (one wave)
    std::uint32_t max_blocks_per_sm;
    std::uint32_t max_smem_per_sm;         // bytes; 0 = unknown (no limit)
    std::uint32_t reserved_smem_per_block; // bytes the driver keeps per block
    std::uint32_t max_regs_per_sm;         // 0 = unknown (no register limit)
    std::uint32_t interleaved;  // share each stack with native traffic
    // Consume variants: page service (low half) and per-page pool transfer
    // in ps (high half), fast_settle::consume_view (kConsumeViewOffset).
    std::uint64_t consume_view;
    std::uint64_t stack_transfer_ps; // scaled, one page on one stack, picoseconds
    std::uint64_t link_transfer_ps;  // scaled, one page on the link, picoseconds
    // Safety cap of the settle wait (ns); 0 = none: the wait lasts the
    // modeled delay (HBFSIM_FAST_WAIT_CAP_NS). Hits count in Totals::timeouts.
    std::uint64_t wait_cap_ns;
    // Re-fetch option: device address of uint32[hull_pages], the block
    // (linear index + 1) that claimed each page in its launch; 0 = off.
    std::uint64_t refetch_owners;
    // HBM cache in front of the pool (fast_settle_cache.hpp): the device
    // address of the architecture pool table whose cache tag array the
    // claims use, and kDescriptorCacheOn when the pool is behind the cache.
    std::uint64_t arch_table;
    std::uint64_t cache;
};
static_assert(sizeof(Descriptor) == 192);

// Registers are allocated to a warp in units of this many (sm_50 and later).
inline constexpr std::uint64_t kRegisterAllocationUnit = 256;

// One producer and consumer per launch slot. A nonzero page count
// publishes a request. Returning it to zero publishes the duration.
struct LinkMailbox {
    std::uint64_t pages, elapsed_ns, duration_ns;
};

// Running totals, written by the settling warp of each launch.
struct alignas(64) Totals {
    std::uint64_t launches;
    std::uint64_t pages;
    std::uint64_t delay_ns;
    std::uint64_t realized_ns;
    std::uint64_t max_chain;
    std::uint64_t timeouts;
    std::uint64_t latency_ns;  // sum of the launches' latency terms
    // Consume wait: end of the pool queue in ps after consume_base_ns
    // (kConsumeTailOffset), and the %globaltimer ns the queue counts from,
    // set by the first wait-variant launch (kConsumeBaseOffset).
    std::uint64_t consume_tail_ps;
    std::uint64_t consume_base_ns;
    std::uint64_t shared_mailboxes; // mapped LinkMailbox[kLaunchSlots] or 0
    std::uint64_t busiest_stack_pages;  // sum of per-launch maxima
    std::uint64_t serial_start_ns;
    std::uint64_t serial_grid;
    std::uint64_t serial_launches;
    // FAST capacity (include/hbfsim/fast_capacity.hpp): device address of
    // the capacity area, 0 when the context maps no capacity range here.
    // Host-written; read by the prologue of modules built with the capacity
    // sequence.
    std::uint64_t capacity_area;
    std::uint64_t reserved1;
};
static_assert(sizeof(Totals) == 128);

// Per-launch accumulation, indexed by %gridid modulo kLaunchSlots; the
// settling warp clears it.
struct alignas(64) LaunchSlot {
    std::uint64_t packed;   // first touches << 32 | threads arrived
    std::uint64_t chain;
    std::uint64_t pages;    // launches of 2^32 threads or more only
    std::uint64_t threads;  // launches of 2^32 threads or more only
    std::uint64_t accesses;       // in-range loads (request accounting on only)
    std::uint64_t access_bytes;   // their bytes
    std::uint64_t busy_threads;   // threads that read at least one registered page
    std::uint64_t latency;        // largest warp sum of first-touch latencies (ns)
    std::uint64_t start;          // ~(earliest %globaltimer at entry); 0 = unset
    std::uint64_t refetch_multi;  // re-fetch option: a page was read by two blocks
    std::uint64_t wave_arena_base;  // 1 + first wave-arena entry of the launch; 0 none
    std::uint64_t request_bytes;    // request_bytes_word of the smallest request; 0 none
    // HBM cache claims (fast_settle_cache.hpp): the longest per-warp sum of
    // the time the warp spent in __hbfsim_settle_cache (ns); 0 none.
    std::uint64_t claim_ns;
    std::uint64_t reserved[3];
};
static_assert(sizeof(LaunchSlot) == 128);

// Only a converged group containing the entire grid owns all the
// reductions. A partial return (even in a one-warp grid) must accumulate.
HBFSIM_SETTLE_HD inline bool store_warp_exit(
    LaunchSlot& slot, std::uint64_t threads, unsigned arrivals, unsigned pages,
    unsigned longest, unsigned busy, std::uint64_t latency)
{
    if (threads != arrivals || threads > 32 || !arrivals) return false;
    slot.packed = (static_cast<std::uint64_t>(pages) << 32) | arrivals;
    slot.chain = longest;
    slot.busy_threads = busy;
    slot.latency = latency;
    return true;
}

struct alignas(64) LaunchRecord {
    std::uint64_t grid;
    std::uint64_t pages;
    std::uint64_t chain;
    std::uint64_t delay_ns;
    std::uint64_t realized_ns;
    std::uint64_t settle_begin_ns;
    std::uint32_t applied;
    std::uint32_t waves;
    std::uint64_t sequence;  // 1 + index in totals.launches
};
static_assert(sizeof(LaunchRecord) == 64);

// Re-fetch option (HBFSIM_FAST_REFETCH=measure): DRAM read bytes of the
// native kernel per (entry, grid) signature, measured offline (ncu) and
// loaded by the host; signatures a multi-block launch did not find.
inline constexpr std::uint32_t kRefetchEntries = 256;
inline constexpr std::uint32_t kRefetchMissing = 64;
struct RefetchEntry {
    std::uint32_t hash;  // refetch_kernel_hash of the entry name
    std::uint32_t grid_x, grid_y, grid_z;
    std::uint64_t dram_read_bytes;   // native kernel, L2 flushed before the launch
    std::uint64_t non_weight_bytes;  // bytes of that read that are not HBF pages
    std::uint64_t used;
};
struct RefetchMissing {
    std::uint32_t hash, grid_x, grid_y, grid_z;
};
struct RefetchTable {
    std::uint64_t enabled;
    std::uint32_t missing_count;
    std::uint32_t reserved0;
    std::uint64_t scaled_launches;       // used a measured entry
    std::uint64_t prefiltered_launches;  // every page read by one block: r = 1
    RefetchEntry entries[kRefetchEntries];
    RefetchMissing missing[kRefetchMissing];
};

HBFSIM_SETTLE_HD constexpr std::uint32_t fnv1a32(const char* text) noexcept
{
    std::uint32_t h = 2166136261U;
    for (; text != nullptr && *text != 0; ++text) {
        h ^= static_cast<unsigned char>(*text);
        h *= 16777619U;
    }
    return h;
}
HBFSIM_SETTLE_HD constexpr std::uint32_t refetch_kernel_hash(const char* entry) noexcept
{
    return fnv1a32(entry) & 0x1fffffU;
}
// Pages the bandwidth term charges for a multi-block launch with a measured
// signature and a miss: max(P, ceil((DRAM read - non-weight bytes) / page bytes)).
// With no misses, a cold signature cannot generate a shared-link reservation.
HBFSIM_SETTLE_HD constexpr std::uint64_t refetch_pages(std::uint64_t pages, std::uint64_t page_bytes,
                                                       std::uint64_t dram_read_bytes,
                                                       std::uint64_t non_weight_bytes) noexcept
{
    if (pages == 0 || page_bytes == 0 || dram_read_bytes <= non_weight_bytes) return pages;
    const auto weight = dram_read_bytes - non_weight_bytes;
    const auto measured = weight / page_bytes + (weight % page_bytes != 0 ? 1 : 0);
    return measured > pages ? measured : pages;
}
HBFSIM_SETTLE_HD constexpr std::uint32_t refetch_slot(std::uint32_t hash, std::uint32_t x,
                                                      std::uint32_t y, std::uint32_t z) noexcept
{
    return (hash ^ (x * 2654435761U) ^ (y * 40503U) ^ (z * 9973U)) % kRefetchEntries;
}
HBFSIM_SETTLE_HD inline const RefetchEntry* refetch_find(const RefetchTable& t, std::uint32_t hash,
                                                         std::uint32_t x, std::uint32_t y,
                                                         std::uint32_t z) noexcept
{
    for (std::uint32_t i = 0, s = refetch_slot(hash, x, y, z); i < kRefetchEntries;
         ++i, s = (s + 1) % kRefetchEntries) {
        const auto& e = t.entries[s];
        if (e.used == 0) return nullptr;
        if (e.hash == hash && e.grid_x == x && e.grid_y == y && e.grid_z == z) return &e;
    }
    return nullptr;
}
inline bool refetch_insert(RefetchTable& t, std::uint32_t hash, std::uint32_t x, std::uint32_t y,
                           std::uint32_t z, std::uint64_t dram_read_bytes,
                           std::uint64_t non_weight_bytes) noexcept
{
    for (std::uint32_t i = 0, s = refetch_slot(hash, x, y, z); i < kRefetchEntries;
         ++i, s = (s + 1) % kRefetchEntries) {
        auto& e = t.entries[s];
        if (e.used == 0 || (e.hash == hash && e.grid_x == x && e.grid_y == y && e.grid_z == z)) {
            e = RefetchEntry{hash, x, y, z, dram_read_bytes, non_weight_bytes, 1};
            return true;
        }
    }
    return false;
}

// Pool bandwidth by request size (profile key bandwidth_by_request_bytes):
// per-page stack transfer (ps, scaled, as Descriptor::stack_transfer_ps) at
// each request size; count 0 = unset (the pool's bandwidth at every size).
inline constexpr std::uint32_t kRequestBandwidthPoints = 8;
struct RequestBandwidth {
    std::uint32_t count;
    std::uint32_t reserved;
    std::uint32_t bytes[kRequestBandwidthPoints];
    std::uint64_t stack_transfer_ps[kRequestBandwidthPoints];
};

// The per-page stack transfer at request size 'bytes': the largest point at
// or below it, the first point below the first; 'fallback' (the pool's)
// when the table is unset or the size unknown (0).
HBFSIM_SETTLE_HD constexpr std::uint64_t request_stack_ps(const RequestBandwidth& t, std::uint64_t bytes,
                                                         std::uint64_t fallback) noexcept
{
    if (t.count == 0 || bytes == 0) return fallback;
    std::uint64_t ps = t.stack_transfer_ps[0];
    for (std::uint32_t i = 0; i < t.count && i < kRequestBandwidthPoints; ++i) {
        if (t.bytes[i] <= bytes) ps = t.stack_transfer_ps[i];
    }
    return ps;
}

// LaunchSlot::request_bytes holds the launch's smallest request size as a
// maximum (claims raise it with red.max): word = 2^32 - bytes; 0 = none.
HBFSIM_SETTLE_HD constexpr std::uint64_t request_bytes_word(std::uint64_t bytes) noexcept
{
    return bytes == 0 || bytes >= (1ULL << 32) ? 0 : (1ULL << 32) - bytes;
}
HBFSIM_SETTLE_HD constexpr std::uint64_t request_bytes_of_word(std::uint64_t word) noexcept
{
    return word == 0 || word > (1ULL << 32) ? 0 : (1ULL << 32) - word;
}

struct alignas(64) Area {
    Descriptor descriptor;
    Totals totals;
    LaunchSlot slots[kLaunchSlots];
    LaunchRecord records[kRecordSlots];
    // Read-latency tables of the first-touch provider (fast_latency.hpp).
    fast_latency::Tables latency;
    // Per launch slot: the largest latency (ns) of the warps that claimed a
    // page in each of the first kWaveBuckets waves of blocks (block_wave).
    // wave_latency_sum_by.
    std::uint64_t wave_latency[kLaunchSlots][kWaveBuckets];
    // Later waves: a ring of entries; a launch's late waves take a run of
    // wave_arena_entries(waves) from wave_arena_cursor (the first late
    // writer reserves it); the settling thread reads and clears the run.
    std::uint64_t wave_arena_cursor;
    std::uint64_t wave_arena_shared;  // launches of more than kWaveArena late waves
    std::uint64_t wave_arena_pad[6];
    std::uint64_t wave_arena[kWaveArena];
    RequestBandwidth request_bandwidth;
    RefetchTable refetch;
    // HBM cache claims: per launch slot, the longest warp claim time (ns) of
    // each wave of a multi-wave grid (claim_bucket); the settling thread
    // reads and clears them.
    std::uint64_t wave_claim[kLaunchSlots][kWaveBuckets];
    // Interleaved claims use the file-relative logical page, not the VA
    // or a counter restarted at each CUDA registration.
    std::uint64_t stack_pages[kLaunchSlots][arch::kMaxStacks];
    std::uint64_t stack_tail_ps[arch::kMaxStacks];
};

// Words the consume variants use in the settle area: the pool queue end
// (ps after the queue base, device-written), the queue base (%globaltimer
// ns) and the view (page service in
// the low half, per-page pool transfer in the high half; host-written by
// describe(), Descriptor::reserved[0]).
inline constexpr std::uint64_t kConsumeTailOffset = sizeof(Descriptor) + 56;
inline constexpr std::uint64_t kConsumeBaseOffset = sizeof(Descriptor) + 64;
inline constexpr std::uint64_t kConsumeViewOffset = 136;
static_assert(offsetof(Totals, consume_tail_ps) == 56);
static_assert(offsetof(Totals, consume_base_ns) == 64);
static_assert(offsetof(Descriptor, consume_view) == kConsumeViewOffset);
static_assert(offsetof(Area, totals) == sizeof(Descriptor));

// Device limits that bound how many blocks of a launch run at once.
struct DeviceLimits {
    std::uint32_t sm_count{0};
    std::uint32_t max_threads_per_sm{0};
    std::uint32_t max_blocks_per_sm{0};
    std::uint32_t max_smem_per_sm{0};         // 0 = unknown: no shared-memory limit
    std::uint32_t reserved_smem_per_block{0};
    std::uint32_t max_regs_per_sm{0};         // 0 = unknown: no register limit
};

// block_smem: shared memory of one block in bytes (static + dynamic);
// regs_per_thread: registers of one thread of the native kernel (0 = unknown).
// Blocks of one launch resident at once on the whole GPU (0 = unknown).
HBFSIM_SETTLE_HD constexpr std::uint64_t resident_blocks(
    std::uint64_t block_threads, std::uint64_t block_smem, std::uint64_t regs_per_thread,
    const DeviceLimits& limits) noexcept
{
    if (block_threads == 0 || limits.sm_count == 0 || limits.max_threads_per_sm == 0 ||
        limits.max_blocks_per_sm == 0) {
        return 0;
    }
    auto per_sm = limits.max_threads_per_sm / block_threads;
    per_sm = per_sm > limits.max_blocks_per_sm ? limits.max_blocks_per_sm : per_sm;
    if (limits.max_smem_per_sm != 0) {
        const auto smem = block_smem + limits.reserved_smem_per_block;
        if (smem != 0) {
            const auto by_smem = limits.max_smem_per_sm / smem;
            per_sm = per_sm > by_smem ? by_smem : per_sm;
        }
    }
    if (limits.max_regs_per_sm != 0 && regs_per_thread != 0) {
        const auto warp_regs = (regs_per_thread * 32 + kRegisterAllocationUnit - 1) /
                               kRegisterAllocationUnit * kRegisterAllocationUnit;
        const auto warps = limits.max_regs_per_sm / warp_regs;
        const auto block_warps = (block_threads + 31) / 32;
        const auto by_regs = warps / block_warps;
        per_sm = per_sm > by_regs ? by_regs : per_sm;
    }
    per_sm = per_sm == 0 ? 1 : per_sm;
    return per_sm * limits.sm_count;
}

// resident_blocks in 32-bit arithmetic (the device computes it once per
// warp at kernel entry; 64-bit divisions are long instruction sequences
// there). Every input fits 32 bits; the result is the same.
HBFSIM_SETTLE_HD constexpr std::uint32_t resident_blocks32(
    std::uint32_t block_threads, std::uint32_t block_smem, std::uint32_t regs_per_thread,
    const DeviceLimits& limits) noexcept
{
    if (block_threads == 0 || limits.sm_count == 0 || limits.max_threads_per_sm == 0 ||
        limits.max_blocks_per_sm == 0) {
        return 0;
    }
    auto per_sm = limits.max_threads_per_sm / block_threads;
    per_sm = per_sm > limits.max_blocks_per_sm ? limits.max_blocks_per_sm : per_sm;
    if (limits.max_smem_per_sm != 0) {
        const auto smem = block_smem + limits.reserved_smem_per_block;
        if (smem != 0) {
            const auto by_smem = limits.max_smem_per_sm / smem;
            per_sm = per_sm > by_smem ? by_smem : per_sm;
        }
    }
    if (limits.max_regs_per_sm != 0 && regs_per_thread != 0) {
        const auto unit = static_cast<std::uint32_t>(kRegisterAllocationUnit);
        const auto warp_regs = (regs_per_thread * 32 + unit - 1) / unit * unit;
        const auto warps = limits.max_regs_per_sm / warp_regs;
        const auto block_warps = (block_threads + 31) / 32;
        const auto by_regs = warps / block_warps;
        per_sm = per_sm > by_regs ? by_regs : per_sm;
    }
    per_sm = per_sm == 0 ? 1 : per_sm;
    return per_sm * limits.sm_count;
}

HBFSIM_SETTLE_HD constexpr std::uint64_t launch_waves(
    std::uint64_t blocks, std::uint64_t block_threads, std::uint64_t block_smem,
    std::uint64_t regs_per_thread, const DeviceLimits& limits) noexcept
{
    const auto resident = resident_blocks(block_threads, block_smem, regs_per_thread, limits);
    if (blocks == 0 || resident == 0) {
        return 1;
    }
    return (blocks + resident - 1) / resident;
}

// Latency term of a launch from its per-wave values: the sum of the
// largest claiming-warp latency of each wave. A wave whose warps claimed
// nothing adds nothing. get(i): the value of wave i (the slot's bucket for
// i < kWaveBuckets, the wave arena from there on); only the first 'waves'
// are read (a grid of n waves writes only waves 0 .. n - 1).
template <class Get>
HBFSIM_SETTLE_HD constexpr std::uint64_t wave_latency_sum_by(Get&& get, std::uint64_t waves) noexcept
{
    std::uint64_t sum = 0;
    for (std::uint64_t i = 0; i < waves; ++i) {
        sum = arch::sat_add(sum, get(static_cast<std::uint32_t>(i)));
    }
    return sum;
}

HBFSIM_SETTLE_HD constexpr std::uint64_t wave_latency_sum(
    const std::uint64_t (&buckets)[kWaveBuckets], std::uint64_t waves) noexcept
{
    return wave_latency_sum_by([&](std::uint32_t i) { return buckets[i]; },
                               waves < kWaveBuckets ? waves : kWaveBuckets);
}

// HBM cache claims (fast_settle_cache.hpp): the bucket of a block's wave for
// its warps' claim time (waves from kWaveBuckets on share the last one), and
// a launch's claim time: a grid of one wave keeps the slot's value (its
// longest warp, LaunchSlot::claim_ns); a grid of several waves sums each
// wave's longest warp (Area::wave_claim). elapsed_without_claims takes it
// out of the kernel's elapsed run.
HBFSIM_SETTLE_HD constexpr std::uint32_t claim_bucket(std::uint64_t wave) noexcept
{
    return wave < kWaveBuckets ? static_cast<std::uint32_t>(wave) : kWaveBuckets - 1;
}
template <class Get>
HBFSIM_SETTLE_HD constexpr std::uint64_t launch_claim_ns(std::uint64_t slot_claim, Get&& get,
                                                        std::uint64_t grid_waves, bool single_wave) noexcept
{
    if (single_wave) return slot_claim;
    return arch::sat_add(slot_claim, wave_latency_sum_by(get, grid_waves < kWaveBuckets ? grid_waves
                                                                                       : kWaveBuckets));
}

// Entries of the wave arena a grid of grid_waves waves uses (its waves from
// kWaveBuckets on, at most kWaveArena).
HBFSIM_SETTLE_HD constexpr std::uint64_t wave_arena_entries(std::uint64_t grid_waves) noexcept
{
    if (grid_waves <= kWaveBuckets) return 0;
    const auto late = grid_waves - kWaveBuckets;
    return late < kWaveArena ? late : kWaveArena;
}

// Arena entry of a wave >= kWaveBuckets. base: the slot's
// LaunchSlot::wave_arena_base (1 + the launch's first entry). A launch of
// more than kWaveArena late waves shares the last entry of its run among
// the waves beyond it (counted in Area::wave_arena_shared).
HBFSIM_SETTLE_HD constexpr std::uint32_t wave_arena_index(std::uint64_t base, std::uint64_t wave) noexcept
{
    const auto late = wave - kWaveBuckets;
    const auto offset = late < kWaveArena - 1 ? late : kWaveArena - 1;
    return static_cast<std::uint32_t>(((base - 1) + offset) % kWaveArena);
}

// The wave of a block: linear block index / resident blocks; kSingleWave
// when the whole grid is resident at once (or the occupancy is unknown):
// the settle step then takes the launch's largest warp latency directly and
// the exits write no bucket.
inline constexpr std::uint32_t kSingleWave = 0xffffffffU;
HBFSIM_SETTLE_HD constexpr std::uint32_t block_wave(std::uint64_t block, std::uint64_t grid_blocks,
                                                    std::uint64_t resident) noexcept
{
    if (resident == 0 || grid_blocks <= resident) return kSingleWave;
    // 32-bit division when the block index fits (every real grid).
    const auto w = block <= 0xffffffffULL && resident <= 0xffffffffULL
                       ? static_cast<std::uint64_t>(static_cast<std::uint32_t>(block) /
                                                    static_cast<std::uint32_t>(resident))
                       : block / resident;
    return w < kSingleWave ? static_cast<std::uint32_t>(w) : kSingleWave - 1;
}

HBFSIM_SETTLE_HD constexpr std::uint64_t launch_waves(
    std::uint64_t blocks, std::uint64_t block_threads, std::uint64_t block_smem,
    const DeviceLimits& limits) noexcept
{
    return launch_waves(blocks, block_threads, block_smem, 0, limits);
}

HBFSIM_SETTLE_HD constexpr std::uint64_t launch_waves(
    std::uint64_t blocks, std::uint64_t block_threads, const DeviceLimits& limits) noexcept
{
    return launch_waves(blocks, block_threads, 0, 0, limits);
}

// Launch epoch stored in a page state: never 0 (registered, untouched since
// the array was built) and never kNever.
HBFSIM_SETTLE_HD constexpr std::uint32_t epoch_of(std::uint64_t grid) noexcept
{
    return static_cast<std::uint32_t>(grid % 0xfffffffeULL) + 1U;
}

HBFSIM_SETTLE_HD constexpr std::uint64_t sat_mul64(std::uint64_t a,
                                                   std::uint64_t b) noexcept
{
    return b != 0 && a > UINT64_MAX / b ? UINT64_MAX : a * b;
}

// ceil(ps / 1000) without overflow.
HBFSIM_SETTLE_HD constexpr std::uint64_t ps_to_ns(std::uint64_t ps) noexcept
{
    return ps / 1000 + (ps % 1000 != 0 ? 1 : 0);
}

// Transfer time of a launch's pages: the fullest stack's pages times the
// per-page stack transfer, or the link transfer of all pages plus one round
// trip, whichever is longer. Per-page times are kept in picoseconds
// (stack_transfer_ps, link_transfer_ps) and rounded up once per launch.
HBFSIM_SETTLE_HD constexpr std::uint64_t transfer_ns(const Descriptor& d,
                                                     std::uint64_t pages,
                                                     std::uint64_t busiest = 0) noexcept
{
    if (pages == 0) {
        return 0;
    }
    const auto stacks = d.stacks == 0 ? 1U : d.stacks;
    const auto per_stack = busiest ? busiest : pages / stacks + (pages % stacks != 0 ? 1 : 0);
    const auto media = d.stack_transfer_ps != 0
                           ? ps_to_ns(sat_mul64(per_stack, d.stack_transfer_ps))
                           : sat_mul64(per_stack, d.stack_transfer_ns);
    const auto link_pages = d.link_transfer_ps != 0
                                ? ps_to_ns(sat_mul64(pages, d.link_transfer_ps))
                                : sat_mul64(pages, d.link_transfer_ns);
    const auto link = d.has_link != 0 ? arch::sat_add(link_pages, d.link_rtt_ns) : 0;
    return arch::max_u64(media, link);
}

// latency_ns: the launch's latency term, the largest warp accumulation of
// first-touch latencies times the waves (include/hbfsim/fast_latency.hpp).
// Additive form: max(latency, transfer) after the kernel.
HBFSIM_SETTLE_HD constexpr std::uint64_t settle_delay_latency_ns(
    const Descriptor& d, std::uint64_t pages, std::uint64_t latency) noexcept
{
    if (pages == 0) {
        return 0;
    }
    return arch::max_u64(latency, transfer_ns(d, pages));
}

// The settle step's rule: the latency term is added to the kernel, the
// transfer replaces the part of the kernel's own run (elapsed_ns) that
// already moved the bytes. Modeled kernel = max(kernel + latency, transfer);
// delay = max(latency, transfer - elapsed).
HBFSIM_SETTLE_HD constexpr std::uint64_t settle_delay_overlap_ns(
    const Descriptor& d, std::uint64_t pages, std::uint64_t latency,
    std::uint64_t elapsed_ns, std::uint64_t busiest = 0) noexcept
{
    if (pages == 0) {
        return 0;
    }
    const auto transfer = transfer_ns(d, pages, busiest);
    return arch::max_u64(latency, transfer > elapsed_ns ? transfer - elapsed_ns : 0);
}

// A serial exit can only consume a marker immediately preceding its grid.
HBFSIM_SETTLE_HD constexpr bool serial_match(std::uint64_t preceding,
    std::uint64_t grid, std::uint64_t threads, std::uint64_t pages,
    std::uint64_t chain) noexcept
{
    return preceding && grid > preceding && grid - preceding == 1 &&
           threads <= 32 && pages && pages == chain;
}

// Automatic recognition additionally requires one converged warp, a fresh
// page on every step, and one read per participating lane and step.
HBFSIM_SETTLE_HD constexpr bool auto_serial_match(std::uint64_t preceding,
    std::uint64_t grid, std::uint64_t threads, std::uint64_t arrivals,
    std::uint64_t pages, std::uint64_t chain, std::uint64_t accesses) noexcept
{
    return threads && arrivals == threads &&
           serial_match(preceding, grid, threads, pages, chain) &&
           accesses == pages * threads;
}

// A serial memory stream has one service interval. Dispatch, page tracking
// and data movement run inside the interval. Only the remainder is injected.
HBFSIM_SETTLE_HD constexpr std::uint64_t serial_remaining_ns(
    std::uint64_t service, std::uint64_t transfer, std::uint64_t start,
    std::uint64_t now) noexcept
{
    const auto elapsed = start && now > start ? now - start : 0;
    const auto target = arch::max_u64(service, transfer);
    return target > elapsed ? target - elapsed : 0;
}

// The fixed-latency form: chain first touches of one page service each.
HBFSIM_SETTLE_HD constexpr std::uint64_t settle_delay_ns(
    const Descriptor& d, std::uint64_t pages, std::uint64_t chain) noexcept
{
    return settle_delay_latency_ns(d, pages, sat_mul64(chain, d.page_service_ns));
}


// The consume view word: scaled page service (low half, saturated to 32
// bits) and the per-page pool transfer, one stack's transfer over the
// stacks rounded up (high half).
HBFSIM_SETTLE_HD constexpr std::uint64_t consume_view(const Descriptor& d) noexcept
{
    const std::uint64_t stacks = d.stacks == 0 ? 1 : d.stacks;
    const auto clamp = [](std::uint64_t v) { return v > 0xffffffffULL ? 0xffffffffULL : v; };
    const auto per_page_ps = d.stack_transfer_ps != 0 ? d.stack_transfer_ps : d.stack_transfer_ns * 1000;
    return clamp(d.page_service_ns) | (clamp((per_page_ps + stacks - 1) / stacks) << 32);
}

// Register cap (.maxnreg) for a consume variant of an entry whose native
// kernel is register-limited: the largest count, a multiple of 8 and at most
// 255, that keeps as many blocks per SM by registers as native_regs; 0 (no
// cap) when the native count or the block size is unknown, or when the
// threads per SM limit the native kernel at least as much as its registers.
HBFSIM_SETTLE_HD constexpr std::uint32_t consume_register_cap(
    std::uint32_t native_regs, std::uint32_t block_threads,
    std::uint32_t max_threads_per_sm, std::uint32_t regs_per_sm = 65536) noexcept
{
    if (native_regs == 0 || block_threads == 0 || max_threads_per_sm == 0) {
        return 0;
    }
    const std::uint64_t warps = (block_threads + 31) / 32;
    const auto blocks_by_regs = [&](std::uint64_t regs) {
        const auto per_warp = (regs * 32 + kRegisterAllocationUnit - 1) /
                              kRegisterAllocationUnit * kRegisterAllocationUnit;
        return regs_per_sm / (warps * per_warp);
    };
    const auto native = blocks_by_regs(native_regs);
    if (native == 0 || native >= max_threads_per_sm / block_threads) {
        return 0;
    }
    std::uint32_t cap = native_regs;
    for (std::uint32_t r = (native_regs + 7) / 8 * 8; r <= 255; r += 8) {
        if (blocks_by_regs(r) >= native) cap = r;
    }
    return cap;
}

// A wait instruction pins its block until the data arrives. A native kernel
// limited by shared memory can become register limited after instrumentation,
// adding a whole wave of waits. Preserve its resident block count on SM 120.
inline constexpr std::uint32_t wait_register_cap_sm120(
    std::uint32_t native_regs, std::uint32_t threads, std::uint32_t shared) noexcept
{
    constexpr DeviceLimits sm{1, 1536, 24, 102400, 1024, 65536};
    if (!native_regs || !threads || threads > 1024 || !shared ||
        shared > sm.max_smem_per_sm - sm.reserved_smem_per_block) return 0;
    const auto blocks = resident_blocks(threads, shared, native_regs, sm);
    const auto warps = (threads + 31) / 32;
    const auto cap = sm.max_regs_per_sm / (blocks * warps * 32) / 8 * 8;
    return cap >= native_regs && cap <= 255 ? static_cast<std::uint32_t>(cap) : 0;
}

// Computed-stall (slack) delay of one launch: the longest per-thread stall
// times the waves (stall_chain_ns, already scaled), or the pool transfer of
// the launch's pages that the kernel's own run time (elapsed_ns) did not
// already cover, whichever is larger.
HBFSIM_SETTLE_HD constexpr std::uint64_t slack_delay_ns(
    const Descriptor& d, std::uint64_t pages, std::uint64_t stall_chain_ns,
    std::uint64_t elapsed_ns) noexcept
{
    return settle_delay_overlap_ns(d, pages, stall_chain_ns, elapsed_ns);
}

#if !defined(__CUDACC_RTC__) && !defined(__CUDA_ARCH__)

// One range of the range table, as the planner needs it.
struct RangeSpan {
    std::uint64_t base;
    std::uint64_t length;
    std::uint32_t mode;           // 1 = FAST timing range, 2 = capacity range
    std::uint64_t page_bytes;
    std::uint64_t pool_selector;  // SharedRangeRecord::reserved1
};

struct Plan {
    bool ok{false};
    const char* reason{""};
    std::uint64_t begin{0};
    std::uint64_t pages{0};
    std::uint32_t shift{0};
    std::uint32_t pool{0};
    std::uint32_t misaligned{0};
    // The pool is behind the HBM cache: claims look the page up in the
    // cache tag array (fast_settle_cache.hpp).
    bool cache{false};
    // (first page, page count) of every registered range, by first page.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> registered;
};

// accept_capacity: the context serves capacity ranges on the FAST path
// (include/hbfsim/fast_capacity.hpp); their pages are planned like timing
// pages (claims use the logical address). Without it a capacity range is
// refused, as is a capacity range on a pool behind the HBM cache or an
// interleaved pool (their claims key on the timing range's logical page).
inline Plan plan_page_states(const RangeSpan* ranges, std::size_t count,
                             const arch::ArchPoolTable& table,
                             std::uint64_t max_pages, bool accept_capacity = false)
{
    Plan plan{};
    const auto refuse = [&](const char* reason) {
        plan = Plan{};
        plan.reason = reason;
        return plan;
    };
    if ((table.flags & arch::kTableFilterEnabled) == 0) {
        return refuse("no_per_launch_page_filter");
    }
    if (count == 0) {
        return refuse("no_ranges");
    }
    bool have_pool = false;
    std::uint64_t low = UINT64_MAX;
    std::uint64_t high = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = ranges[i];
        if (r.mode != 1 && !(r.mode == 2 && accept_capacity)) {
            return refuse("range_mode_not_fast");
        }
        const auto pool = arch::select_pool(table, r.pool_selector);
        if (!pool.valid) {
            return refuse("range_pool_invalid");
        }
        if (r.mode == 2) {
            const auto flags = table.pools[pool.index].flags;
            if ((table.flags & arch::kTableCacheEnabled) != 0 &&
                (flags & arch::kPoolHbmCached) != 0) {
                return refuse("capacity_on_cached_pool");
            }
            if ((flags & arch::kPoolInterleaved) != 0) {
                return refuse("capacity_on_interleaved_pool");
            }
        }
        if (have_pool && pool.index != plan.pool) {
            return refuse("ranges_on_several_pools");
        }
        have_pool = true;
        plan.pool = pool.index;
        if (r.length == 0 || r.base > UINT64_MAX - r.length) {
            return refuse("range_bounds");
        }
        low = r.base < low ? r.base : low;
        high = r.base + r.length > high ? r.base + r.length : high;
    }
    const std::uint64_t page = table.pools[plan.pool].page_bytes;
    if (page == 0 || (page & (page - 1)) != 0) {
        return refuse("pool_page_bytes");
    }
    std::uint32_t shift = 0;
    while ((1ULL << shift) != page) {
        ++shift;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (ranges[i].page_bytes != page) {
            return refuse("range_page_bytes_differ_from_pool");
        }
    }
    const auto begin = low & ~(page - 1);
    const auto pages = (high - begin + page - 1) >> shift;
    if (pages > max_pages) {
        return refuse("hull_too_large");
    }
    plan.ok = true;
    plan.cache = (table.flags & arch::kTableCacheEnabled) != 0 &&
                 (table.pools[plan.pool].flags & arch::kPoolHbmCached) != 0;
    plan.begin = begin;
    plan.pages = pages;
    plan.shift = shift;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = ranges[i];
        // Striped first touches must map a complete VA page to exactly
        // one logical page. Partial registrations use the per-access helper.
        if ((table.pools[plan.pool].flags & arch::kPoolInterleaved) != 0 &&
            (r.base % page != 0 || r.length % page != 0)) {
            return refuse("interleaved_requires_whole_pages");
        }
        if ((r.base - begin) % page != 0) {
            ++plan.misaligned;
        }
        const auto first = (r.base - begin) >> shift;
        const auto last = (r.base + r.length - 1 - begin) >> shift;
        plan.registered.emplace_back(first, last - first + 1);
    }
    std::sort(plan.registered.begin(), plan.registered.end());
    return plan;
}

// HBFSIM_FAST_WAIT_CAP_NS: the settle wait's safety cap in ns (decimal);
// unset, empty, 0 or not a plain decimal number = no cap.
inline std::uint64_t wait_cap_from(const char* value) noexcept
{
    if (value == nullptr || *value == 0) {
        return 0;
    }
    std::uint64_t v = 0;
    for (const char* p = value; *p != 0; ++p) {
        if (*p < '0' || *p > '9' || v > (UINT64_MAX - 9) / 10) {
            return 0;
        }
        v = v * 10 + static_cast<std::uint64_t>(*p - '0');
    }
    return v;
}

// The settle area's request-size table from a pool's points (objects with
// bytes and bandwidth_bytes_per_s, hbfsim::RequestBandwidthPoint): per-page
// stack transfer ceil(page_bytes x stacks x 1e12 / bandwidth) ps times the
// time scale, as describe() computes the pool's. Empty points: count 0.
template <class Points>
inline bool request_bandwidth_table(RequestBandwidth& out, const Points& points,
                                    std::uint32_t page_bytes, std::uint32_t stacks,
                                    std::uint32_t time_scale)
{
    RequestBandwidth t{};
    if (points.size() > kRequestBandwidthPoints || page_bytes == 0 || time_scale == 0) return false;
    const unsigned __int128 tera = 1'000'000'000'000ULL;
    for (const auto& p : points) {
        if (p.bytes == 0 || p.bandwidth_bytes_per_s == 0) return false;
        const unsigned __int128 n = static_cast<unsigned __int128>(page_bytes) * (stacks == 0 ? 1 : stacks) * tera;
        const unsigned __int128 v = (n + p.bandwidth_bytes_per_s - 1) / p.bandwidth_bytes_per_s;
        t.bytes[t.count] = p.bytes;
        t.stack_transfer_ps[t.count] =
            sat_mul64(v > UINT64_MAX ? UINT64_MAX : static_cast<std::uint64_t>(v), time_scale);
        ++t.count;
    }
    out = t;
    return true;
}

inline bool describe(Descriptor& out, const Plan& plan,
                     const arch::ArchPoolTable& table, std::uint32_t time_scale,
                     std::uint64_t request_timeout_ns, Mode mode,
                     std::uint64_t generation, std::uint64_t states_address,
                     const DeviceLimits& limits = {})
{
    if (!plan.ok || time_scale == 0) {
        return false;
    }
    const auto& pool = table.pools[plan.pool];
    const auto service = arch::pool_service(pool, pool.page_bytes, 0);
    if (!service.valid) {
        return false;
    }
    Descriptor d{};
    d.magic = kDescriptorMagic;
    d.generation = generation;
    d.hull_begin = plan.begin;
    d.hull_pages = plan.pages;
    d.page_states = states_address;
    d.page_shift = plan.shift;
    d.mode = static_cast<std::uint32_t>(mode);
    d.stacks = pool.stacks;
    d.has_link = (pool.flags & arch::kPoolHasLink) != 0 ? 1U : 0U;
    d.page_service_ns = sat_mul64(service.service_ns, time_scale);
    d.stack_transfer_ns = sat_mul64(service.media_transfer_ns, time_scale);
    d.link_transfer_ns = sat_mul64(service.link_transfer_ns, time_scale);
    d.link_rtt_ns = sat_mul64(service.link_rtt_ns, time_scale);
    d.unscaled_page_service_ns = service.service_ns;
    d.request_timeout_ns = request_timeout_ns;
    d.misaligned_ranges = plan.misaligned;
    d.sm_count = limits.sm_count;
    d.max_threads_per_sm = limits.max_threads_per_sm;
    d.max_blocks_per_sm = limits.max_blocks_per_sm;
    d.max_smem_per_sm = limits.max_smem_per_sm;
    d.reserved_smem_per_block = limits.reserved_smem_per_block;
    d.max_regs_per_sm = limits.max_regs_per_sm;
    // Per-page transfers in picoseconds: ceil(bytes * stacks * 1e12 / pool
    // bandwidth) and ceil(bytes * 1e12 / link bandwidth), times the scale.
    const auto ps = [](unsigned __int128 numerator, std::uint64_t bandwidth) -> std::uint64_t {
        if (bandwidth == 0) return 0;
        const unsigned __int128 v = (numerator + bandwidth - 1) / bandwidth;
        return v > UINT64_MAX ? UINT64_MAX : static_cast<std::uint64_t>(v);
    };
    const unsigned __int128 tera = 1'000'000'000'000ULL;
    d.stack_transfer_ps = sat_mul64(
        ps(static_cast<unsigned __int128>(pool.page_bytes) * pool.stacks * tera,
           pool.bandwidth_bytes_per_s),
        time_scale);
    d.link_transfer_ps =
        d.has_link != 0
            ? sat_mul64(ps(static_cast<unsigned __int128>(pool.page_bytes) * tera,
                           pool.link_bandwidth_bytes_per_s),
                        time_scale)
            : 0;
    d.interleaved = (pool.flags & arch::kPoolInterleaved) != 0;
    // Interleaved wait claims already reserve the selected stack's queue.
    d.consume_view = d.interleaved ? consume_view(d) & 0xffffffffULL : consume_view(d);
    d.cache = descriptor_cache_word(plan.cache, plan.pool);
    out = d;
    return true;
}

#endif

}  // namespace hbfsim::fast_settle