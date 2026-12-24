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
//   delay = max(K x page service, batch of the P pages)
//   batch = tR + max(fullest stack's pages x per-stack transfer,
//                    linked pool: P x link transfer) + link round trip
// with every time multiplied by time_scale. Both terms are the pipelining
// rule of every pool (arch_pool.hpp): page service is arch::pool_service, a
// batch of one page, and the batch is arch::batch_ns from the launch start. This is the analytic
// value of the per-launch page filter with every request arriving at the
// launch start; the GPU's own overlap of the wait with the kernel's work is
// not modeled (the delay is added after the work), so a launch's modeled time
// can exceed the in-kernel-wait model by at most that launch's native time.

#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_flash.hpp>
#include <hbfsim/fast_latency.hpp>
#include <hbfsim/fast_settle_cache.hpp>

#include <cstddef>
#include <cstdint>

#if !defined(__CUDACC_RTC__) && !defined(__CUDA_ARCH__)
#include <algorithm>
#include <bit>
#include <utility>
#include <map>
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

inline constexpr std::uint32_t kWaitChannels = 32;
inline constexpr std::uint32_t kWaitSms = 256;
inline constexpr std::uint32_t kWaitLaunches = 32;  // see wait_slot()
inline constexpr std::uint32_t kWaitWarps = 1U << 14;  // %smid << 6 | %warpid
// Area::wait_pages: pages read from the pool, and pages that the HBM cache
// held, had in flight, and evicted.
inline constexpr std::uint32_t kWaitCounts = 4;
inline constexpr std::uint32_t kWaitCountPages = 0;
inline constexpr std::uint32_t kWaitCountHits = 1;
inline constexpr std::uint32_t kWaitCountInflight = 2;
inline constexpr std::uint32_t kWaitCountEvictions = 3;
// The longest turn of a queue word, picoseconds.
inline constexpr std::uint64_t kWaitLongestTurnPs = 128'000;

enum class Mode : std::uint32_t { Apply = 0, Accumulate = 1 };

struct alignas(64) Descriptor {
    std::uint64_t magic;
    std::uint64_t generation;        // control generation it was built for
    std::uint64_t hull_begin;        // address of page 0
    std::uint64_t hull_pages;        // entries in page_states
    std::uint64_t page_states;       // device address of PageState[hull_pages]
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
    std::uint32_t interleaved;  // claims count pages per stack (Plan::striped)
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
    std::uint64_t sense_ns;   // scaled read latency tR of the pool
    // Page directory (arch_pool.hpp): device address of uint64[hull_pages],
    // for a pool behind the HBM cache or with several stacks; 0 = none.
    std::uint64_t directory;
    std::uint64_t time_scale;
    std::uint64_t reserved[5];
};
static_assert(sizeof(Descriptor) == 256);

// What a kernel with the in-kernel wait (src/ptxpass_hbf/wait_emit.hpp) knows
// about the run. It lies in the module's constant memory, __hbfsim_wait_view:
// a kernel reads it without a memory round trip and without keeping it in
// registers. The host writes it into every bound module whenever the range
// table changes (hbfsim_launch_gate_publish_wait_view).
struct alignas(64) WaitView {
    std::uint64_t states;         // Descriptor::page_states
    std::uint32_t first_page;     // hull_begin >> page_shift, low 32 bits
    std::uint32_t pages;          // hull_pages
    // Pipelining rule (arch_pool.hpp): a page is ready 'service' after the end
    // of its transfer slot. Scaled sense latency plus round trip, units of 8 ns.
    std::uint32_t service;
    // The pool's queue (Area::wait_queue) serves the slower of the stacks
    // together and the link. turn: one page on one word, 2^-3 ns; 0 = no queue.
    std::uint32_t turn;
    std::uint32_t table;          // not 0: look every page up in Area::latency
    std::uint32_t zero_injected;  // not 0: do everything but wait
    std::uint64_t area;           // device address of the settle area
    std::uint64_t timing;         // device address of the DeviceTimingState
    std::uint64_t generation;     // 0: not bound, or no settle area for this run
    std::uint32_t page_shift;
    std::uint32_t needs;          // kWaitNeeds*: what the kernel must be built for
    std::uint32_t word_mask;      // words of the queue in use, less one
    std::uint32_t word_shift;     // their log2
    std::uint32_t transfer;       // a page's own transfer in a latency-table entry, ns
    // All ones, or 0 in a run that does not wait: its kernels run ahead of the
    // modeled pool, and a queue that kept their turns would delay later runs.
    std::uint32_t take;
    std::uint32_t stack_turn;     // one page on one word of its stack's queue, 2^-3 ns; 0 = none
    std::uint32_t stack_mask;     // words of one stack, less one
    std::uint32_t stack_shift;
    std::uint32_t cache_ways;
    std::uint64_t directory;      // page directory (arch_pool.hpp); 0 = none
    std::uint64_t cache_sets;     // TagSet[cache_set_count]
    std::uint64_t cache_entries;  // TagEntry[cache_set_count * cache_ways]
    std::uint32_t cache_set_count;
    std::uint32_t reserved0;
    // kWaitNeedsReads: the pool's time for a request of 4 * i bytes from one
    // 128-byte line, 2^-8 ns, and the factor (2^-8) when a launch reads a
    // page's worth of bytes from the same page for the i-th time.
    std::uint32_t read_cost[33];
    std::uint32_t read_repeat[17];
    // Banks (kWaitNeedsBanks, page_ready()), times in 2^-3 ns. A bank reads one
    // page after another: the page's service time + bank_hold keeps the bank
    // busy, and a page that waited for its bank is ready bank_leave + its service
    // time after its read began.
    std::uint32_t bank_mask;      // banks, less one; 0 = no bank queues
    std::int32_t bank_hold;       // the page's transfer from its stack less the round trip
    std::uint32_t bank_leave;     // the page's own transfer
    std::uint32_t shared;         // not 0: other clients may use the pool's link (LinkMailbox)
    // 1: a block takes its turn in the queue with its first copy. 0: with the
    // commit, when it knows which of its pages are in HBM and take none.
    std::uint32_t early_turn;
    std::uint32_t reserved1;      // 0 (Emitter::keep() reads it)
    // Pages in HBM on the stacks of an interleaved pool (kWaitNeedsNative): one
    // page's turn on one word of its stack, 2^-3 ns, 0 = counted only; and the
    // word's offset in its line of Area::stack_queue. 0: the queue of HBF.
    std::uint32_t native_turn;
    std::uint32_t native_word;
    // Behind the page directory, two arrays of a 64-bit word per page, for pages
    // in HBM: {lines read, epoch} and {ready time of the latest lines, epoch}.
    std::uint64_t native_lines;   // 0: none
    // log2 of the words that a stack has for them, and of the lines these lie in.
    std::uint32_t native_shift;
    std::uint32_t native_line_shift;
    std::uint32_t reserved2[2];
};
static_assert(sizeof(WaitView) == 384);
// HBM serves the lines that the kernel reads, when it reads them. A page in HBM
// therefore takes its turn in parts: blocks that read at the same time share the
// stack, and none has a whole page before the others have their first lines.
// Copies charge parts of this size once per launch; loads charge whole pages.
inline constexpr std::uint32_t kNativePartShift = 9;
inline constexpr std::uint32_t kNativeParts = 8;  // of a 4 KiB page
inline constexpr std::uint32_t kNativeSlotShift = 3;  // log2 of their words in a line of Area::stack_queue
inline constexpr const char* kWaitViewSymbol = "__hbfsim_wait_view";
inline constexpr std::uint32_t kWaitNeedsCache = 1U << 0;   // claims go through the HBM cache
inline constexpr std::uint32_t kWaitNeedsStacks = 1U << 1;  // each stack has a queue of its own
inline constexpr std::uint32_t kWaitNeedsReads = 1U << 2;   // every load is a request (l2_cached false)
inline constexpr std::uint32_t kWaitNeedsBanks = 1U << 3;   // each bank reads one page at a time
inline constexpr std::uint32_t kWaitNeedsLink = 1U << 4;    // the launch asks the host of a shared link
inline constexpr std::uint32_t kWaitNeedsNative = 1U << 5;  // pages in HBM count or queue on their stack

// Banks of a pool. The specification's cube has 16 channels of 16 dies, with 32
// banks per die assumed (docs/reference/flash-geometry.md): enough for 1.536
// TB/s at 20 us, where 7,500 pages are being read at any time. A faster or
// slower pool is given the banks that its bandwidth needs, at least these.
inline constexpr std::uint32_t kCubeBanks = 16 * 16 * 32;
inline constexpr std::uint32_t kBankTails = 1U << 18;

// Access accounting of kernels with the in-kernel wait, a module global with
// one entry per SM (kWaitSms). The launch gate adds the entries to the
// module's AccessAccountingCounters.
struct AccessBySm {
    std::uint64_t accesses;
    std::uint64_t bytes;
    std::uint64_t requests;  // pages claimed
    std::uint64_t reserved[13];
};
static_assert(sizeof(AccessBySm) == 128);
inline constexpr char kAccessBySmSymbol[] = "__hbfsim_access_accounting_by_sm";
// Adds an entry to a module's AccessAccountingCounters: these kernels serve
// every access that reads a registered page.
template <class Counters> void add_accesses(Counters& counters, const AccessBySm& sm)
{
    counters.in_range_accesses += sm.accesses;
    counters.modeled_admitted_accesses += sm.accesses;
    counters.service_completed_accesses += sm.accesses;
    counters.in_range_intersection_bytes += sm.bytes;
    counters.modeled_admitted_bytes += sm.bytes;
    counters.service_completed_bytes += sm.bytes;
    counters.service_requests += sm.requests;
}

// State of one page: 64 bits, updated as one word. The high half is the epoch
// of the last launch that touched the page (0 none, kNever outside every
// range). The low half belongs to the in-kernel wait: kReadyFlag | the page's
// ready time in units of 8 ns (31 bits of %globaltimer >> 3), or the number of
// the warp that is claiming the page. Settle and computed-stall modules use
// the epoch half only.
struct PageState {
    std::uint32_t ready;
    std::uint32_t epoch;
};
static_assert(sizeof(PageState) == 8);
inline constexpr std::uint32_t kPageStateShift = 3;
inline constexpr std::uint32_t kPageEpochOffset = 4;
inline constexpr std::uint32_t kReadyFlag = 0x80000000U;
inline constexpr std::uint32_t kReadyUnitShift = 3;  // 8 ns
// a - b of two ready times (kReadyFlag ignored), in units, within +-8.6 s.
HBFSIM_SETTLE_HD constexpr std::int32_t ready_after(std::uint32_t a, std::uint32_t b) noexcept
{
    return static_cast<std::int32_t>((a - b) << 1) >> 1;
}

// Registers are allocated to a warp in units of this many (sm_50 and later).
inline constexpr std::uint64_t kRegisterAllocationUnit = 256;

// One producer and consumer per launch slot. A nonzero page count
// publishes a request. Returning it to zero publishes the duration.
struct LinkMailbox {
    std::uint64_t pages, elapsed_ns, duration_ns;
};
// One more mailbox behind those of the launches: its 'pages' is not 0 while
// other clients may use the link. Without them the queue that the kernels of
// the in-kernel wait keep on the GPU is the link's, and they ask nobody.
inline constexpr std::uint32_t kLinkPeersSlot = kLaunchSlots;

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
// Fraction bits of Area::wait_queue and WaitView::turn.
inline constexpr std::uint32_t kWaitQueueShift = 3;

// Per-launch accumulation, indexed by the launch number (graph_launches.hpp)
// modulo kLaunchSlots; the settling warp clears it.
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
    // Pool key l2_cached: false. The GPU keeps no copy of what it read, as
    // for host memory over PCIe: the transfer covers every byte loaded.
    std::uint32_t every_read;
    std::uint32_t bytes[kRequestBandwidthPoints];
    std::uint64_t stack_transfer_ps[kRequestBandwidthPoints];
    // With every_read: how much longer the transfer of a byte takes when a
    // launch loads its pages 1, 2, 4, 8 and 16 times (thousandths; 0 = 1000).
    // Blocks that read the same rows at the same time do not share a request.
    std::uint32_t repeat_milli[5];
    std::uint32_t reserved;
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

// Pages' worth of transfer when every byte loaded crosses the link again,
// also bytes another block or an earlier load of this launch has read.
HBFSIM_SETTLE_HD constexpr std::uint64_t pages_of_reads(std::uint64_t pages, std::uint64_t bytes,
                                                        std::uint32_t page_shift) noexcept
{
    const auto whole = (bytes >> page_shift) + ((bytes & ((1ULL << page_shift) - 1)) != 0 ? 1 : 0);
    return whole > pages ? whole : pages;
}

// Transfer pages of a launch that loads 'bytes' from 'pages' distinct pages,
// with the slowdown of repeated reads (linear between the points).
HBFSIM_SETTLE_HD constexpr std::uint64_t repeated_transfer_pages(const RequestBandwidth& t, std::uint64_t pages,
                                                                 std::uint64_t bytes,
                                                                 std::uint32_t page_shift) noexcept
{
    const auto whole = pages_of_reads(pages, bytes, page_shift);
    if (pages == 0) return whole;
    std::uint32_t k = 0;
    while (k < 4 && whole >= (pages << (k + 1))) ++k;
    const std::uint64_t low = t.repeat_milli[k] != 0 ? t.repeat_milli[k] : 1000;
    std::uint64_t milli = low;
    if (k < 4) {
        const std::uint64_t high = t.repeat_milli[k + 1] != 0 ? t.repeat_milli[k + 1] : 1000;
        const auto part = (whole - (pages << k)) * 1000 / (pages << k);
        milli = high > low ? low + (high - low) * part / 1000 : low - (low - high) * part / 1000;
    }
    return (whole * milli + 999) / 1000;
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
    // In-kernel wait: the pool's queue, in up to kWaitChannels words
    // (WaitView::word_mask) that each stand for an equal share of its
    // bandwidth. The warps of a grid use all words equally. A word is the time
    // at which its share is free, in eighths of a %globaltimer ns. One word per
    // L2 line: a single word would be the hottest address of the kernel and
    // would slow the L2 slice that holds it. A slow pool uses fewer words, so
    // that a word's turn stays short against the read latency.
    std::uint64_t wait_queue[kWaitChannels][16];
    // The same for each stack of a pool of several stacks: stack s has the
    // words from s << WaitView::stack_shift on. [1] to [8]: pages in HBM with a
    // share of their own (WaitView::native_word).
    std::uint64_t stack_queue[kWaitChannels][16];
    // Pages by SM, for the same reason; the host adds them up. By kWaitCount*.
    std::uint64_t wait_pages[kWaitSms][kWaitCounts];
    // In-kernel wait: the launch's critical wait. A block that starts in the
    // slot of a block that finished continues that slot's chain, so the time
    // waited in one warp slot of one SM adds up over the blocks that ran
    // there; the launch's wait is the largest sum. Each word is epoch << 32 |
    // units of 8 ns, for the last launches (wait_slot()).
    std::uint64_t wait_launch[kWaitLaunches];
    std::uint64_t wait_chain[kWaitLaunches][kWaitWarps];
    // Flash effects of the claims (fast_flash.hpp); word 0 = none.
    fast_flash::State flash;
    // With bank queues: the turns of all pages, also of those that wait for a
    // bank and have none in wait_queue. Same words and unit as wait_queue.
    // [1] holds the latest completion (ns) of a page that waited on this word.
    // Reset both entries when replay starts an independent burst.
    std::uint64_t all_queue[kWaitChannels][16];
    // In-kernel wait: when each bank is free (WaitView::bank_mask), in the
    // unit of wait_queue. A page's bank is its number modulo the banks.
    std::uint64_t bank_tail[kBankTails];
};

// The queues of the in-kernel wait for C++ code: prefetches and the settle step
// of cached modules take their turns on the same words as the claims.
struct QueueShape {
    std::uint32_t turn, word_mask, word_shift;  // WaitView's fields
    std::uint32_t stack_turn, stack_mask, stack_shift;
    std::uint32_t service;
    bool take;
    std::uint32_t bank_mask;
    std::int32_t bank_hold;
    std::uint32_t bank_leave;
};
HBFSIM_SETTLE_HD constexpr QueueShape queue_shape(const WaitView& v) noexcept
{
    return {v.turn,        v.word_mask, v.word_shift,  v.stack_turn, v.stack_mask, v.stack_shift,
            v.service,     v.take != 0, v.bank_mask,   v.bank_hold,  v.bank_leave};
}

// Takes 'count' turns on one word for requests at at_ns; returns the end of the
// last one (ns). shift: log2 of the words that share the server, or 0 if the
// caller gives every word its share of a batch.
template <class Ops>
HBFSIM_SETTLE_HD std::uint64_t queue_turn(Ops& ops, std::uint64_t* word, std::uint64_t at_ns, std::uint32_t turn,
                                          std::uint32_t shift, std::uint64_t count, bool take)
{
    const auto at = at_ns << kWaitQueueShift;
    const auto amount = count * turn;
    ops.fetch_max64(word, at);
    const auto before = ops.fetch_add64(word, take ? amount : 0);
    // Behind other requests a word serves at its share of the bandwidth. On an
    // idle queue the whole server is free.
    const auto end = before > at ? before + amount : at + (amount >> shift);
    return (end + (1U << kWaitQueueShift) - 1) >> kWaitQueueShift;
}

// The end of the transfer slots of 'count' pages of one stack that reach the
// pool at at_ns. sequence: numbers the requests, to use all words equally.
template <class Ops>
HBFSIM_SETTLE_HD std::uint64_t pool_turn(Ops& ops, Area& area, const QueueShape& q, std::uint32_t stack,
                                         std::uint64_t at_ns, std::uint32_t sequence, std::uint64_t count)
{
    auto end = at_ns;
    if (q.turn != 0) {
        end = queue_turn(ops, area.wait_queue[sequence & q.word_mask], at_ns, q.turn, q.word_shift, count, q.take);
    }
    if (q.stack_turn != 0) {
        const auto word = (stack << q.stack_shift) + (sequence & q.stack_mask);
        end = arch::max_u64(end, queue_turn(ops, area.stack_queue[word % kWaitChannels], at_ns, q.stack_turn,
                                            q.stack_shift, count, q.take));
    }
    return end;
}

// When one page that is requested at at_ns is ready (ns), its bank included. A
// page that finds its bank reading waits for it and leaves after its own read, but
// not before the pool could have moved all pages requested up to now: more pages
// than banks need the pool's bandwidth, too. Any other page takes the next slot
// behind the pages that do not wait, and its bank stays busy until it has left.
// (Agreement with MQSim: docs/reference/flash-geometry.md.)
template <class Ops>
HBFSIM_SETTLE_HD std::uint64_t page_ready(Ops& ops, Area& area, const QueueShape& q, std::uint32_t stack,
                                          std::uint64_t page, std::uint64_t at_ns, std::uint32_t sequence)
{
    const auto at = at_ns << kWaitQueueShift;
    const auto service = static_cast<std::uint64_t>(q.service) << (kReadyUnitShift + kWaitQueueShift);
    const auto latency = service >> kWaitQueueShift;
    auto* tail = &area.bank_tail[page & q.bank_mask];
    auto earliest = at_ns;
    if (q.bank_mask != 0) {
        ops.fetch_max64(tail, at);
        const auto start = ops.fetch_add64(tail, q.take ? service + static_cast<std::int64_t>(q.bank_hold) : 0);
        auto* word = area.all_queue[sequence & q.word_mask];
        const auto covered = ops.load64(word + 1);
        const auto all = q.turn == 0 ? at_ns : queue_turn(ops, word, at_ns, q.turn, q.word_shift, 1, q.take);
        if (start > at) {
            // A waiting page gives up its early position in the pool, but it
            // must still use its stack. Do not reserve another pool slot.
            auto stack_only = q;
            stack_only.turn = 0;
            const auto transfer = pool_turn(ops, area, stack_only, stack, at_ns, sequence, 1);
            const auto bank = (start + service + q.bank_leave + (1U << kWaitQueueShift) - 1) >> kWaitQueueShift;
            const auto ready = arch::max_u64(bank, arch::max_u64(all, transfer) + latency);
            if (q.take) ops.fetch_max64(word + 1, ready);
            return ready;
        }
        // While a previously delayed page covers the end of this burst, an
        // independent page may go first. Once the burst outlasts that page,
        // its final completion has to cover the transfer of all pages again.
        if (all + latency > covered) earliest = all;
    }
    const auto ready = arch::max_u64(earliest, pool_turn(ops, area, q, stack, at_ns, sequence, 1)) + latency;
    if (q.bank_mask != 0 && q.take) {
        ops.fetch_max64(tail, (ready << kWaitQueueShift) + static_cast<std::int64_t>(q.bank_hold));
    }
    return ready;
}

// The same for a whole launch: 'pages' pages, spread evenly over the stacks.
template <class Ops>
HBFSIM_SETTLE_HD std::uint64_t pool_batch(Ops& ops, Area& area, const QueueShape& q, std::uint32_t stacks,
                                          std::uint64_t at_ns, std::uint64_t pages)
{
    auto end = at_ns;
    const auto share = [&](std::uint64_t* word, std::uint32_t turn, std::uint64_t all, std::uint32_t words,
                           std::uint32_t index) {
        const auto count = all / words + (index < all % words ? 1 : 0);
        if (count != 0) end = arch::max_u64(end, queue_turn(ops, word, at_ns, turn, 0, count, q.take));
    };
    for (std::uint32_t i = 0; q.turn != 0 && i <= q.word_mask; ++i) {
        share(area.wait_queue[i], q.turn, pages, q.word_mask + 1, i);
    }
    const auto lanes = stacks * (q.stack_mask + 1);
    for (std::uint32_t i = 0; q.stack_turn != 0 && i < lanes && i < kWaitChannels; ++i) {
        share(area.stack_queue[i], q.stack_turn, pages, lanes, i);
    }
    return end;
}

// The queue policy of a prefetched page (arch::PoolFill).
struct SettleQueue {
    Area* area;
    QueueShape shape;
    std::uint32_t sequence;
    template <class Ops>
    HBFSIM_SETTLE_HD arch::PoolSchedule reserve(Ops& ops, arch::ArchPoolTable& table, std::uint32_t pool,
                                                std::uint64_t page, std::uint32_t bytes, std::uint64_t now,
                                                std::uint32_t) const
    {
        arch::PoolSchedule s{};
        const auto& params = table.pools[pool];
        s.service = arch::pool_service(params, bytes, 0);
        if (!s.service.valid) return s;
        s.stack = static_cast<std::uint32_t>(page % params.stacks);
        s.ready_ns = page_ready(ops, *area, shape, s.stack, page, now, sequence);
        s.media_ready = s.ready_ns - (static_cast<std::uint64_t>(shape.service) << kReadyUnitShift);
        s.valid = true;
        return s;
    }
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

// The slot of a launch in Area::wait_launch and wait_chain. Both are raised with
// atomic maxima, so a slot only ever goes on to larger epochs. Launches from a
// CUDA graph have the epochs of the upper half (graph_launches.hpp) and get the
// upper half of the slots; a launch by the application can follow them.
HBFSIM_SETTLE_HD constexpr std::uint32_t wait_slot(std::uint32_t epoch) noexcept
{
    return epoch % (kWaitLaunches / 2) + (epoch >> 31) * (kWaitLaunches / 2);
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

// The sense latency a launch's batch starts with. Under a latency table with
// several classes the stream can start as soon as a page of the fastest class
// is sensed. smallest: the table's smallest page service
// (fast_latency::Tables::smallest); 0 = no table, the pool's own latency.
HBFSIM_SETTLE_HD constexpr std::uint64_t batch_sense_ns(const Descriptor& d,
                                                        std::uint64_t smallest) noexcept
{
    const auto transfer = d.page_service_ns - d.sense_ns;
    return smallest == 0 ? d.sense_ns : smallest > transfer ? smallest - transfer : 0;
}

// Time from a launch's start until the last of its pages is read, when it
// asks for them all at once: arch::batch_ns of the fullest stack's transfers
// and the link's. Per-page times are kept in picoseconds (stack_transfer_ps,
// link_transfer_ps) and rounded up once per launch.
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
    return arch::batch_ns(d.sense_ns, media, d.has_link != 0 ? link_pages : 0,
                          d.has_link != 0 ? d.link_rtt_ns : 0);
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

// Registers that the claims of new pages behind the HBM cache or on several
// stacks need beside the kernel's own.
inline constexpr std::uint32_t kCachedClaimRoom = 32;
// A cap with that room, for a kernel whose cap leaves less: one resident block
// after another is given up for it, down to two. Without the room ptxas keeps the
// kernel's own values in memory, which costs more than the block (fused_moe with
// 94 registers, five blocks and a cap of 96: 4 times the native time at 4,096
// tokens; with four blocks and 128 registers 1.3 times).
inline constexpr std::uint32_t roomier_register_cap(std::uint32_t cap, std::uint32_t native_regs,
                                                    std::uint32_t threads) noexcept
{
    if (!cap || !threads) return cap;
    const std::uint32_t block = (threads + 31) / 32 * 32;
    for (auto blocks = 65536U / (cap * block); cap < native_regs + kCachedClaimRoom && blocks > 2;) {
        --blocks;
        const auto next = 65536U / (blocks * block) / 8 * 8;
        cap = next > 248 ? 248 : next;
    }
    return cap;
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
    std::uint64_t file_offset{0};
    bool native{false};           // HBFSIM_CACHE_POLICY_NATIVE: in HBM on the pool's stacks
};

// Whether the registered ranges leave out a part of an allocation, as when some
// experts of a weight tensor stay in HBM. allocations: (begin, bytes) of the
// allocation of each range. Allocators round large blocks up to 2 MiB.
inline bool leaves_pages_out(const std::vector<RangeSpan>& ranges,
                             const std::vector<std::pair<std::uint64_t, std::uint64_t>>& allocations)
{
    struct Coverage {
        std::uint64_t first{UINT64_MAX}, end{}, bytes{};
    };
    std::map<std::pair<std::uint64_t, std::uint64_t>, Coverage> registered;
    for (std::size_t i = 0; i < ranges.size() && i < allocations.size(); ++i) {
        if (!allocations[i].second) continue;  // no backing allocation for this range
        auto& c = registered[allocations[i]];
        const auto& r = ranges[i];
        c.first = std::min(c.first, r.base);
        c.end = std::max(c.end, r.base + r.length);
        c.bytes += r.length;
    }
    return std::any_of(registered.begin(), registered.end(), [](const auto& entry) {
        const auto& [allocation, c] = entry;
        // Registrations cannot overlap. A gap between two of them is
        // inside the allocation, even if it is smaller than a rounding unit.
        return c.end - c.first > c.bytes || allocation.second >= c.bytes + (2ULL << 20);
    });
}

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
    // Claims count each launch's pages per stack: every pool of several
    // stacks, whether or not the stacks carry native traffic too.
    bool striped{false};
    bool native{false};  // a range of pages in HBM
    // (first page, page count) of every registered range, by first page.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> registered;
};

// Pages [first, first + pages) of the hull hold the logical pages from
// 'logical' on (media logical address / page bytes, arch_pool.hpp).
struct DirectorySpan {
    std::uint64_t first;
    std::uint64_t pages;
    std::uint64_t logical;
    bool native{false};
    bool operator==(const DirectorySpan&) const = default;
};
// The directory's contents before any fill: one span per range. Empty when a
// logical page number does not fit a directory word.
inline std::vector<DirectorySpan> directory_spans(const Plan& plan, const RangeSpan* ranges,
                                                  std::size_t count)
{
    std::vector<DirectorySpan> spans;
    const std::uint64_t page = 1ULL << plan.shift;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = ranges[i];
        const auto first = (r.base - plan.begin) >> plan.shift;
        const auto last = (r.base + r.length - 1 - plan.begin) >> plan.shift;
        const DirectorySpan s{first, last - first + 1, r.file_offset / page, r.native};
        if (s.logical + s.pages >= arch::kDirectoryPageMask) return {};
        spans.push_back(s);
    }
    std::sort(spans.begin(), spans.end(),
              [](const DirectorySpan& a, const DirectorySpan& b) { return a.first < b.first; });
    return spans;
}
// Words of the directory's allocation (WaitView::native_lines).
inline std::uint64_t directory_entries(const Plan& plan) { return plan.native ? 3 * plan.pages : plan.pages; }
inline std::vector<std::uint64_t> directory_image(const DirectorySpan& span, std::uint32_t stacks)
{
    std::vector<std::uint64_t> words(span.pages);
    for (std::uint64_t i = 0; i < span.pages; ++i) {
        const auto logical = span.logical + i;
        words[i] = arch::directory_word(logical, static_cast<std::uint32_t>(logical % (stacks ? stacks : 1))) |
                   (span.native ? arch::kDirectoryNative : 0);
    }
    return words;
}
// Moves the cache's contents to a directory laid out differently (a new hull
// or new file offsets): each tag finds its page's new word, which takes the
// tag's way, or loses its word when the page is no longer registered. words:
// the image of every span, in the order of spans. A page found this way is
// installed; its fill time is still in the tag.
inline void rebind_directory(const arch::TagArrayDesc& cache, std::vector<arch::TagEntry>& entries,
                             const std::vector<DirectorySpan>& spans,
                             std::vector<std::vector<std::uint64_t>>& words)
{
    std::vector<std::pair<std::uint64_t, std::size_t>> by_logical;  // (first logical page, span)
    for (std::size_t i = 0; i < spans.size(); ++i) by_logical.emplace_back(spans[i].logical, i);
    std::sort(by_logical.begin(), by_logical.end());
    for (std::size_t e = 0; e < entries.size(); ++e) {
        auto& tag = entries[e].tag;
        if (tag == 0) continue;
        const auto page = arch::tag_page(tag);
        tag = (page + 1) & arch::kDirectoryPageMask;
        auto it = std::upper_bound(by_logical.begin(), by_logical.end(),
                                   std::pair{page, SIZE_MAX});
        if (it == by_logical.begin()) continue;
        const auto& s = spans[(--it)->second];
        if (page - s.logical >= s.pages) continue;
        const auto at = page - s.logical;
        words[it->second][at] |= arch::kDirectoryInstalled | arch::kDirectoryReferenced |
                                 (static_cast<std::uint64_t>(e % cache.ways) << arch::kDirectoryWayShift);
        tag = arch::directory_tag(page, s.first + at);
    }
}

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
        if (r.native && (table.pools[pool.index].flags & arch::kPoolInterleaved) == 0) {
            return refuse("native_range_needs_shared_stacks");
        }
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
    // FAST capacity has no claim for several stacks: it keeps the even split.
    plan.striped = table.pools[plan.pool].stacks > 1 && !accept_capacity;
    for (std::size_t i = 0; i < count; ++i) plan.native = plan.native || ranges[i].native;
    if (plan.native && !plan.striped) return refuse("native_range_needs_shared_stacks");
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
    d.interleaved = plan.striped ? 1U : 0U;
    d.sense_ns = sat_mul64(service.latency_ns, time_scale);
    d.time_scale = time_scale;
    // Interleaved wait claims already reserve the selected stack's queue.
    d.consume_view = d.interleaved ? consume_view(d) & 0xffffffffULL : consume_view(d);
    d.cache = descriptor_cache_word(plan.cache, plan.pool);
    out = d;
    return true;
}

// log2 of the words of a queue whose server moves one page in page_ps: as many
// as keep a word's turn within kWaitLongestTurnPs, at most 1 << most.
constexpr std::uint32_t wait_word_shift(std::uint64_t page_ps, std::uint32_t most) noexcept
{
    std::uint32_t shift = 0;
    while (shift < most && page_ps <= (kWaitLongestTurnPs >> (shift + 1))) ++shift;
    return shift;
}

// Costs of single requests to memory that the L2 cache does not keep, from the
// profile's points (RequestBandwidth). The n-th read of a page in a launch
// takes repeat[n]: n reads together take n times the profile's slowdown at n.
inline void wait_read_costs(WaitView& v, const RequestBandwidth& t, std::uint64_t pool_ps, std::uint64_t link_ps,
                            std::uint32_t stacks) noexcept
{
    const auto word = [](unsigned __int128 value) {
        return static_cast<std::uint32_t>(value > 0xffffffU ? 0xffffffU : value);
    };
    for (std::uint32_t i = 0; i < 33; ++i) {
        const std::uint64_t bytes = std::uint64_t{i} * 4;
        const auto media = request_stack_ps(t, bytes, pool_ps) / (stacks == 0 ? 1 : stacks);
        const unsigned __int128 page = media > link_ps ? media : link_ps;
        v.read_cost[i] = word((page * bytes * 256 / 1000 + (1ULL << v.page_shift) / 2) >> v.page_shift);
    }
    const auto together = [&](std::uint32_t n) -> std::uint64_t {
        std::uint32_t k = 0;
        while (k < 4 && n >= (2U << k)) ++k;
        const auto at = [&](std::uint32_t i) -> std::uint64_t {
            return t.repeat_milli[i] != 0 ? t.repeat_milli[i] : 1000;
        };
        const std::uint64_t base = 1ULL << k;
        const auto milli = k == 4 ? at(4) * base : at(k) * (2 * base - n) + at(k + 1) * (n - base);
        return milli * 256 * n / (base * 1000);
    };
    for (std::uint32_t n = 1; n < 17; ++n) {
        const auto sum = together(n), before = n == 1 ? 0 : together(n - 1);
        v.read_repeat[n] = static_cast<std::uint32_t>(sum > before ? sum - before : 0);
    }
}

// What the view needs beyond the descriptor.
struct WaitRun {
    std::uint64_t area{0};
    std::uint64_t timing{0};
    bool zero_injected{false};
    bool latency_table{false};
    const arch::TagArrayDesc* cache{nullptr};     // of a pool behind the HBM cache
    const RequestBandwidth* requests{nullptr};    // the settle area's table
    bool queued{true};  // false: the transfers moved earlier (fast_flash.hpp, lead_ns)
    bool banks{false};  // pages of one bank wait for each other
    bool shared{false};  // the pool's link is shared with other clients
    bool hbm_pages{false};  // kernels may read a tensor's pages in HBM and in the pool together
    bool native{false};     // pages in HBM are registered (Plan::native)
    std::uint64_t native_ps{0};  // one of them on its stack (native_stack_ps); 0 = not charged
    bool native_shared{false};   // they queue with the pool's own pages (NativeTraffic::Borrow)
};

// The pool's banks, a power of two; 0: more than the settle area keeps, a pool
// that no such device could be.
constexpr std::uint32_t pool_banks(const Descriptor& d) noexcept
{
    const std::uint64_t stacks = d.stacks == 0 ? 1 : d.stacks;
    if (d.stack_transfer_ps == 0) return 0;
    const auto reads = (static_cast<unsigned __int128>(d.sense_ns) * 1000 + d.stack_transfer_ps) * stacks /
                       d.stack_transfer_ps;
    std::uint64_t banks = kCubeBanks;
    while (banks < reads && banks <= kBankTails) banks *= 2;
    return banks > kBankTails ? 0 : static_cast<std::uint32_t>(banks);
}

// The in-kernel wait's view of a described run. An empty view, on which a
// kernel built for the wait traps, stands for a run it does not cover.
inline WaitView wait_view(const Descriptor& d, const WaitRun& run) noexcept
{
    WaitView v{};
    const bool cached = (d.cache & kDescriptorCacheOn) != 0;
    const bool reads = run.requests != nullptr && run.requests->every_read != 0;
    if (d.magic != kDescriptorMagic || (cached && (run.cache == nullptr || d.directory == 0)) ||
        (d.interleaved != 0 && d.directory == 0) || (reads && (cached || d.interleaved != 0))) {
        return v;
    }
    const auto word = [](unsigned __int128 value) {
        return static_cast<std::uint32_t>(value > 0x7fffffffU ? 0x7fffffffU : value);
    };
    const std::uint32_t stacks = d.stacks == 0 ? 1 : d.stacks;
    v.states = d.page_states;
    v.first_page = static_cast<std::uint32_t>(d.hull_begin >> d.page_shift);
    v.pages = static_cast<std::uint32_t>(d.hull_pages > 0xffffffffU ? 0xffffffffU : d.hull_pages);
    v.service = word((static_cast<unsigned __int128>(d.sense_ns) + d.link_rtt_ns + (1U << kReadyUnitShift) / 2) >>
                     kReadyUnitShift);
    v.transfer = word(d.page_service_ns - d.sense_ns - d.link_rtt_ns);
    v.page_shift = d.page_shift;
    // One page on all stacks together, or on the link if that is slower.
    const unsigned __int128 media = d.stack_transfer_ps;
    const unsigned __int128 pool = std::max(media, static_cast<unsigned __int128>(d.link_transfer_ps) * stacks);
    const auto turn = [&](unsigned __int128 ps, std::uint32_t over, std::uint32_t shift) {
        return word(((ps << shift << kWaitQueueShift) + 500ULL * over) / (1000ULL * over));
    };
    v.word_shift = wait_word_shift(static_cast<std::uint64_t>(pool / stacks), std::countr_zero(kWaitChannels));
    v.word_mask = (1U << v.word_shift) - 1;
    if (run.queued) v.turn = turn(pool, stacks, v.word_shift);
    if (d.interleaved != 0) {
        std::uint32_t most = 0;
        while ((stacks << (most + 1)) <= kWaitChannels) ++most;
        v.stack_shift = wait_word_shift(d.stack_transfer_ps, most);
        v.stack_mask = (1U << v.stack_shift) - 1;
        // A link slower than one stack hides every imbalance between them.
        if (run.queued && d.link_transfer_ps < d.stack_transfer_ps) v.stack_turn = turn(media, 1, v.stack_shift);
        if (v.stack_turn != 0) v.needs |= kWaitNeedsStacks;
    }
    if (cached) {
        v.needs |= kWaitNeedsCache;
        v.cache_sets = run.cache->sets_address;
        v.cache_entries = run.cache->entries_address;
        v.cache_set_count = run.cache->sets;
        v.cache_ways = run.cache->ways;
    }
    v.directory = d.directory;
    if (reads) {
        v.needs |= kWaitNeedsReads;
        wait_read_costs(v, *run.requests, d.stack_transfer_ps, d.link_transfer_ps, stacks);
    }
    if (const auto banks = run.banks && run.queued && !reads ? pool_banks(d) : 0U; banks != 0) {
        constexpr auto unit = 1U << kWaitQueueShift;
        v.needs |= kWaitNeedsBanks;
        v.bank_mask = banks - 1;
        v.bank_hold = static_cast<std::int32_t>(word(d.stack_transfer_ps * unit / 1000)) -
                      static_cast<std::int32_t>(word(static_cast<unsigned __int128>(d.link_rtt_ns) * unit));
        v.bank_leave = word(static_cast<unsigned __int128>(d.page_service_ns - d.sense_ns - d.link_rtt_ns) * unit);
    }
    if (run.shared) {
        v.needs |= kWaitNeedsLink;
        v.shared = 1;
    }
    if (run.native && d.interleaved != 0) {
        v.needs |= kWaitNeedsNative;
        // Queues of their own: a word's turn, that of a part, stays as short as HBF's.
        v.native_line_shift = v.native_shift = v.stack_shift;
        if (!run.native_shared) {
            v.native_line_shift = 0;
            while ((stacks << (v.native_line_shift + 1)) <= kWaitChannels) ++v.native_line_shift;
            v.native_shift = wait_word_shift(std::max<std::uint64_t>(run.native_ps, d.stack_transfer_ps) / kNativeParts,
                                             v.native_line_shift + kNativeSlotShift);
            v.native_line_shift = std::min(v.native_line_shift, v.native_shift);
        }
        v.native_turn = run.native_ps != 0 ? turn(run.native_ps, 1, v.native_shift) : 0U;
        v.native_word = run.native_shared ? 0U : static_cast<std::uint32_t>(sizeof(std::uint64_t));
        v.native_lines = d.directory + d.hull_pages * sizeof(std::uint64_t);
    }
    v.early_turn = run.hbm_pages ? 0U : 1U;
    v.table = run.latency_table ? 1U : 0U;
    // Accumulate records without waiting; an in-kernel wait has no other record.
    const bool waits = !run.zero_injected && d.mode == static_cast<std::uint32_t>(Mode::Apply);
    v.zero_injected = waits ? 0U : 1U;
    v.take = waits ? ~0U : 0U;
    v.area = run.area;
    v.timing = run.timing;
    v.generation = d.generation;
    return v;
}

#endif

}  // namespace hbfsim::fast_settle