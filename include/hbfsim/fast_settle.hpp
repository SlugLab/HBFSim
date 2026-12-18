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
inline constexpr std::uint64_t kMaxStatePages = 1ULL << 28;  // 1 GiB of states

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
    std::uint32_t reserved0;
    std::uint64_t reserved[7];
};
static_assert(sizeof(Descriptor) == 192);

// Registers are allocated to a warp in units of this many (sm_50 and later).
inline constexpr std::uint64_t kRegisterAllocationUnit = 256;

// Running totals, written by the settling warp of each launch.
struct alignas(64) Totals {
    std::uint64_t launches;
    std::uint64_t pages;
    std::uint64_t delay_ns;
    std::uint64_t realized_ns;
    std::uint64_t max_chain;
    std::uint64_t timeouts;
    std::uint64_t reserved[2];
};
static_assert(sizeof(Totals) == 64);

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
    std::uint64_t reserved;
};
static_assert(sizeof(LaunchSlot) == 64);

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

struct alignas(64) Area {
    Descriptor descriptor;
    Totals totals;
    LaunchSlot slots[kLaunchSlots];
    LaunchRecord records[kRecordSlots];
};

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
HBFSIM_SETTLE_HD constexpr std::uint64_t launch_waves(
    std::uint64_t blocks, std::uint64_t block_threads, std::uint64_t block_smem,
    std::uint64_t regs_per_thread, const DeviceLimits& limits) noexcept
{
    if (blocks == 0 || block_threads == 0 || limits.sm_count == 0 ||
        limits.max_threads_per_sm == 0 || limits.max_blocks_per_sm == 0) {
        return 1;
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
    const auto resident = per_sm * limits.sm_count;
    return (blocks + resident - 1) / resident;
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

HBFSIM_SETTLE_HD constexpr std::uint64_t settle_delay_ns(
    const Descriptor& d, std::uint64_t pages, std::uint64_t chain) noexcept
{
    if (pages == 0) {
        return 0;
    }
    const auto stacks = d.stacks == 0 ? 1U : d.stacks;
    const auto latency = sat_mul64(chain, d.page_service_ns);
    const auto per_stack = pages / stacks + (pages % stacks != 0 ? 1 : 0);
    const auto media = sat_mul64(per_stack, d.stack_transfer_ns);
    const auto link = d.has_link != 0
                          ? arch::sat_add(sat_mul64(pages, d.link_transfer_ns),
                                          d.link_rtt_ns)
                          : 0;
    return arch::max_u64(arch::max_u64(latency, media), link);
}

#if !defined(__CUDACC_RTC__) && !defined(__CUDA_ARCH__)

// One range of the range table, as the planner needs it.
struct RangeSpan {
    std::uint64_t base;
    std::uint64_t length;
    std::uint32_t mode;           // 1 = FAST timing range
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
    // (first page, page count) of every registered range, by first page.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> registered;
};

inline Plan plan_page_states(const RangeSpan* ranges, std::size_t count,
                             const arch::ArchPoolTable& table,
                             std::uint64_t max_pages)
{
    Plan plan{};
    const auto refuse = [&](const char* reason) {
        plan = Plan{};
        plan.reason = reason;
        return plan;
    };
    if ((table.flags & arch::kTableCacheEnabled) != 0) {
        return refuse("hbm_cache");
    }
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
        if (r.mode != 1) {
            return refuse("range_mode_not_fast");
        }
        const auto pool = arch::select_pool(table, r.pool_selector);
        if (!pool.valid) {
            return refuse("range_pool_invalid");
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
    plan.begin = begin;
    plan.pages = pages;
    plan.shift = shift;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = ranges[i];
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
    out = d;
    return true;
}

#endif

}  // namespace hbfsim::fast_settle