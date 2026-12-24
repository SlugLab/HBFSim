#pragma once

// FAST settle for pools behind the HBM cache (profiles a1, a5, nvme-*).
//
// The settle kernels claim the first touch of each page in a launch
// (fast_settle.hpp). For a pool the HBM cache fronts, the claiming thread of
// a module built with TransformRequest::fast_cache then reads the page's
// directory word (arch_pool.hpp, "page directory"). A resident page whose
// fill is complete needs nothing else: the inline code counts a hit and goes
// on. Every other claim calls __hbfsim_settle_cache, which runs
// directory_claim below and returns what the thread adds to its accumulator:
//   miss          the page's latency-table entry (pool page service: sense,
//                 transfer, and the link terms of a linked pool: the fill
//                 through the shared HBM I/O of the daisy chain, or the
//                 off-package link)
//   filled hit    nothing (native HBM access)
//   in-flight hit the time left until the fill's ready time (chain 1)
// The cache (tags, reference bits and directory) lives as long as the
// context, so it carries across launches, and prefetches fill it too.
// Only a miss is a pool request: it counts in the launch's pages (the
// transfer term and fast_requests) and in the pool counters. Its launch waits
// for the page before it ends, so later launches find the fill complete.
// A miss does not reserve the pool's queues by itself: the settle step
// reserves the launch's transfers together, behind the prefetches issued
// before the launch (settle_queue_delay in hbf_device.cu).

#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_latency.hpp>

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define HBFSIM_SETTLE_CACHE_HD __host__ __device__
#else
#define HBFSIM_SETTLE_CACHE_HD
#endif

namespace hbfsim::fast_settle {

// Set in the registers argument of __hbfsim_settle_enter / enter2 by a
// module built with TransformRequest::fast_cache, or fast_interleaved. A
// module traps on a pool whose claim it was not built with.
inline constexpr std::uint32_t kCacheEnterFlag = 0x100U;
inline constexpr std::uint32_t kStripedEnterFlag = 0x200U;

// Descriptor::cache (fast_settle.hpp): bit 0 the pool is behind the HBM
// cache, bits 8-15 the pool's index in the table; Descriptor::arch_table the
// device address of the pool table.
inline constexpr std::uint64_t kDescriptorCacheOn = 1ULL;
HBFSIM_SETTLE_CACHE_HD constexpr std::uint64_t descriptor_cache_word(bool on, std::uint32_t pool) noexcept
{
    return on ? (kDescriptorCacheOn | (static_cast<std::uint64_t>(pool & 0xffU) << 8)) : 0;
}
HBFSIM_SETTLE_CACHE_HD constexpr std::uint32_t descriptor_cache_pool(std::uint64_t word) noexcept
{
    return static_cast<std::uint32_t>((word >> 8) & 0xffU) < arch::kMaxPools
               ? static_cast<std::uint32_t>((word >> 8) & 0xffU)
               : 0U;
}

// cache, striped: Descriptor::cache and Descriptor::interleaved.
HBFSIM_SETTLE_CACHE_HD constexpr bool module_fits_pool(std::uint32_t registers, std::uint64_t cache,
                                                       std::uint32_t striped) noexcept
{
    return (cache & kDescriptorCacheOn) != 0 ? (registers & kCacheEnterFlag) != 0
                                             : striped == 0 || (registers & kStripedEnterFlag) != 0;
}

enum class CacheClaimKind : std::uint32_t {
    Miss = 0,         // pool request; installed in the cache
    Hit = 1,          // resident and filled
    InflightHit = 2,  // resident, fill still in flight
    Uncached = 3,     // no HBM cache in front of this pool: charged as a request
    Failed = 4,       // invalid table or pool: charged as a request
};

struct CacheClaim {
    std::uint64_t entry{0};  // accumulator entry (fast_latency::entry form)
    CacheClaimKind kind{CacheClaimKind::Failed};
    bool evicted{false};
};

// A pool request (counts in the launch's pages and transfer).
HBFSIM_SETTLE_CACHE_HD constexpr bool cache_claim_charged(const CacheClaim& c) noexcept
{
    return c.kind == CacheClaimKind::Miss || c.kind == CacheClaimKind::Uncached ||
           c.kind == CacheClaimKind::Failed;
}

// The kernel's own run for the settle step's transfer credit: the elapsed
// time less the time its warps spent in cache claims (claim_ns: the longest
// per-warp sum of claim-call time in the launch; waves: the launch's waves
// of busy blocks, each of which can be lengthened by that much), never below
// zero. The claims are instrumentation; a miss-heavy launch would otherwise
// hide its own transfer behind the time its claims took.
HBFSIM_SETTLE_CACHE_HD constexpr std::uint64_t elapsed_without_claims(std::uint64_t elapsed,
                                                                     std::uint64_t claim_ns,
                                                                     std::uint64_t waves) noexcept
{
    const auto w = waves == 0 ? 1 : waves;
    const auto c = claim_ns != 0 && w > UINT64_MAX / claim_ns ? UINT64_MAX : claim_ns * w;
    return elapsed > c ? elapsed - c : 0;
}

// The pool counters of a launch's 'misses' cache misses (each a demand fill
// of one page), as the per-access path accounts them one by one: requests,
// demand_requests, cache_misses, bytes, unscaled service, link bytes,
// shared-native bytes.
template <class Ops>
HBFSIM_SETTLE_CACHE_HD void account_cache_misses(Ops ops, arch::ArchPoolTable& table, std::uint32_t pool,
                                                 std::uint64_t misses)
{
    if (pool >= arch::kMaxPools || misses == 0) return;
    const auto& params = table.pools[pool];
    auto& counters = table.counters[pool];
    const std::uint64_t bytes = params.page_bytes;
    const auto service = arch::pool_service(params, params.page_bytes, 0);
    ops.add64(&counters.requests, misses);
    ops.add64(&counters.demand_requests, misses);
    ops.add64(&counters.cache_misses, misses);
    ops.add64(&counters.bytes, misses * bytes);
    ops.add64(&counters.service_ns, misses * service.service_ns);
    if ((params.flags & arch::kPoolHasLink) != 0) ops.add64(&counters.link_bytes, misses * bytes);
    const auto shared = arch::shared_native_bytes(params, params.page_bytes);
    if (shared != 0) ops.add64(&counters.shared_native_bytes, misses * shared);
}

// The fill of a claim's miss: the page's own service from the claim on.
struct ClaimFill {
    std::uint64_t ready_ns;
    HBFSIM_SETTLE_CACHE_HD arch::FillResult operator()() const { return {ready_ns, true}; }
};

// One claim of directory page 'index' of a cached pool at time 'now' (ns);
// seen: the page's directory word as the claiming thread read it. miss_entry:
// the page's latency-table entry (fast_latency::entry of its scaled service).
// lookup_only: another thread claimed the page in this launch (the per-access
// path counts such a touch as a per-launch filter repeat): look only, write
// nothing; a page that is not installed yet costs the miss entry, because
// its claimer is fetching it. The pool counters are the caller's.
template <class Ops>
HBFSIM_SETTLE_CACHE_HD CacheClaim directory_claim(Ops& ops, const arch::TagArrayDesc& cache,
                                                  std::uint64_t* words, std::uint64_t index,
                                                  std::uint64_t seen,
                                                  std::uint64_t now, std::uint64_t miss_entry,
                                                  bool lookup_only = false)
{
    CacheClaim out{};
    out.entry = miss_entry;
    std::uint64_t ready = 0;
    if (lookup_only) {
        if ((seen & arch::kDirectoryFilled) == 0) {
            ready = (seen & arch::kDirectoryInstalled) != 0
                        ? arch::directory_fill_time(ops, cache, index, seen)
                        : arch::kFillTimeUnknown;
        }
    } else {
        const ClaimFill fill{arch::sat_add(now, fast_latency::latency_of(miss_entry))};
        const auto result = arch::directory_access(ops, cache, words, index, seen, now, true, fill);
        if (result.outcome == arch::TagOutcome::Failed) {
            out.kind = CacheClaimKind::Failed;
            return out;
        }
        if (result.outcome == arch::TagOutcome::Miss) {
            out.kind = CacheClaimKind::Miss;
            out.evicted = result.evicted;
            return out;
        }
        ready = result.ready_ns;
    }
    if (ready <= now) {
        out.kind = CacheClaimKind::Hit;
        out.entry = 0;
        return out;
    }
    out.kind = CacheClaimKind::InflightHit;
    if (ready != arch::kFillTimeUnknown) {
        out.entry = fast_latency::entry(ready - now);
    }
    return out;
}

}  // namespace hbfsim::fast_settle

#undef HBFSIM_SETTLE_CACHE_HD
