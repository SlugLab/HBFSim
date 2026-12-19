#pragma once

// FAST settle for pools behind the HBM cache (profiles a1, a4-*, nvme-*).
//
// The settle kernels claim the first touch of each page in a launch
// (fast_settle.hpp). For a pool the HBM cache fronts, the claiming thread of
// a module built with TransformRequest::fast_cache then looks the page up in
// the SAME HBM-cache tag array the per-access (reference) path uses
// (arch::tag_access on ArchPoolTable::cache: key = logical page + 1, set =
// mix64(key) % sets, CLOCK with a reference bit set on insert and on hit, no
// eviction of a way whose fill is in flight while a filled way exists; the
// state lives for the whole context, so it carries across launches, and the
// reference's prefetch fills it too). What the claim adds to the thread's
// accumulator is what the reference charges for that access:
//   miss          the page's latency-table entry (pool page service: HBF read
//                 latency or per-stack transfer, plus the link transfer and
//                 round trip of a linked pool: the fill through the shared HBM
//                 I/O of the daisy chain, or the off-package link)
//   filled hit    nothing (native HBM access)
//   in-flight hit the time left until the fill's ready time (chain 1)
// Only a miss is a pool request: it counts in the launch's pages (the
// transfer term and fast_requests) and in the pool counters, accounted as the
// reference accounts a demand fill (requests, bytes, unscaled service, link
// and shared-native bytes, cache_misses and evictions). The fill does not
// reserve the pool's tail queues: settle charges bandwidth per launch with
// its transfer term (fast_settle::transfer_ns). The fill's ready time is the
// claim time plus the miss entry's latency.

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
// module built with TransformRequest::fast_cache. A module without it traps
// on an area whose pool the HBM cache fronts (it would charge every hit).
inline constexpr std::uint32_t kCacheEnterFlag = 0x100U;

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

template <class Ops>
struct CacheClaimFill {
    Ops* ops;
    arch::ArchPoolTable* table;
    std::uint32_t pool;
    std::uint32_t bytes;
    std::uint64_t now;
    std::uint64_t latency_ns;
    bool count;
    HBFSIM_SETTLE_CACHE_HD arch::FillResult operator()() const
    {
        if (!count) return {arch::sat_add(now, latency_ns), true};
        const auto& params = table->pools[pool];
        auto& counters = table->counters[pool];
        const auto service = arch::pool_service(params, bytes, 0);
        ops->add64(&counters.requests, 1);
        ops->add64(&counters.demand_requests, 1);
        ops->add64(&counters.bytes, bytes);
        ops->add64(&counters.service_ns, service.service_ns);
        if ((params.flags & arch::kPoolHasLink) != 0) {
            ops->add64(&counters.link_bytes, bytes);
        }
        const auto shared = arch::shared_native_bytes(params, bytes);
        if (shared != 0) {
            ops->add64(&counters.shared_native_bytes, shared);
        }
        return {arch::sat_add(now, latency_ns), true};
    }
};

HBFSIM_SETTLE_CACHE_HD inline void tag_acquire_fence()
{
#if defined(__CUDA_ARCH__)
    cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);
#else
    std::atomic_thread_fence(std::memory_order_acquire);
#endif
}

// Validate a lock-free hit against the same even sequence on each side
// of the lookup. On interference the claimant retries under the lock.
// The reference bit and sequence are validated together by mark_reference.
template <class Ops>
HBFSIM_SETTLE_CACHE_HD bool cache_peek_hit(Ops& ops, const arch::TagArrayDesc& desc, std::uint64_t key,
                                           std::uint64_t now)
{
    if (desc.sets == 0 || desc.ways == 0 || desc.ways > arch::kMaxWays || key == 0 ||
        desc.sets_address == 0 || desc.entries_address == 0) {
        return false;
    }
    const auto set = static_cast<std::uint32_t>(arch::mix64(key) % desc.sets);
    auto* sets = reinterpret_cast<arch::TagSet*>(static_cast<std::uintptr_t>(desc.sets_address));
    auto* entries = reinterpret_cast<arch::TagEntry*>(static_cast<std::uintptr_t>(desc.entries_address)) +
                    static_cast<std::uint64_t>(set) * desc.ways;
    const auto snapshot = ops.load64(&sets[set].clock);
    if (snapshot & arch::kInstalling) return false;
    tag_acquire_fence();
    for (std::uint32_t way = 0; way < desc.ways; ++way) {
        if (ops.load64(&entries[way].tag) != key) continue;
        if (ops.load64(&entries[way].epoch) != 0 || ops.load64(&entries[way].ready_ns) > now)
            return false;
        tag_acquire_fence();
        return arch::mark_reference(ops, sets[set], snapshot, way);
    }
    return false;
}

// The locked lookup of the HBM cache (epoch 0) with arch::tag_access's
// rules: hit on the key; otherwise fill() under the lock and install, victim
// = an empty way, else CLOCK (a way whose fill is in flight is skipped while
// any filled way remains; reference bits cleared as the hand passes; the
// installed way's bit set). It reads the set's tags and fill times in one
// pass (independent loads) instead of one way after another, which keeps the
// lock held for one memory round trip instead of tens. The cache array only
// ever holds epoch 0 (tag_access with epoch 0, arch_prefetch_page), so the
// "way from an older epoch" step of tag_access never selects a victim here;
// the epoch is still checked on the matching way.
template <class Ops, class Fill>
HBFSIM_SETTLE_CACHE_HD arch::TagResult cache_tag_access(Ops& ops, const arch::TagArrayDesc& desc,
                                                        std::uint64_t key, std::uint64_t now,
                                                        const Fill& fill)
{
    if (desc.sets == 0 || desc.ways == 0 || desc.ways > arch::kMaxWays || key == 0 ||
        desc.sets_address == 0 || desc.entries_address == 0) {
        return {};
    }
    const auto ways = desc.ways;
    const auto set = static_cast<std::uint32_t>(arch::mix64(key) % desc.sets);
    auto* sets = reinterpret_cast<arch::TagSet*>(static_cast<std::uintptr_t>(desc.sets_address));
    auto* entries = reinterpret_cast<arch::TagEntry*>(static_cast<std::uintptr_t>(desc.entries_address)) +
                    static_cast<std::uint64_t>(set) * ways;
    auto& header = sets[set];
    ops.lock(&header.lock);
    auto snapshot = ops.load64(&header.clock);
    std::uint64_t tags[arch::kMaxWays];
    std::uint64_t readys[arch::kMaxWays];
    for (std::uint32_t way = 0; way < ways; ++way) tags[way] = ops.load64(&entries[way].tag);
    for (std::uint32_t way = 0; way < ways; ++way) readys[way] = ops.load64(&entries[way].ready_ns);
    for (std::uint32_t way = 0; way < ways; ++way) {
        if (tags[way] == key && ops.load64(&entries[way].epoch) == 0) {
            (void)arch::mark_reference(ops, header, snapshot, way);
            ops.unlock(&header.lock);
            return {arch::TagOutcome::Hit, readys[way], 0, false};
        }
    }
    const arch::FillResult filled = fill();
    if (!filled.valid) {
        ops.unlock(&header.lock);
        return {};
    }
    snapshot = arch::begin_install(ops, header, snapshot);
    auto ref_mask = static_cast<std::uint32_t>(snapshot);
    std::uint32_t victim = ways;
    for (std::uint32_t way = 0; way < ways && victim == ways; ++way) {
        if (tags[way] == 0) victim = way;
    }
    if (victim == ways) {
        auto hand = ops.load32(&header.hand);
        if (desc.policy == static_cast<std::uint32_t>(arch::ReplacementPolicy::Random)) {
            victim = static_cast<std::uint32_t>(
                arch::mix64(desc.seed ^ key ^ (static_cast<std::uint64_t>(set) << 32) ^ hand) % ways);
            ops.store32(&header.hand, hand + 1);
        } else {
            hand %= ways;
            for (std::uint32_t scanned = 0; scanned < 2 * ways; ++scanned) {
                const auto way = hand;
                hand = (hand + 1) % ways;
                if (readys[way] > now) continue;  // fill in flight: not evictable yet
                if ((ref_mask & (1U << way)) != 0) {
                    ref_mask &= ~(1U << way);
                    continue;
                }
                victim = way;
                break;
            }
            if (victim == ways) {  // every way still filling
                victim = hand;
                hand = (hand + 1) % ways;
            }
            ops.store32(&header.hand, hand);
        }
    }
    const auto old_tag = tags[victim];
    const bool evicted = old_tag != 0;
    arch::install_tag(ops, header, entries[victim], key, filled.ready_ns, 0,
                      snapshot, ref_mask | (1U << victim));
    ops.unlock(&header.lock);
    return {arch::TagOutcome::Miss, filled.ready_ns, evicted ? old_tag : 0, evicted};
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

// One claim of logical page 'page' (media logical address / page bytes, the
// reference's key) of pool 'pool' at time 'now' (ns). miss_entry: the
// page's latency-table entry (fast_latency::entry of its scaled service).
// count: update the pool counters here (false: the caller adds them, e.g.
// once per warp on the device; the outcome is the same).
// lookup_only: the page was claimed in this launch by another thread (the
// reference counts such a touch as a per-launch filter repeat): look without
// the lock, install nothing, count nothing; a filled way gives a hit, a way
// in flight the time left, an absent page (the claimer has not installed it
// yet) the miss entry as an in-flight hit.
template <class Ops>
HBFSIM_SETTLE_CACHE_HD CacheClaim cache_claim(Ops& ops, arch::ArchPoolTable& table,
                                              std::uint32_t pool, std::uint64_t page,
                                              std::uint32_t bytes, std::uint64_t now,
                                              std::uint64_t miss_entry, bool count = true,
                                              bool lookup_only = false)
{
    CacheClaim out{};
    out.entry = miss_entry;
    if (pool >= arch::kMaxPools || (table.pools[pool].flags & arch::kPoolPresent) == 0 ||
        page == UINT64_MAX) {
        out.kind = CacheClaimKind::Failed;
        return out;
    }
    if ((table.flags & arch::kTableCacheEnabled) == 0 ||
        (table.pools[pool].flags & arch::kPoolHbmCached) == 0) {
        out.kind = CacheClaimKind::Uncached;
        return out;
    }
    if (lookup_only) {
        const auto& desc = table.cache;
        const auto key = page + 1;
        out.kind = CacheClaimKind::InflightHit;
        if (desc.sets == 0 || desc.ways == 0 || desc.ways > arch::kMaxWays ||
            desc.entries_address == 0 || desc.sets_address == 0) {
            return out;
        }
        const auto set = static_cast<std::uint32_t>(arch::mix64(key) % desc.sets);
        const auto* sets = reinterpret_cast<const arch::TagSet*>(static_cast<std::uintptr_t>(desc.sets_address));
        const auto snapshot = ops.load64(&sets[set].clock);
        if (snapshot & arch::kInstalling) return out;
        tag_acquire_fence();
        const auto* entries =
            reinterpret_cast<arch::TagEntry*>(static_cast<std::uintptr_t>(desc.entries_address)) +
            static_cast<std::uint64_t>(set) * desc.ways;
        for (std::uint32_t way = 0; way < desc.ways; ++way) {
            if (ops.load64(&entries[way].tag) != key || ops.load64(&entries[way].epoch) != 0) continue;
            const auto ready = ops.load64(&entries[way].ready_ns);
            tag_acquire_fence();
            if (((ops.load64(&sets[set].clock) ^ snapshot) & arch::kSequenceMask) != 0) return out;
            if (ready <= now) {
                out.kind = CacheClaimKind::Hit;
                out.entry = 0;
            } else {
                out.entry = fast_latency::entry(ready - now);
            }
            return out;
        }
        return out;
    }
    auto& counters = table.counters[pool];
    if (cache_peek_hit(ops, table.cache, page + 1, now)) {
        out.kind = CacheClaimKind::Hit;
        out.entry = 0;
        if (count) ops.add64(&counters.cache_hits, 1);
        return out;
    }
    const CacheClaimFill<Ops> fill{&ops, &table, pool, bytes, now,
                                   fast_latency::latency_of(miss_entry), count};
    const auto result = cache_tag_access(ops, table.cache, page + 1, now, fill);
    if (result.outcome == arch::TagOutcome::Failed) {
        out.kind = CacheClaimKind::Failed;
        return out;
    }
    if (result.outcome == arch::TagOutcome::Hit) {
        if (result.ready_ns > now) {
            out.kind = CacheClaimKind::InflightHit;
            out.entry = fast_latency::entry(result.ready_ns - now);
            if (count) ops.add64(&counters.cache_inflight_hits, 1);
        } else {
            out.kind = CacheClaimKind::Hit;
            out.entry = 0;
            if (count) ops.add64(&counters.cache_hits, 1);
        }
        return out;
    }
    out.kind = CacheClaimKind::Miss;
    out.evicted = result.evicted;
    if (count) {
        ops.add64(&counters.cache_misses, 1);
        if (result.evicted) {
            ops.add64(&counters.cache_evictions, 1);
        }
    }
    return out;
}

}  // namespace hbfsim::fast_settle

#undef HBFSIM_SETTLE_CACHE_HD
