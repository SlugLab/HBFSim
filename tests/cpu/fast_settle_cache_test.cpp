// FAST settle for pools behind the HBM cache (include/hbfsim/fast_settle_cache.hpp):
// the thread that claims a page in a launch looks the page up in the same
// HBM-cache tag array the per-access (reference) path uses and adds to its
// accumulator what the reference would charge: the miss entry (HBF read plus
// the fill through the link or the shared HBM I/O) on a miss, nothing on a
// filled hit, the remaining fill time on a hit whose fill is still in flight.
// Requests and the pool counters are accounted as the reference accounts them.
#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_latency.hpp>
#include <hbfsim/fast_settle.hpp>
#include <hbfsim/fast_settle_cache.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,    \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace arch = hbfsim::arch;
namespace fs = hbfsim::fast_settle;
namespace fl = hbfsim::fast_latency;

namespace {

struct SeqOps {
    std::uint64_t load64(const std::uint64_t* p) const { return *p; }
    void store64(std::uint64_t* p, std::uint64_t v) const { *p = v; }
    bool cas64(std::uint64_t* p, std::uint64_t& expected, std::uint64_t desired) const
    {
        if (*p == expected) {
            *p = desired;
            return true;
        }
        expected = *p;
        return false;
    }
    void add64(std::uint64_t* p, std::uint64_t v) const { *p += v; }
    std::uint64_t fetch_add64(std::uint64_t* p, std::uint64_t v) const
    {
        const auto old = *p;
        *p += v;
        return old;
    }
    void fetch_max64(std::uint64_t* p, std::uint64_t v) const { *p = std::max(*p, v); }
    std::uint32_t load32(const std::uint32_t* p) const { return *p; }
    void store32(std::uint32_t* p, std::uint32_t v) const { *p = v; }
    void or32(std::uint32_t* p, std::uint32_t v) const { *p |= v; }
    void lock(std::uint32_t* p) const
    {
        CHECK(*p == 0);
        *p = 1;
    }
    void unlock(std::uint32_t* p) const { *p = 0; }
};

constexpr std::uint32_t kPage = 4096;

// A one-pool table with an HBM cache of sets x ways pages in host memory.
struct Table {
    arch::ArchPoolTable table{};
    std::vector<arch::TagSet> sets;
    std::vector<arch::TagEntry> entries;
    Table(std::uint32_t set_count, std::uint32_t ways, bool cached = true, bool link = false,
          bool shared = false)
        : sets(set_count), entries(std::size_t{set_count} * ways)
    {
        table.magic = arch::kTableMagic;
        table.version = arch::kTableVersion;
        table.pool_count = 1;
        table.flags = arch::kTableFilterEnabled | (cached ? arch::kTableCacheEnabled : 0U);
        auto& p = table.pools[0];
        p.read_latency_ns = 20000;
        p.program_latency_ns = 100000;
        p.bandwidth_bytes_per_s = 1'536'000'000'000ULL;
        p.stacks = 1;
        p.page_bytes = kPage;
        p.flags = arch::kPoolPresent | (cached ? arch::kPoolHbmCached : 0U);
        if (link) {
            p.flags |= arch::kPoolHasLink | (shared ? arch::kPoolSharedWithNative : 0U);
            p.link_rtt_ns = 1000;
            p.link_bandwidth_bytes_per_s = 128'000'000'000ULL;
        }
        table.cache.sets_address = reinterpret_cast<std::uintptr_t>(sets.data());
        table.cache.entries_address = reinterpret_cast<std::uintptr_t>(entries.data());
        table.cache.sets = set_count;
        table.cache.ways = ways;
        table.cache.policy = 0;  // clock
        table.cache.page_bytes = kPage;
    }
    const arch::PoolCounters& counters() const { return table.counters[0]; }
};

}  // namespace

int main()
{
    SeqOps ops;
    const std::uint64_t miss = fl::entry(21003);  // service of a linked page, scaled

    // Interrupt an install immediately after writing the new key. Neither
    // reader can treat the empty victim's old ready_ns (0) as a filled hit.
    for (bool prefetch : {false, true}) {
        Table t(1, 1);
        struct PublishingOps : SeqOps {
            Table& t;
            bool observed{};
            void store64(std::uint64_t* p, std::uint64_t value)
            {
                *p = value;
                if (p != &t.entries[0].tag) return;
                observed = true;
                CHECK(!fs::cache_peek_hit(*this, t.table.cache, value, 100));
                const auto repeat = fs::cache_claim(*this, t.table, 0, value - 1, kPage, 100,
                                                     fl::entry(20000), false, true);
                CHECK(repeat.kind == fs::CacheClaimKind::InflightHit);
            }
        } writer{{}, t};
        if (prefetch) (void)arch::arch_prefetch_page(writer, t.table, 0, 7, kPage, 100, 1);
        else (void)fs::cache_claim(writer, t.table, 0, 7, kPage, 100, miss);
        CHECK(writer.observed);
    }
    // Pause a reader just before marking way 0. Replace both ways and
    // sweep CLOCK, leaving only way 1 marked in the new generation.
    {
        Table t(1, 2);
        for (unsigned page = 0; page < 2; ++page)
            (void)fs::cache_claim(ops, t.table, 0, page, kPage, 0, miss);
        t.sets[0].clock = (t.sets[0].clock & arch::kSequenceMask) | 2;
        struct Delayed : SeqOps {
            Table& t;
            bool fired{};
            bool cas64(std::uint64_t* p, std::uint64_t& expected, std::uint64_t desired)
            {
                fired = true;
                SeqOps peer;
                for (unsigned page = 2; page < 4; ++page)
                    (void)fs::cache_claim(peer, t.table, 0, page, kPage, 100000 * page, fl::entry(21003));
                CHECK(static_cast<std::uint32_t>(t.sets[0].clock) == 2);
                return SeqOps::cas64(p, expected, desired);
            }
        } delayed{{}, t};
        const bool hit = fs::cache_peek_hit(delayed, t.table.cache, 1, 100000);
        CHECK(delayed.fired && !hit && static_cast<std::uint32_t>(t.sets[0].clock) == 2);
    }
    // A second thread hits way 1 after the lock holder snapshots CLOCK.
    // Locked hits must retain both bits. Replacement must give the newly
    // referenced way its second chance before choosing the victim.
    for (bool settle : {true, false}) {
        for (bool replace : {false, true}) {
            Table t(1, 4);
            for (unsigned page = 0; page < 4; ++page)
                (void)fs::cache_claim(ops, t.table, 0, page, kPage, 0, miss);
            t.sets[0].clock = (t.sets[0].clock & arch::kSequenceMask) | (replace ? 1 : 0);
            struct Worker : SeqOps {
                Table& t;
                bool fired{};
                std::uint64_t load64(const std::uint64_t* p)
                {
                    const auto v = *p;
                    if (!fired && p == &t.sets[0].clock) {
                        fired = true;
                        SeqOps peer;
                        CHECK(fs::cache_peek_hit(peer, t.table.cache, 2, 100000));
                    }
                    return v;
                }
            } worker{{}, t};
            const auto fill = [] { return arch::FillResult{130000, true}; };
            const auto key = replace ? 5U : 1U;
            const auto result = settle
                ? fs::cache_tag_access(worker, t.table.cache, key, 100000, fill)
                : arch::tag_access(worker, t.table.cache, key, 0, 100000, fill);
            CHECK(worker.fired && t.sets[0].lock == 0);
            CHECK(result.evicted_tag == (replace ? 3U : 0U));
            CHECK(static_cast<std::uint32_t>(t.sets[0].clock) == (replace ? 4U : 3U));
        }
    }
    // Cold: a miss charges the miss entry and accounts one request.
    {
        Table t(64, 16, true, true, false);
        const auto c = fs::cache_claim(ops, t.table, 0, 7, kPage, 1'000'000, miss);
        CHECK(c.kind == fs::CacheClaimKind::Miss);
        CHECK(c.entry == miss);
        CHECK(fs::cache_claim_charged(c));
        CHECK(t.counters().cache_misses == 1);
        CHECK(t.counters().requests == 1 && t.counters().demand_requests == 1);
        CHECK(t.counters().bytes == kPage);
        CHECK(t.counters().link_bytes == kPage);
        CHECK(t.counters().shared_native_bytes == 0);
        // Unscaled no-queue service of one page, as the reference accounts it.
        CHECK(t.counters().service_ns == arch::pool_service(t.table.pools[0], kPage, 0).service_ns);
        // Warm: after the fill completed, a later launch's claim is a hit and
        // runs natively (no latency, no chain, no request).
        const auto h = fs::cache_claim(ops, t.table, 0, 7, kPage, 1'000'000 + 21003, miss);
        CHECK(h.kind == fs::CacheClaimKind::Hit);
        CHECK(h.entry == 0);
        CHECK(!fs::cache_claim_charged(h));
        CHECK(t.counters().cache_hits == 1);
        CHECK(t.counters().requests == 1);
        // In flight: a claim before the fill's ready time waits for what is left.
        const auto m2 = fs::cache_claim(ops, t.table, 0, 9, kPage, 5'000'000, miss);
        CHECK(m2.kind == fs::CacheClaimKind::Miss);
        const auto f = fs::cache_claim(ops, t.table, 0, 9, kPage, 5'000'000 + 3, miss);
        CHECK(f.kind == fs::CacheClaimKind::InflightHit);
        CHECK(f.entry == fl::entry(21000));
        CHECK(!fs::cache_claim_charged(f));
        CHECK(t.counters().cache_inflight_hits == 1);
        CHECK(t.counters().cache_misses == 2);
    }
    // Daisy chain: bytes on a link shared with native I/O are counted.
    {
        Table t(4, 4, true, true, true);
        (void)fs::cache_claim(ops, t.table, 0, 1, kPage, 10, miss);
        CHECK(t.counters().shared_native_bytes == kPage);
    }
    // Capacity: one set of one way; a second page evicts the first, which
    // then misses again (CLOCK of the reference tag array).
    {
        Table t(1, 1);
        CHECK(fs::cache_claim(ops, t.table, 0, 1, kPage, 100, miss).kind == fs::CacheClaimKind::Miss);
        const auto b = fs::cache_claim(ops, t.table, 0, 2, kPage, 100'000, miss);
        CHECK(b.kind == fs::CacheClaimKind::Miss);
        CHECK(b.evicted);
        CHECK(t.counters().cache_evictions == 1);
        CHECK(fs::cache_claim(ops, t.table, 0, 1, kPage, 200'000, miss).kind == fs::CacheClaimKind::Miss);
        CHECK(t.counters().cache_misses == 3);
    }
    // Same key as the reference: a page the reference's prefetch filled is a
    // hit for a settle claim.
    {
        Table t(64, 16);
        const auto p = arch::arch_prefetch_page(ops, t.table, 0, 42, kPage, 0, 1);
        CHECK(p.valid && p.issued);
        const auto c = fs::cache_claim(ops, t.table, 0, 42, kPage, p.ready_ns + 1, miss);
        CHECK(c.kind == fs::CacheClaimKind::Hit);
        CHECK(c.entry == 0);
        // and a settle fill is a hit for the reference's demand access
        (void)fs::cache_claim(ops, t.table, 0, 43, kPage, 1000, miss);
        const auto r = arch::charge_access(ops, t.table, 0, 43, kPage, 0, 1'000'000, 1);
        CHECK(r.valid && r.cache == arch::CacheOutcome::Hit && !r.charged);
    }
    // A pool the cache does not front (or no cache): every claim is charged
    // with the miss entry; no cache counters move.
    {
        Table t(4, 4, false);
        const auto c = fs::cache_claim(ops, t.table, 0, 3, kPage, 10, miss);
        CHECK(c.kind == fs::CacheClaimKind::Uncached);
        CHECK(c.entry == miss);
        CHECK(fs::cache_claim_charged(c));
        CHECK(t.counters().cache_misses == 0 && t.counters().cache_hits == 0);
    }
    // Invalid pool index: failed, charged as a miss (never silently free).
    {
        Table t(4, 4);
        const auto c = fs::cache_claim(ops, t.table, 5, 3, kPage, 10, miss);
        CHECK(c.kind == fs::CacheClaimKind::Failed);
        CHECK(c.entry == miss);
        CHECK(fs::cache_claim_charged(c));
    }
    // A filled hit sets the way's reference bit (CLOCK second chance), as
    // the reference's locked lookup does.
    {
        Table t(1, 4);
        (void)fs::cache_claim(ops, t.table, 0, 5, kPage, 10, miss);
        t.sets[0].clock &= arch::kSequenceMask;
        const auto h = fs::cache_claim(ops, t.table, 0, 5, kPage, 1'000'000, miss);
        CHECK(h.kind == fs::CacheClaimKind::Hit);
        CHECK(static_cast<std::uint32_t>(t.sets[0].clock) == 1U);
        CHECK(t.sets[0].lock == 0);
    }
    // count = false: the same outcomes, no counter moves (the device adds
    // the counts of a warp's claims at once).
    {
        Table t(4, 4, true, true, true);
        const auto c = fs::cache_claim(ops, t.table, 0, 3, kPage, 10, miss, false);
        CHECK(c.kind == fs::CacheClaimKind::Miss && c.entry == miss);
        const auto h = fs::cache_claim(ops, t.table, 0, 3, kPage, 1'000'000, miss, false);
        CHECK(h.kind == fs::CacheClaimKind::Hit && h.entry == 0);
        const auto& k = t.counters();
        CHECK(k.requests == 0 && k.bytes == 0 && k.cache_misses == 0 && k.cache_hits == 0 &&
              k.link_bytes == 0 && k.shared_native_bytes == 0 && k.service_ns == 0);
    }
    // A thread whose page another warp claimed in this launch only looks
    // (the reference counts such a touch as a filter repeat, not a cache
    // access): filled -> nothing to add, in flight -> the time left, not
    // yet installed -> the miss entry (the claimer is filling it). It
    // never installs, never takes the set lock and moves no counter.
    {
        Table t(4, 4);
        const auto absent = fs::cache_claim(ops, t.table, 0, 8, kPage, 10, miss, true, true);
        CHECK(absent.kind == fs::CacheClaimKind::InflightHit && absent.entry == miss);
        CHECK(t.counters().cache_misses == 0 && t.counters().requests == 0);
        (void)fs::cache_claim(ops, t.table, 0, 8, kPage, 1000, miss);
        const auto before = t.counters();
        const auto in = fs::cache_claim(ops, t.table, 0, 8, kPage, 1010, miss, true, true);
        CHECK(in.kind == fs::CacheClaimKind::InflightHit && in.entry == fl::entry(20993));
        const auto done = fs::cache_claim(ops, t.table, 0, 8, kPage, 1'000'000, miss, true, true);
        CHECK(done.kind == fs::CacheClaimKind::Hit && done.entry == 0);
        CHECK(t.counters().cache_hits == before.cache_hits &&
              t.counters().cache_inflight_hits == before.cache_inflight_hits);
        CHECK(!fs::cache_claim_charged(absent) && !fs::cache_claim_charged(in));
    }
    // The settle path's locked lookup (fast_settle::cache_tag_access, which
    // reads a set's ways in one pass) behaves as the reference's
    // arch::tag_access: same outcome, ready time and eviction for a random
    // sequence of claims, and the same tag array afterwards.
    {
        for (const std::uint32_t ways : {1U, 4U, 16U, 32U}) {
            Table ref(8, ways), mine(8, ways);
            std::uint64_t seed = 12345 + ways, now = 1000;
            for (int i = 0; i < 20000; ++i) {
                seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
                const std::uint64_t key = 1 + (seed >> 33) % (8 * ways * 3);
                now += (seed >> 20) % 4000;
                const std::uint64_t ready = now + 1 + (seed >> 40) % 30000;
                struct F {
                    std::uint64_t r;
                    arch::FillResult operator()() const { return {r, true}; }
                };
                const auto a = arch::tag_access(ops, ref.table.cache, key, 0, now, F{ready});
                const auto b = fs::cache_tag_access(ops, mine.table.cache, key, now, F{ready});
                CHECK(a.outcome == b.outcome);
                CHECK(a.ready_ns == b.ready_ns);
                CHECK(a.evicted == b.evicted && a.evicted_tag == b.evicted_tag);
            }
            for (std::size_t e = 0; e < ref.entries.size(); ++e) {
                CHECK(ref.entries[e].tag == mine.entries[e].tag);
                CHECK(ref.entries[e].ready_ns == mine.entries[e].ready_ns);
            }
            for (std::size_t s2 = 0; s2 < ref.sets.size(); ++s2) {
                CHECK(ref.sets[s2].hand == mine.sets[s2].hand);
                CHECK(ref.sets[s2].clock == mine.sets[s2].clock);
                CHECK(mine.sets[s2].lock == 0);
            }
        }
    }
    // The settle step credits the kernel's own run against the transfer;
    // the time its warps spent in cache claims is instrumentation, not
    // native work: elapsed minus (longest per-warp claim time x waves),
    // never below 0.
    CHECK(fs::elapsed_without_claims(1'000'000, 0, 1) == 1'000'000);
    CHECK(fs::elapsed_without_claims(1'000'000, 300'000, 1) == 700'000);
    CHECK(fs::elapsed_without_claims(1'000'000, 300'000, 3) == 100'000);
    CHECK(fs::elapsed_without_claims(1'000'000, 600'000, 2) == 0);
    CHECK(fs::elapsed_without_claims(0, 5, 1) == 0);
    // A launch's claim time: a grid of one wave keeps the slot's value (the
    // longest warp); a grid of several waves sums each wave's longest warp
    // (waves from kWaveBuckets on share the last bucket).
    {
        const std::uint64_t b[fs::kWaveBuckets] = {100, 0, 50, 7};
        const auto get = [&](std::uint32_t i) { return b[i]; };
        CHECK(fs::launch_claim_ns(300, get, 1, true) == 300);
        CHECK(fs::launch_claim_ns(0, get, 3, false) == 150);
        CHECK(fs::launch_claim_ns(0, get, 4, false) == 157);
        CHECK(fs::launch_claim_ns(0, get, 1000, false) == 157);
        CHECK(fs::claim_bucket(0) == 0 && fs::claim_bucket(5) == 5 &&
              fs::claim_bucket(fs::kWaveBuckets + 9) == fs::kWaveBuckets - 1);
    }
    std::puts("fast_settle_cache: all checks passed");
    return 0;
}
