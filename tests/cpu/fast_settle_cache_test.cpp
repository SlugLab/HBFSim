// FAST settle for pools behind the HBM cache: the page directory
// (include/hbfsim/arch_pool.hpp) and the claims that use it
// (include/hbfsim/fast_settle_cache.hpp). The directory answers a hit with one
// word and installs without a lock; its hits, misses and victims must be those
// of the locked CLOCK tag array, and no interleaving of threads may lose or
// invent a page.
#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_latency.hpp>
#include <hbfsim/fast_settle.hpp>
#include <hbfsim/fast_settle_cache.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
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

// Every operation is atomic, so one type serves the sequential and the
// threaded tests.
struct Ops {
    using Word = std::atomic_ref<std::uint64_t>;
    static constexpr auto relaxed = std::memory_order_relaxed;
    std::uint64_t load64(const std::uint64_t* p) const
    {
        return std::atomic_ref<const std::uint64_t>(*p).load(relaxed);
    }
    void store64(std::uint64_t* p, std::uint64_t v) const { Word(*p).store(v, relaxed); }
    bool cas64(std::uint64_t* p, std::uint64_t& expected, std::uint64_t desired) const
    {
        return Word(*p).compare_exchange_weak(expected, desired, relaxed, relaxed);
    }
    void add64(std::uint64_t* p, std::uint64_t v) const { Word(*p).fetch_add(v, relaxed); }
    std::uint64_t fetch_add64(std::uint64_t* p, std::uint64_t v) const { return Word(*p).fetch_add(v, relaxed); }
    void fetch_max64(std::uint64_t* p, std::uint64_t v) const
    {
        auto seen = load64(p);
        while (seen < v && !cas64(p, seen, v)) {}
    }
    std::uint64_t fetch_or64(std::uint64_t* p, std::uint64_t v) const { return Word(*p).fetch_or(v, relaxed); }
    std::uint64_t exchange64(std::uint64_t* p, std::uint64_t v) const { return Word(*p).exchange(v, relaxed); }
    void or64(std::uint64_t* p, std::uint64_t v) const { Word(*p).fetch_or(v, relaxed); }
    void and64(std::uint64_t* p, std::uint64_t v) const { Word(*p).fetch_and(v, relaxed); }
    std::uint32_t load32(const std::uint32_t* p) const { return *p; }
    void store32(std::uint32_t* p, std::uint32_t v) const { *p = v; }
    void lock(std::uint32_t* p) const { CHECK(*p == 0); *p = 1; }
    void unlock(std::uint32_t* p) const { *p = 0; }
};

constexpr std::uint32_t kPage = 4096;
constexpr std::uint64_t kHull = 0x7f0000000000ULL;

// A one-pool table with an HBM cache of sets x ways pages and a directory of
// 'pages' pages whose logical numbers start at 'logical'.
struct Table {
    arch::ArchPoolTable table{};
    std::vector<arch::TagSet> sets;
    std::vector<arch::TagEntry> entries;
    std::vector<std::uint64_t> words;
    Table(std::uint32_t set_count, std::uint32_t ways, std::uint64_t pages, bool link = false,
          std::uint64_t logical = 0)
        : sets(set_count), entries(std::size_t{set_count} * ways)
    {
        table.magic = arch::kTableMagic;
        table.version = arch::kTableVersion;
        table.pool_count = 1;
        table.flags = arch::kTableFilterEnabled | arch::kTableCacheEnabled;
        auto& p = table.pools[0];
        p.read_latency_ns = 20000;
        p.program_latency_ns = 100000;
        p.bandwidth_bytes_per_s = 1'536'000'000'000ULL;
        p.stacks = 1;
        p.page_bytes = kPage;
        p.flags = arch::kPoolPresent | arch::kPoolHbmCached;
        if (link) {
            p.flags |= arch::kPoolHasLink;
            p.link_rtt_ns = 1000;
            p.link_bandwidth_bytes_per_s = 128'000'000'000ULL;
        }
        table.cache.sets_address = reinterpret_cast<std::uintptr_t>(sets.data());
        table.cache.entries_address = reinterpret_cast<std::uintptr_t>(entries.data());
        table.cache.sets = set_count;
        table.cache.ways = ways;
        table.cache.policy = 0;  // clock
        table.cache.page_bytes = kPage;
        if (pages != 0) {
            words = fs::directory_image({0, pages, logical}, 1);
            table.directory = {reinterpret_cast<std::uintptr_t>(words.data()), kHull, pages, 12, 0};
        }
    }
    const arch::PoolCounters& counters() const { return table.counters[0]; }
    fs::CacheClaim claim(std::uint64_t page, std::uint64_t now, std::uint64_t entry, bool lookup = false)
    {
        Ops ops;
        return fs::directory_claim(ops, table.cache, words.data(), page, ops.load64(&words[page]), now,
                                   entry, lookup);
    }
};

// Tags and words describe the same set of pages: every tag's word is
// installed and names the tag's way, and no other word is installed.
std::size_t resident_pages(const Table& t)
{
    std::size_t tags = 0;
    for (std::size_t e = 0; e < t.entries.size(); ++e) {
        const auto tag = t.entries[e].tag;
        if (tag == 0) continue;
        ++tags;
        const auto index = arch::tag_index(tag);
        CHECK(index < t.words.size());
        const auto word = t.words[index];
        CHECK((word & arch::kDirectoryInstalled) != 0);
        CHECK(arch::directory_way(word) == e % t.table.cache.ways);
        CHECK(arch::tag_page(tag) == arch::directory_page(word));
        CHECK(arch::cache_set(t.table.cache, arch::tag_page(tag) + 1) == e / t.table.cache.ways);
    }
    std::size_t installed = 0;
    for (const auto word : t.words) installed += (word & arch::kDirectoryInstalled) != 0;
    CHECK(installed == tags);
    return tags;
}

struct Rng {
    std::uint64_t state;
    std::uint64_t operator()()
    {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state >> 33;
    }
};

void word_and_tag_fields_round_trip()
{
    const std::uint64_t page = arch::kDirectoryPageMask - 2, index = (1ULL << 28) - 1;
    const auto word = arch::directory_word(page, 15);
    CHECK(arch::directory_page(word) == page && arch::directory_stack(word) == 15);
    CHECK((word & arch::kDirectoryResidentBits) == 0);
    const auto held = word | arch::kDirectoryResidentBits;
    CHECK(arch::directory_page(held) == page && arch::directory_way(held) == 31 &&
          arch::directory_stack(held) == 15);
    const auto tag = arch::directory_tag(page, index);
    CHECK(tag != 0 && arch::tag_page(tag) == page && arch::tag_index(tag) == index);
    CHECK(arch::tag_index(5) == arch::kNoDirectoryPage);  // a tag without a word
    const arch::PageDirectoryDesc d{8, kHull, 4, 12, 0};
    CHECK(arch::directory_index(d, kHull + 3 * kPage + 5) == 3);
    CHECK(arch::directory_index(d, kHull + 4 * kPage) == arch::kNoDirectoryPage);
    CHECK(arch::directory_index(d, kHull - 1) == arch::kNoDirectoryPage);
}

// A random sequence of accesses has the same outcomes and victims with the
// directory and with the locked tag array.
void directory_matches_the_locked_clock()
{
    for (const std::uint32_t ways : {1U, 2U, 7U, 16U, 32U}) {
        const std::uint64_t pages = 8 * ways * 3;
        Table locked(8, ways, 0), mine(8, ways, pages);
        Ops ops;
        Rng rng{12345 + ways};
        std::size_t hits = 0, evictions = 0;
        for (int i = 0; i < 20000; ++i) {
            const auto page = rng() % pages;
            const auto fill = [] { return arch::FillResult{1, true}; };  // complete at once
            const auto a = arch::tag_access(ops, locked.table.cache, page + 1, 0, 100, fill);
            const auto b = arch::directory_access(ops, mine.table.cache, mine.words.data(), page,
                                                  mine.words[page], 100, i % 2 != 0, fill);
            CHECK(a.outcome == b.outcome && a.evicted == b.evicted);
            if (a.evicted) {
                CHECK((mine.words[a.evicted_tag - 1] & arch::kDirectoryResidentBits) == 0);
                ++evictions;
            }
            hits += a.outcome == arch::TagOutcome::Hit;
        }
        CHECK(hits > 1000 && evictions > 1000);
        CHECK(resident_pages(mine) == 8 * ways);
        for (std::size_t e = 0; e < mine.entries.size(); ++e) {
            CHECK(arch::tag_page(mine.entries[e].tag) + 1 == locked.entries[e].tag);
        }
    }
}

void claims_charge_misses_hits_and_fills_in_flight()
{
    const auto miss = fl::entry(21003);
    Table t(4, 4, 64, true);
    const auto first = t.claim(7, 1'000'000, miss);
    CHECK(first.kind == fs::CacheClaimKind::Miss && first.entry == miss && !first.evicted);
    CHECK(fs::cache_claim_charged(first));
    // The launch waits for its own misses: later launches find the fill
    // complete, and the plain-hit bits let the inline code skip the call.
    CHECK((t.words[7] & arch::kDirectoryQuietHit) == arch::kDirectoryQuietHit);
    const auto hit = t.claim(7, 1'000'001, miss);
    CHECK(hit.kind == fs::CacheClaimKind::Hit && hit.entry == 0 && !fs::cache_claim_charged(hit));

    // A prefetched page is in flight until its own ready time.
    Ops ops;
    const auto address = kHull + 9 * kPage;
    const auto p = arch::arch_prefetch_page(ops, t.table, 0, 9, kPage, 5'000'000, 1, address);
    CHECK(p.valid && p.issued && p.ready_ns == 5'000'000 + 20'000 + 32 + 1000);
    CHECK((t.words[9] & arch::kDirectoryFilled) == 0);
    const auto waits = t.claim(9, 5'000'032, miss);
    CHECK(waits.kind == fs::CacheClaimKind::InflightHit && waits.entry == fl::entry(21000));
    CHECK(!fs::cache_claim_charged(waits));
    CHECK(!arch::arch_prefetch_page(ops, t.table, 0, 9, kPage, 5'000'100, 1, address).issued);
    const auto done = t.claim(9, p.ready_ns, miss);
    CHECK(done.kind == fs::CacheClaimKind::Hit && done.entry == 0);
    CHECK((t.words[9] & arch::kDirectoryFilled) != 0);
    CHECK(t.counters().prefetch_requests == 1 && t.counters().prefetch_already_present == 1);

    // Looking only: nothing is installed; a page its claimer is still
    // installing costs the miss entry.
    const auto before = t.words;
    CHECK(t.claim(20, 10, miss, true).kind == fs::CacheClaimKind::InflightHit);
    CHECK(t.claim(20, 10, miss, true).entry == miss);
    CHECK(t.claim(7, 10, miss, true).kind == fs::CacheClaimKind::Hit);
    CHECK(t.words == before);
    CHECK(resident_pages(t) == 2);
}

// The per-access path and the prefetch path use the same directory.
void per_access_path_shares_the_directory()
{
    Table t(4, 4, 64);
    Ops ops;
    const auto at = [](std::uint64_t page) { return kHull + page * kPage; };
    (void)t.claim(3, 1000, fl::entry(20003));
    const auto hit = arch::charge_access(ops, t.table, 0, 3, kPage, 0, 2000, 1, at(3));
    CHECK(hit.valid && hit.cache == arch::CacheOutcome::Hit && !hit.charged);
    const auto miss = arch::charge_access(ops, t.table, 0, 4, kPage, 0, 2000, 1, at(4));
    CHECK(miss.cache == arch::CacheOutcome::Miss && miss.ready_ns == 2000 + 20'003);
    CHECK(arch::charge_access(ops, t.table, 0, 4, kPage, 0, 2001, 1, at(4)).cache ==
          arch::CacheOutcome::InflightHit);
    // Outside the hull: refused, never silently free.
    CHECK(!arch::charge_access(ops, t.table, 0, 99, kPage, 0, 2000, 1, at(99)).valid);
}

// CLOCK's second chance: the hand clears the reference bits it passes, in the
// set and in the words, and a hit sets them again.
void the_hand_and_the_words_agree()
{
    Table t(1, 4, 16);
    const auto miss = fl::entry(20003);
    for (std::uint64_t page = 0; page < 4; ++page) (void)t.claim(page, 0, miss);
    CHECK(t.claim(4, 0, miss).evicted);  // a full sweep, page 0 leaves
    CHECK((t.words[0] & arch::kDirectoryResidentBits) == 0);
    for (std::uint64_t page = 1; page < 4; ++page) {
        CHECK((t.words[page] & arch::kDirectoryReferenced) == 0);
        CHECK((t.words[page] & arch::kDirectoryFilled) != 0);
    }
    CHECK(t.claim(1, 0, miss).kind == fs::CacheClaimKind::Hit);
    CHECK((t.words[1] & arch::kDirectoryQuietHit) == arch::kDirectoryQuietHit);
    (void)t.claim(5, 0, miss);  // passes page 1, takes page 2
    CHECK((t.words[1] & arch::kDirectoryInstalled) != 0);
    CHECK((t.words[2] & arch::kDirectoryInstalled) == 0);
    CHECK(resident_pages(t) == 4);
}

// Threads claim, hit and prefetch pages of a few small sets at once. Every
// access is one hit or one miss, every miss makes one request, and at the end
// tags and words describe the same pages: no page is lost, none is resident
// without a way, none has two ways.
void concurrent_claims_lose_nothing()
{
    constexpr int kThreads = 8, kAccesses = 40000;
    constexpr std::uint64_t kPages = 96;
    for (const std::uint32_t sets : {1U, 4U}) {
        Table t(sets, 4, kPages);
        std::atomic<std::uint64_t> hits{0}, misses{0}, issued{0}, present{0}, evicted{0};
        std::vector<std::thread> threads;
        for (int id = 0; id < kThreads; ++id) {
            threads.emplace_back([&, id] {
                Ops ops;
                Rng rng{77u + static_cast<std::uint64_t>(id)};
                for (int i = 0; i < kAccesses; ++i) {
                    const auto page = rng() % kPages;
                    if (rng() % 4 == 0) {
                        const auto p = arch::arch_prefetch_page(ops, t.table, 0, page, kPage, i, 1,
                                                                kHull + page * kPage);
                        CHECK(p.valid);
                        ++(p.issued ? issued : present);
                        continue;
                    }
                    const auto c = t.claim(page, i, fl::entry(20003));
                    CHECK(c.kind != fs::CacheClaimKind::Failed && c.kind != fs::CacheClaimKind::Uncached);
                    ++(c.kind == fs::CacheClaimKind::Miss ? misses : hits);
                    evicted += c.evicted;
                }
            });
        }
        for (auto& thread : threads) thread.join();
        CHECK(hits + misses + issued + present == std::uint64_t{kThreads} * kAccesses);
        CHECK(hits > 1000 && misses > 1000 && issued > 1000);
        const auto resident = resident_pages(t);
        CHECK(resident == t.entries.size());
        // Every install either filled an empty way or evicted one page.
        CHECK(misses + issued == evicted + t.counters().cache_evictions + resident);
        CHECK(t.counters().prefetch_requests == issued);
    }
}

// Registering ranges anew moves pages to other words; the cache keeps them.
void the_cache_survives_a_new_directory()
{
    Table t(8, 4, 64);
    const auto miss = fl::entry(20003);
    for (std::uint64_t page = 0; page < 20; ++page) (void)t.claim(page, 0, miss);
    std::vector<std::uint64_t> held;
    for (std::uint64_t page = 0; page < 64; ++page)
        if (t.words[page] & arch::kDirectoryInstalled) held.push_back(page);
    // New hull: logical pages 8..63 now start at word 100, 0..3 at word 40;
    // 4..7 are no longer registered.
    const std::vector<fs::DirectorySpan> spans = {{40, 4, 0}, {100, 56, 8}};
    std::vector<std::vector<std::uint64_t>> images;
    for (const auto& s : spans) images.push_back(fs::directory_image(s, 1));
    fs::rebind_directory(t.table.cache, t.entries, spans, images);
    t.words.assign(160, 0);
    for (std::size_t i = 0; i < spans.size(); ++i)
        std::copy(images[i].begin(), images[i].end(), t.words.begin() + spans[i].first);
    t.table.directory = {reinterpret_cast<std::uintptr_t>(t.words.data()), kHull, 160, 12, 0};
    for (const auto page : held) {
        if (page >= 4 && page < 8) continue;
        const auto index = page < 4 ? 40 + page : 92 + page;
        CHECK(t.claim(index, 1'000'000, miss).kind == fs::CacheClaimKind::Hit);
    }
    // Pages without a word keep their ways until they are evicted.
    for (std::uint64_t page = 20; page < 64; ++page) (void)t.claim(92 + page, 1'000'000, miss);
    CHECK(resident_pages(t) == t.entries.size());
}

void settle_credit_leaves_out_the_claims()
{
    CHECK(fs::elapsed_without_claims(1'000'000, 0, 1) == 1'000'000);
    CHECK(fs::elapsed_without_claims(1'000'000, 300'000, 1) == 700'000);
    CHECK(fs::elapsed_without_claims(1'000'000, 300'000, 3) == 100'000);
    CHECK(fs::elapsed_without_claims(1'000'000, 600'000, 2) == 0);
    CHECK(fs::elapsed_without_claims(0, 5, 1) == 0);
    // A launch's claim time: a grid of one wave keeps the slot's value (the
    // longest warp); a grid of several waves sums each wave's longest warp
    // (waves from kWaveBuckets on share the last bucket).
    const std::uint64_t b[fs::kWaveBuckets] = {100, 0, 50, 7};
    const auto get = [&](std::uint32_t i) { return b[i]; };
    CHECK(fs::launch_claim_ns(300, get, 1, true) == 300);
    CHECK(fs::launch_claim_ns(0, get, 3, false) == 150);
    CHECK(fs::launch_claim_ns(0, get, 4, false) == 157);
    CHECK(fs::launch_claim_ns(0, get, 1000, false) == 157);
    CHECK(fs::claim_bucket(0) == 0 && fs::claim_bucket(5) == 5 &&
          fs::claim_bucket(fs::kWaveBuckets + 9) == fs::kWaveBuckets - 1);
}

// The settle step accounts a launch's misses as the per-access path accounts
// each demand fill.
void launch_misses_fill_the_pool_counters()
{
    Table t(4, 4, 16, true);
    fs::account_cache_misses(Ops{}, t.table, 0, 3);
    const auto& c = t.counters();
    CHECK(c.requests == 3 && c.demand_requests == 3 && c.cache_misses == 3);
    CHECK(c.bytes == 3 * kPage && c.link_bytes == 3 * kPage && c.shared_native_bytes == 0);
    CHECK(c.service_ns == 3 * arch::pool_service(t.table.pools[0], kPage, 0).service_ns);
}

// A module runs only on a pool whose claim it was built with.
void modules_fit_their_pools()
{
    const auto cached = fs::descriptor_cache_word(true, 0);
    CHECK(fs::module_fits_pool(0, 0, 0) && !fs::module_fits_pool(0, cached, 0) &&
          !fs::module_fits_pool(0, 0, 1));
    CHECK(fs::module_fits_pool(fs::kCacheEnterFlag, cached, 0) &&
          fs::module_fits_pool(fs::kCacheEnterFlag, cached, 1) &&
          fs::module_fits_pool(fs::kCacheEnterFlag, 0, 0) &&
          !fs::module_fits_pool(fs::kCacheEnterFlag, 0, 1));
    CHECK(fs::module_fits_pool(fs::kStripedEnterFlag, 0, 1) &&
          !fs::module_fits_pool(fs::kStripedEnterFlag, cached, 1));
}

}  // namespace

int main()
{
    modules_fit_their_pools();
    word_and_tag_fields_round_trip();
    directory_matches_the_locked_clock();
    claims_charge_misses_hits_and_fills_in_flight();
    per_access_path_shares_the_directory();
    the_hand_and_the_words_agree();
    concurrent_claims_lose_nothing();
    the_cache_survives_a_new_directory();
    settle_credit_leaves_out_the_claims();
    launch_misses_fill_the_pool_counters();
    std::puts("fast_settle_cache: all checks passed");
    return 0;
}
