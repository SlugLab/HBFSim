// GPU check of FAST settle for a pool behind the HBM cache
// (include/hbfsim/fast_settle_cache.hpp): a settle module built with the
// cache claim runs against a hand-built control region whose architecture
// pool table has an HBM cache. A page claimed in a launch is looked up in the
// cache tag array the per-access (reference) path uses: the first launch
// misses every page and is charged as a pool without a cache; a repeat launch
// hits every page and is charged nothing; a cache smaller than the pages a
// launch reads keeps missing (evictions); a linked pool adds its round trip
// and link transfer; a page filled in the tag array beforehand (as the
// reference's prefetch does) is a hit; a module without the cache claim
// traps on a cached pool.
// Run: flock <lock> <build>/tests/gpu/settle_cache_live_test [--json FILE]
// Exit 0 pass, 1 fail, 77 no CUDA device.
#include "transform.hpp"
#include "../../src/cuda_runtime/device/hbf_device.cuh"

#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_settle.hpp>
#include <hbfsim/fast_settle_cache.hpp>

#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "settle_live_fixture.hpp"

namespace {

using namespace settle_live;
namespace fs = hbfsim::fast_settle;
namespace arch = hbfsim::arch;

int failures = 0;
std::ostringstream json;
bool first_json = true;

void expect(bool ok, const std::string& what)
{
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

void record(const std::string& name, const Launch& l, const arch::PoolCounters& c)
{
    std::printf("%-28s pages %6llu delay %9.4f ms gpu %8.4f ms hits %llu misses %llu inflight %llu evictions %llu\n",
                name.c_str(), static_cast<unsigned long long>(l.record.pages), l.record.delay_ns / 1e6,
                l.gpu_ms, static_cast<unsigned long long>(c.cache_hits),
                static_cast<unsigned long long>(c.cache_misses),
                static_cast<unsigned long long>(c.cache_inflight_hits),
                static_cast<unsigned long long>(c.cache_evictions));
    std::fflush(stdout);
    json << (first_json ? "" : ",") << "\n {\"case\":\"" << name << "\",\"pages\":" << l.record.pages
         << ",\"delay_ns\":" << l.record.delay_ns << ",\"gpu_ms\":" << l.gpu_ms
         << ",\"cache_hits\":" << c.cache_hits << ",\"cache_misses\":" << c.cache_misses
         << ",\"cache_evictions\":" << c.cache_evictions << "}";
    first_json = false;
}

// Tags and directory words describe the same pages after any interleaving of
// installs: every tag's word is installed and names its way, and no word is
// installed without a tag. Returns the resident pages, or -1.
long long consistent_pages(const Fixture::CacheState& s, std::uint32_t ways)
{
    long long tags = 0, installed = 0;
    for (std::size_t e = 0; e < s.entries.size(); ++e) {
        const auto tag = s.entries[e].tag;
        if (tag == 0) continue;
        ++tags;
        const auto index = arch::tag_index(tag);
        if (index >= s.words.size()) return -1;
        const auto word = s.words[index];
        if ((word & arch::kDirectoryInstalled) == 0 || arch::directory_way(word) != e % ways ||
            arch::directory_page(word) != arch::tag_page(tag)) return -1;
    }
    for (const auto word : s.words) installed += (word & arch::kDirectoryInstalled) != 0;
    return tags == installed ? tags : -1;
}

constexpr std::uint32_t kBlocks = 64, kThreads = 256;  // 512 warps
constexpr std::uint64_t kPages = 512;                    // k = 1: warp w reads page w
const Pool kPool{20'000, 1'536'000'000'000ULL};

// The no-cache rule for this launch (a3-like pool): what a cold launch must
// be charged. delay_cold_ns: the settled delay of the same module and case on
// a pool without a cache, measured in the same process.
struct Run {
    Launch cold, warm;
    arch::PoolCounters after_cold{}, after_warm{};
};

Run cold_warm(Fixture& f, const Pool& pool, const std::string& tag, RunMode mode = RunMode::Apply)
{
    unsigned k = 1;
    std::vector<void*> args{&f.data, &k, &f.out};
    (void)f.configure(pool, mode == RunMode::Zero, fs::Mode::Apply, {{0, kDataPages}});
    Run r{};
    r.cold = f.launch(mode, "settle_chain", kBlocks, kThreads, args);
    r.after_cold = f.pool_counters();
    record(tag + "/cold", r.cold, r.after_cold);
    r.warm = f.launch(RunMode::Apply, "settle_chain", kBlocks, kThreads, args);
    r.after_warm = f.pool_counters();
    record(tag + "/warm", r.warm, r.after_warm);
    return r;
}

// Equal pools cost equal time, whatever the placement is called: the same
// total bandwidth in one stack or in eight (the claims then count pages per
// stack), and the pool behind an equally fast link with nothing cached (the
// daisy chain's first launch).
void check_equal_pools(const std::string& ptx, bool slack)
{
    const std::string m = slack ? "slack" : "settle";
    for (const unsigned k : {1U, 8U}) {
        const auto delay = [&](bool cached, std::uint32_t stacks) {
            Fixture f(ptx, slack, slack, {}, false, false, cached, stacks > 1);
            Pool pool = kPool;
            pool.interleaved_stacks = stacks;
            if (cached) {
                f.cache_sets = 1024;
                f.cache_ways = 16;
                pool.link_bandwidth = pool.bandwidth;
                pool.link_shared = true;
            }
            unsigned chain = k;
            std::vector<void*> args{&f.data, &chain, &f.out};
            std::vector<std::uint64_t> values;
            for (int i = 0; i < 9; ++i) {
                (void)f.configure(pool, false, fs::Mode::Apply, {{0, kDataPages}});
                const auto l = f.launch(RunMode::Apply, "settle_chain", kBlocks, kThreads, args);
                expect(l.record.pages == kPages * k, m + "/equal: pages");
                values.push_back(l.record.delay_ns);
            }
            std::sort(values.begin(), values.end());
            return static_cast<double>(values[4]);
        };
        const double one = delay(false, 1), eight = delay(false, 8), chain = delay(true, 1);
        std::printf("%s/equal k=%u: one stack %.0f ns, eight stacks %.0f ns, daisy chain %.0f ns\n",
                    m.c_str(), k, one, eight, chain);
        expect(std::fabs(eight - one) <= one / 50, m + "/equal: eight stacks cost what one costs (2 %)");
        expect(std::fabs(chain - one) <= one / 20, m + "/equal: a cold daisy chain costs what the pool costs (5 %)");
    }
}

std::uint64_t reference_delay(const std::string& ptx, bool slack, const Pool& pool)
{
    // Use the identical transformed module on both pools. A module built
    // without the cache call issues ordinary loads earlier, changing the
    // measured issue-to-use interval even when every access is a miss.
    Fixture f(ptx, slack, slack, {}, false, false, true);
    unsigned k = 1;
    std::vector<void*> args{&f.data, &k, &f.out};
    (void)f.configure(pool, false, fs::Mode::Apply, {{0, kDataPages}});
    const auto l = f.launch(RunMode::Apply, "settle_chain", kBlocks, kThreads, args);
    expect(l.record.pages == kPages, "uncached control must charge every page");
    return l.record.delay_ns;
}

void check_mode(const std::string& ptx, bool slack)
{
    const std::string m = slack ? "slack" : "settle";
    const auto native = [&] {
        Fixture n(ptx);
        unsigned k = 1;
        std::vector<void*> args{&n.data, &k, &n.out};
        (void)n.configure(kPool, false, fs::Mode::Apply, {{0, kDataPages}});
        return n.launch(RunMode::Native, "settle_chain", kBlocks, kThreads, args).out;
    }();
    // Reference: the same module kind on a pool without a cache.
    const auto ref = reference_delay(ptx, slack, kPool);
    std::printf("%s: no-cache delay %.4f ms\n", m.c_str(), ref / 1e6);
    {
        Fixture f(ptx, slack, slack, {}, false, false, true);
        f.cache_sets = 1024;
        f.cache_ways = 16;
        const auto r = cold_warm(f, kPool, m + "/big");
        expect(r.cold.out == native && r.warm.out == native, m + "/big: output equals native");
        expect(r.cold.record.pages == kPages, m + "/big: cold launch claims every page as a request");
        expect(r.after_cold.cache_misses == kPages && r.after_cold.cache_hits == 0,
               m + "/big: cold launch misses every page");
        expect(r.after_cold.requests == kPages && r.after_cold.bytes == kPages * kPage,
               m + "/big: one pool request per miss");
        expect(std::llabs(static_cast<long long>(r.cold.record.delay_ns) - static_cast<long long>(ref)) <=
                   static_cast<long long>(ref / 50 + 64),
               m + "/big: cold delay equals the no-cache delay (2 %)");
        expect(r.warm.record.pages == 0, m + "/big: warm launch makes no request");
        expect(r.warm.record.delay_ns == 0, m + "/big: warm launch is charged nothing");
        expect(r.after_warm.cache_hits - r.after_cold.cache_hits == kPages,
               m + "/big: warm launch hits every page");
        expect(r.after_warm.requests == kPages, m + "/big: hits add no request");
    }
    {
        // 16-page cache, 512 pages per launch: the repeat launch still misses
        // (at least the pages that cannot be resident) and evicts.
        Fixture f(ptx, slack, slack, {}, false, false, true);
        f.cache_sets = 4;
        f.cache_ways = 4;
        const auto r = cold_warm(f, kPool, m + "/thrash");
        expect(r.warm.record.pages >= kPages - 16, m + "/thrash: repeat launch misses");
        expect(r.after_warm.cache_evictions > 0, m + "/thrash: evictions counted");
        expect(r.warm.record.delay_ns > ref / 2, m + "/thrash: repeat launch is charged");
        expect(r.warm.out == native, m + "/thrash: output equals native");
        expect(r.after_warm.cache_hits + r.after_warm.cache_misses + r.after_warm.cache_inflight_hits ==
                   2 * kPages, m + "/thrash: every claim is one hit or one miss");
        expect(consistent_pages(f.cache_state(), f.cache_ways) == 16,
               m + "/thrash: tags and directory hold the same 16 pages");
        expect(r.after_warm.cache_evictions + 16 == r.after_warm.cache_misses,
               m + "/thrash: every install fills an empty way or evicts one page");
    }
    {
        // Lock-free installs and hits under contention: launches of two
        // streams claim the same pages of a cache of four sets at the same
        // time, over and over.
        Fixture f(ptx, slack, slack, {}, false, false, true);
        f.cache_sets = 4;
        f.cache_ways = 16;
        unsigned k = 1;
        std::vector<void*> args{&f.data, &k, &f.out};
        (void)f.configure(kPool, true, fs::Mode::Apply, {{0, kDataPages}});
        CUfunction kernel{};
        ck(cuModuleGetFunction(&kernel, f.settled, "settle_chain"), "settle_chain");
        CUstream streams[2]{};
        for (auto& s : streams) ck(cuStreamCreate(&s, 0), "stream");
        constexpr unsigned kLaunches = 400;
        for (unsigned i = 0; i < kLaunches; ++i)
            ck(cuLaunchKernel(kernel, kBlocks, 1, 1, kThreads, 1, 1, 0, streams[i % 2], args.data(), nullptr),
               "race launch");
        ck(cuCtxSynchronize(), "synchronize");
        for (auto& s : streams) cuStreamDestroy(s);
        const auto c = f.pool_counters();
        fs::Totals totals{};
        ck(cuMemcpyDtoH(&totals, f.area + offsetof(fs::Area, totals), sizeof(totals)), "totals");
        const auto claims = c.cache_hits + c.cache_misses + c.cache_inflight_hits;
        std::printf("%s/race: %llu claims, %llu hits, %llu misses, %llu evictions\n", m.c_str(),
                    static_cast<unsigned long long>(claims), static_cast<unsigned long long>(c.cache_hits),
                    static_cast<unsigned long long>(c.cache_misses),
                    static_cast<unsigned long long>(c.cache_evictions));
        // A page is claimed at least once per launch, and again when a
        // concurrent launch took its state over in between.
        expect(claims >= kPages * kLaunches, m + "/race: every launch claims its pages");
        expect(c.cache_misses == totals.pages && c.requests == totals.pages &&
                   c.bytes == totals.pages * kPage, m + "/race: one request per miss");
        expect(consistent_pages(f.cache_state(), f.cache_ways) == 64,
               m + "/race: tags and directory hold the same 64 pages");
        expect(c.cache_evictions + 64 == c.cache_misses, m + "/race: no page lost or doubled");
    }
    {
        // Off-package pool: 1 us round trip, 128 GB/s link; every miss pays
        // the link terms. The stream of 512 pages outlasts the kernel, so the
        // delay varies with the kernel's own run. The no-cache launch of the
        // same module takes its claims for that run; the cached launch of the
        // computed-stall mode does not, and waits a little longer.
        Pool linked = kPool;
        linked.link_rtt_ns = 1'000;
        linked.link_bandwidth = 128'000'000'000ULL;
        const auto ref_link = reference_delay(ptx, slack, linked);
        std::printf("%s: no-cache linked delay %.4f ms\n", m.c_str(), ref_link / 1e6);
        expect(ref_link > ref, m + "/link: the linked pool costs more than the bare pool");
        Fixture f(ptx, slack, slack, {}, false, false, true);
        f.cache_sets = 1024;
        f.cache_ways = 16;
        const auto r = cold_warm(f, linked, m + "/link");
        unsigned k = 1;
        std::vector<void*> args{&f.data, &k, &f.out};
        std::vector<double> runs;
        for (int i = 0; i < 9; ++i)
            runs.push_back(f.launch(RunMode::Native, "settle_chain", kBlocks, kThreads, args).gpu_ms * 1e6);
        std::sort(runs.begin(), runs.end());
        const double batch = 20'000 + kPages * 32.0 + 1'000;
        std::printf("%s/link: batch %.0f ns, native %.0f ns, delay %llu ns\n", m.c_str(), batch, runs[4],
                    static_cast<unsigned long long>(r.cold.record.delay_ns));
        const auto cold = static_cast<double>(r.cold.record.delay_ns);
        const auto none = static_cast<double>(ref_link);
        if (slack) {
            // The native run takes 3 to 4 us and varies by 1 us from run to run.
            expect(std::fabs(cold - (batch - runs[4])) <= batch * 0.15,
                   m + "/link: the cold wait is the batch less the native run (15 %)");
            expect(cold >= none * 0.98 - 1'000, m + "/link: a cold cache waits no less than no cache");
        } else {
            // Settle mode reads no clock at the load: only the calls are left
            // out, as in the no-cache launch.
            expect(std::fabs(cold - none) <= none / 50 + 1'000,
                   m + "/link: cold delay equals the no-cache linked delay (2 %)");
        }
        expect(r.after_cold.link_bytes == kPages * kPage, m + "/link: link bytes of the misses");
        expect(r.after_cold.shared_native_bytes == 0, m + "/link: not shared with native I/O");
        expect(r.warm.record.delay_ns == 0, m + "/link: warm launch is charged nothing");
    }
    {
        // A 16-page cache in front of a 7 GB/s link (586 ns per page): every
        // claim misses, the claims slow the kernel down, and the transfer
        // of the launch's pages (about 0.3 ms) is still charged as on the
        // same pool without a cache (within 10 %): the time the kernel spent
        // in the claims does not count as the kernel's own run.
        Pool slow_link = kPool;
        slow_link.link_rtt_ns = 1'000;
        slow_link.link_bandwidth = 7'000'000'000ULL;
        const auto ref_slow = reference_delay(ptx, slack, slow_link);
        std::printf("%s: no-cache slow-link delay %.4f ms\n", m.c_str(), ref_slow / 1e6);
        Fixture f(ptx, slack, slack, {}, false, false, true);
        f.cache_sets = 4;
        f.cache_ways = 4;
        const auto r = cold_warm(f, slow_link, m + "/thrash_link");
        for (const auto* l : {&r.cold, &r.warm}) {
            expect(std::llabs(static_cast<long long>(l->record.delay_ns) - static_cast<long long>(ref_slow)) <=
                       static_cast<long long>(ref_slow / 10),
                   m + "/thrash_link: delay equals the no-cache delay (10 %)");
        }
    }
    if (slack) {
        // Four waves of blocks, 16,384 pages, a link that bounds the launch:
        // the transfers may overlap the native kernel, not the claims.
        Pool link = kPool;
        link.link_rtt_ns = 300;
        link.link_bandwidth = 192'000'000'000ULL;
        Fixture f(ptx, slack, slack, {}, false, false, true);
        f.cache_sets = 2048;
        f.cache_ways = 16;
        std::vector<void*> args{&f.data, &f.out};
        std::vector<double> native, delay;
        for (int i = 0; i < 9; ++i) {
            (void)f.configure(link, false, fs::Mode::Apply, {{0, kAllocatedPages}});
            native.push_back(f.launch(RunMode::Native, "settle_waves", 512, 1024, args).gpu_ms * 1e6);
            const auto l = f.launch(RunMode::Apply, "settle_waves", 512, 1024, args);
            expect(l.record.pages == kAllocatedPages, m + "/waves_link: pages");
            delay.push_back(static_cast<double>(l.record.delay_ns));
        }
        std::sort(native.begin(), native.end());
        std::sort(delay.begin(), delay.end());
        const double batch = 20'000 + kAllocatedPages * 4096.0 / 192 + 300;
        std::printf("%s/waves_link: batch %.0f ns, native %.0f ns, delay %.0f ns\n", m.c_str(), batch, native[4],
                    delay[4]);
        expect(delay[4] <= batch && delay[4] >= batch - native[4] - batch / 20,
               m + "/waves_link: the wait is the batch less the native run (5 %)");
    }
    {
        // Daisy chain: the fill crosses the HBM-side I/O shared with native
        // traffic; its bytes are counted.
        Pool chain = kPool;
        chain.link_bandwidth = 1'536'000'000'000ULL;
        chain.link_shared = true;
        Fixture f(ptx, slack, slack, {}, false, false, true);
        f.cache_sets = 1024;
        f.cache_ways = 16;
        const auto r = cold_warm(f, chain, m + "/chain");
        expect(r.after_cold.shared_native_bytes == kPages * kPage, m + "/chain: shared-native bytes");
        expect(r.warm.record.delay_ns == 0, m + "/chain: warm launch is charged nothing");
    }
    {
        // Zero-injected cold launch: nothing is waited, the cache is filled
        // all the same (the state the nominal run would have).
        Fixture f(ptx, slack, slack, {}, false, false, true);
        f.cache_sets = 1024;
        f.cache_ways = 16;
        const auto r = cold_warm(f, kPool, m + "/zero", RunMode::Zero);
        expect(r.cold.record.pages == kPages && r.cold.record.applied == 0, m + "/zero: recorded, not applied");
        expect(r.warm.record.pages == 0, m + "/zero: the following launch hits");
    }
    {
        // Pages filled beforehand, as the prefetch path fills them: those
        // claims are hits, the others misses.
        Fixture f(ptx, slack, slack, {}, false, false, true);
        f.cache_sets = 1024;
        f.cache_ways = 16;
        unsigned k = 1;
        std::vector<void*> args{&f.data, &k, &f.out};
        (void)f.configure(kPool, false, fs::Mode::Apply, {{0, kDataPages}});
        auto cache = f.cache_state();
        arch::TagArrayDesc shape{};
        shape.sets = f.cache_sets;
        shape.ways = f.cache_ways;
        for (std::uint64_t page = 0; page < kPages; page += 2) {
            const auto set = arch::cache_set(shape, page + 1);
            const auto v = arch::directory_victim(cache.sets[set].clock, shape, page + 1, set);
            const auto way = v.way;
            if (cache.entries[std::size_t{set} * f.cache_ways + way].tag) throw std::runtime_error("prefill: set full");
            cache.sets[set].clock = v.next;
            cache.entries[std::size_t{set} * f.cache_ways + way] = {arch::directory_tag(page, page), 0, 0};
            cache.words[page] |= arch::kDirectoryInstalled | arch::kDirectoryReferenced |
                                 (std::uint64_t{way} << arch::kDirectoryWayShift);
        }
        f.put_cache_state(cache);
        const auto l = f.launch(RunMode::Apply, "settle_chain", kBlocks, kThreads, args);
        const auto c = f.pool_counters();
        record(m + "/prefilled", l, c);
        expect(c.cache_hits == kPages / 2 && c.cache_misses == kPages / 2, m + "/prefilled: half hit");
        expect(l.record.pages == kPages / 2, m + "/prefilled: misses are the requests");
        expect(l.out == native, m + "/prefilled: output equals native");

        // Every requested page is present, but its prefetch is still in flight.
        cache = f.cache_state();
        for (auto& entry : cache.entries)
            if (entry.tag) entry.ready_ns = l.record.settle_begin_ns + 100'000'000;
        for (auto& word : cache.words) word &= ~arch::kDirectoryFilled;
        f.put_cache_state(cache);
        const auto pending = f.launch(RunMode::Apply, "settle_chain", kBlocks, kThreads, args);
        const auto after = f.pool_counters();
        record(m + "/outstanding", pending, after);
        expect(after.cache_inflight_hits == kPages && pending.record.pages == 0 &&
                   after.requests == c.requests, m + "/outstanding: no duplicate transfer");
        expect(pending.record.delay_ns > 0 && pending.record.realized_ns >= pending.record.delay_ns,
               m + "/outstanding: wait for unfinished prefetch");
    }
}

// The in-kernel wait (the default): the kernel's own run holds the waits, so
// what a pool costs is the difference to a run that does not wait.
struct Added {
    double us{0};         // median of apply - zero
    Launch last;          // the last launch that waited
    arch::PoolCounters counters{};
};
using Ranges = std::vector<std::pair<std::uint32_t, std::uint32_t>>;
Added added_by(Fixture& f, const Pool& pool, unsigned k, const Ranges& ranges = {{0, kDataPages}})
{
    std::vector<void*> args{&f.data, &k, &f.out};
    Added a{};
    std::vector<unsigned> read;
    // The first launches after configure() take tens of microseconds longer,
    // part of it beside the waits, so they do not count.
    const auto median = [&](bool zero) {
        (void)f.configure(pool, zero, fs::Mode::Apply, ranges);
        std::vector<double> us;
        for (int i = 0; i < 12; ++i) {
            if (f.cache_sets != 0) f.empty_cache();
            const auto before = f.pool_counters();
            a.last = f.launch(zero ? RunMode::Zero : RunMode::Apply, "settle_chain", kBlocks, kThreads, args);
            a.counters = f.pool_counters();
            a.counters.cache_misses -= before.cache_misses;
            a.counters.cache_hits -= before.cache_hits;
            if (i >= 3) us.push_back(a.last.gpu_ms * 1000);
        }
        std::sort(us.begin(), us.end());
        return us[us.size() / 2];
    };
    const double zero = median(true);
    read = a.last.out;
    a.us = median(false) - zero;
    expect(a.last.out == read, "wait: a run that waits reads the same data");
    return a;
}

void check_wait(const std::string& ptx)
{
    const auto module = [&](bool cached, bool stacks) { return Fixture::wait_request(ptx, {.cache = cached, .stacks = stacks}); };
    std::vector<unsigned> native;
    {
        Fixture n(module(false, false));
        unsigned k = 1;
        std::vector<void*> args{&n.data, &k, &n.out};
        (void)n.configure(kPool, false, fs::Mode::Apply, {{0, kDataPages}});
        native = n.launch(RunMode::Native, "settle_chain", kBlocks, kThreads, args).out;
    }
    // Equal pools cost equal time: one stack or eight at the same bandwidth, a
    // cold HBM cache with an equally fast link in front; with ample bandwidth
    // (at the pool's own, all warps of a chain's hop would meet at one stack),
    // with little, and behind a slow link.
    struct Case { const char* name; unsigned k; std::uint64_t bandwidth, link; };
    for (const Case& c : {Case{"latency", 1, 4'096'000'000'000'000ULL, 0}, Case{"chain", 8, 4'096'000'000'000'000ULL, 0},
                          Case{"bandwidth", 1, 96'000'000'000ULL, 0}, Case{"link", 1, 1'536'000'000'000ULL, 48'000'000'000ULL}}) {
        const auto run = [&](bool cached, std::uint32_t stacks) {
            Fixture f(module(cached, stacks > 1));
            Pool pool{20'000, c.bandwidth};
            pool.interleaved_stacks = stacks;
            pool.link_bandwidth = c.link;
            pool.link_rtt_ns = c.link ? 300 : 0;
            if (cached) {
                f.cache_sets = 1024;
                f.cache_ways = 16;
                if (!c.link) pool.link_bandwidth = c.bandwidth;
                pool.link_shared = c.link == 0;
            }
            const auto a = added_by(f, pool, c.k);
            expect(f.waits, std::string(c.name) + ": the kernel waits");
            expect(a.last.record.pages == kPages * c.k, std::string("wait/equal ") + c.name + ": pages");
            if (cached) expect(a.counters.cache_misses == kPages * c.k && a.counters.cache_hits == 0,
                               std::string("wait/equal ") + c.name + ": a cold cache misses every page");
            return a.us;
        };
        const double one = run(false, 1), eight = run(false, 8), chain = run(true, 1), both = run(true, 8);
        const double pages = kPages * c.k, page_us = 4096.0 / 1e3 * 1e9 / (c.link ? c.link : c.bandwidth);
        const double want = std::max(20.0 * c.k, 20.0 + pages * page_us);
        std::printf("wait/equal %-9s one stack %8.2f us, eight stacks %8.2f, cold cache %8.2f, both %8.2f (rule %.2f)\n",
                    c.name, one, eight, chain, both, want);
        expect(one >= 0.9 * want - 2 && one <= 1.1 * want + 2, std::string("wait/equal ") + c.name + ": the rule's time");
        for (const double other : {eight, chain, both})
            expect(std::fabs(other - one) <= 0.03 * one + 2.5, std::string("wait/equal ") + c.name + ": equal pools");
    }
    {
        // All pages on one stack of eight: an eighth of the bandwidth.
        Fixture f(module(false, true));
        Pool pool{20'000, 768'000'000'000ULL};
        pool.interleaved_stacks = 8;
        const auto even = added_by(f, pool, 1).us;
        // One range per page, each eight logical pages after the last.
        f.file_page_stride = 8;
        Ranges single;
        for (std::uint32_t p = 0; p < kPages; ++p) single.emplace_back(p, 1);
        const auto skewed = added_by(f, pool, 1, single).us;
        std::printf("wait/skew: even %.2f us, one stack %.2f us\n", even, skewed);
        expect(skewed > even + 0.8 * (kPages - kPages / 8) * 4096.0 * 8 / 768e3,
               "wait/skew: pages of one stack wait for each other");
    }
    {
        // Pages 1,024 apart in the file lie on 8 of the 8,192 banks: 64 pages
        // on each, read one after another. Consecutive pages meet no bank twice.
        for (const bool cached : {false, true}) {
            Fixture f(Fixture::wait_request(ptx, {.cache = cached, .stacks = true, .banks = true}));
            f.banks = true;
            Pool pool = kPool;
            pool.interleaved_stacks = 8;
            if (cached) {
                f.cache_sets = 1024;
                f.cache_ways = 16;
                pool.link_bandwidth = pool.bandwidth;
                pool.link_shared = true;
            }
            const auto apart = added_by(f, pool, 1).us;
            f.file_page_stride = 1024;
            Ranges single;
            for (std::uint32_t p = 0; p < kPages; ++p) single.emplace_back(p, 1);
            const auto meet = added_by(f, pool, 1, single).us;
            const double want = kPages / 8 * 20.02;
            std::printf("wait/banks%s: apart %.2f us, 64 on each of 8 banks %.2f us (rule %.2f)\n", cached ? "/cache" : "",
                        apart, meet, want);
            expect(apart <= 24, "wait/banks: pages of different banks are read side by side");
            expect(meet >= 0.97 * want && meet <= 1.03 * want + 2, "wait/banks: pages of one bank wait for each other");
        }
    }
    {
        // 0.384 TB/s, 8,192 pages at once on 4,096 banks: the banks could read
        // them in 40 us, the transfers take 87.
        Fixture f(Fixture::wait_request(ptx, {.banks = true}));
        f.banks = true;
        f.bank_count = 4096;
        const Pool pool{20'000, 384'000'000'000ULL};
        const unsigned warps = 8192;
        const auto run = [&](bool zero) {
            unsigned k = 1;
            std::vector<void*> args{&f.data, &k, &f.out};
            (void)f.configure(pool, zero, fs::Mode::Apply, {{0, warps}});
            std::vector<double> us;
            for (int i = 0; i < 12; ++i) {
                const auto l = f.launch(zero ? RunMode::Zero : RunMode::Apply, "settle_chain", warps / 8, kThreads, args);
                expect(l.record.pages == warps, "wait/slow pool: pages");
                if (i >= 3) us.push_back(l.gpu_ms * 1000);
            }
            std::sort(us.begin(), us.end());
            return us[us.size() / 2];
        };
        const auto zero = run(true), us = run(false) - zero;
        const double want = 20.0 + warps * 4096.0 / 384e3;
        std::printf("wait/slow pool: 8,192 pages, 4,096 banks, 0.384 TB/s: %.2f us (rule %.2f)\n", us, want);
        expect(us >= 0.9 * want - 2 && us <= 1.1 * want + 2, "wait/slow pool: the transfers take their time");
    }
    // One build serves the runs of every placement: kernels rewritten for the
    // daisy chain (a1) on the pools of a3, a2,
    // a4-interleaved, a1 and a5. A run without a page directory once put all its
    // pages on one bank, which read them one after another.
    struct Placement { const char* name; std::uint32_t stacks, pages; bool cached; std::uint64_t link, rtt; };
    for (const Placement& p : {Placement{"hbf-only", 1, kPages, false, 0, 0}, Placement{"side-by-side", 1, kPages / 2, false, 0, 0},
                               Placement{"interleaved", 8, kPages, false, 0, 0},
                               Placement{"daisy-chain", 1, kPages, true, 1'536'000'000'000ULL, 0},
                               Placement{"hbf-pool", 1, kPages, true, 48'000'000'000ULL, 300}}) {
        Fixture f(Fixture::wait_request(ptx, {.cache = true, .banks = true}));
        Pool pool{20'000, 1'536'000'000'000ULL};
        pool.interleaved_stacks = p.stacks > 1 ? p.stacks : 0;
        pool.link_bandwidth = p.link;
        pool.link_rtt_ns = p.rtt;
        pool.link_shared = p.cached && p.rtt == 0;
        if (p.cached) {
            f.cache_sets = 1024;
            f.cache_ways = 16;
        }
        f.banks = p.rtt == 0;  // the pool's kind is link_remote
        for (const unsigned k : {1U, 8U}) {
            Ranges ranges;
            for (unsigned hop = 0; hop < k; ++hop) ranges.emplace_back(hop * kPages, p.pages);
            const auto a = added_by(f, pool, k, ranges);
            const double page_us = 4096.0 / 1e3 * 1e9 / (p.link ? p.link : pool.bandwidth);
            const double want = std::max(20.0 * k, 20.0 + p.pages * k * page_us) + p.rtt / 1e3;
            std::printf("wait/built for a1, %-12s %u hops: %8.2f us (rule %.2f)\n", p.name, k, a.us, want);
            expect(f.waits && a.last.record.pages == p.pages * k, std::string("wait/built ") + p.name + ": pages");
            // Interleaved, the eight stacks do not get equal shares of a hop.
            expect(a.us >= 0.9 * want - 2 && a.us <= 1.15 * want + 4, std::string("wait/built ") + p.name + ": the rule's time");
        }
    }
    {
        // Page states of a launch with a higher number, which the GPU may have
        // run before this one. Many warps share each page: one of them claims
        // it, and the others find the ready time (a lost one hangs the launch).
        Fixture f(module(false, false));
        std::vector<void*> args{&f.data, &f.out};
        (void)f.configure(kPool, false, fs::Mode::Apply, {{0, kDataPages}});
        const auto native_shared = f.launch(RunMode::Native, "settle_shared", kBlocks, kThreads, args);
        const std::vector<fs::PageState> newer(kDataPages, fs::PageState{0x80000000U | 5U, 0x7fffff00U});
        for (int i = 0; i < 200; ++i) {
            ck(cuMemcpyHtoD(f.states, newer.data(), newer.size() * sizeof(newer[0])), "write states");
            const auto l = f.launch(RunMode::Apply, "settle_shared", kBlocks, kThreads, args);
            expect(l.out == native_shared.out && l.record.pages == kPages / 32, "wait/newer: each page claimed once");
        }
    }
    {
        // The cache: a second launch hits every page and does not wait.
        Fixture f(module(true, false));
        f.cache_sets = 1024;
        f.cache_ways = 16;
        const auto r = cold_warm(f, kPool, "wait/big");
        expect(r.cold.out == native && r.warm.out == native, "wait/big: output equals native");
        expect(r.after_cold.cache_misses == kPages && r.after_cold.cache_hits == 0 && r.after_cold.requests == kPages,
               "wait/big: cold launch misses every page");
        expect(r.after_warm.cache_hits == kPages && r.after_warm.requests == kPages && r.warm.record.delay_ns == 0,
               "wait/big: warm launch hits every page and waits for none");
        expect(consistent_pages(f.cache_state(), f.cache_ways) == static_cast<long long>(kPages),
               "wait/big: tags and directory agree");
        // Pages whose fills are still in flight.
        std::uint64_t word = 0;
        ck(cuMemcpyDtoH(&word, f.area + offsetof(fs::Area, wait_queue), 8), "queue word");
        auto cache = f.cache_state();
        for (auto& entry : cache.entries)
            if (entry.tag) entry.ready_ns = (word >> fs::kWaitQueueShift) + 100'000'000;
        for (auto& w : cache.words) w &= ~arch::kDirectoryFilled;
        f.put_cache_state(cache);
        unsigned k = 1;
        std::vector<void*> args{&f.data, &k, &f.out};
        const auto pending = f.launch(RunMode::Apply, "settle_chain", kBlocks, kThreads, args);
        const auto after = f.pool_counters();
        record("wait/outstanding", pending, after);
        expect(after.cache_inflight_hits == kPages && after.requests == kPages && pending.gpu_ms > 50 && pending.gpu_ms < 105,
               "wait/outstanding: waits for the unfinished fills, requests nothing");
        const auto filled = f.launch(RunMode::Apply, "settle_chain", kBlocks, kThreads, args);
        const auto last = f.pool_counters();
        expect(last.cache_hits == 2 * kPages && filled.record.delay_ns == 0, "wait/outstanding: complete afterwards");
    }
    {
        // A cache smaller than a launch; then two streams on the same pages.
        Fixture f(module(true, false));
        f.cache_sets = 4;
        f.cache_ways = 4;
        const auto r = cold_warm(f, kPool, "wait/thrash");
        expect(r.warm.record.pages >= kPages - 16 && r.warm.out == native, "wait/thrash: repeat launch misses");
        const auto& c = r.after_warm;
        expect(c.cache_hits + c.cache_misses + c.cache_inflight_hits == 2 * kPages, "wait/thrash: one hit or miss per claim");
        expect(consistent_pages(f.cache_state(), f.cache_ways) == 16 && c.cache_evictions + 16 == c.cache_misses,
               "wait/thrash: every install fills an empty way or evicts one page");
        f.cache_ways = 16;
        unsigned k = 1;
        std::vector<void*> args{&f.data, &k, &f.out};
        (void)f.configure(kPool, true, fs::Mode::Apply, {{0, kDataPages}});
        CUfunction kernel{};
        ck(cuModuleGetFunction(&kernel, f.settled, "settle_chain"), "settle_chain");
        CUstream streams[2]{};
        for (auto& s : streams) ck(cuStreamCreate(&s, 0), "stream");
        constexpr unsigned kLaunches = 400;
        for (unsigned i = 0; i < kLaunches; ++i)
            ck(cuLaunchKernel(kernel, kBlocks, 1, 1, kThreads, 1, 1, 0, streams[i % 2], args.data(), nullptr), "race");
        ck(cuCtxSynchronize(), "synchronize");
        for (auto& s : streams) cuStreamDestroy(s);
        const auto e = f.pool_counters();
        std::printf("wait/race: %llu hits, %llu misses, %llu in flight, %llu evictions\n",
                    static_cast<unsigned long long>(e.cache_hits), static_cast<unsigned long long>(e.cache_misses),
                    static_cast<unsigned long long>(e.cache_inflight_hits), static_cast<unsigned long long>(e.cache_evictions));
        expect(e.cache_hits + e.cache_misses + e.cache_inflight_hits >= kPages * kLaunches, "wait/race: every launch claims its pages");
        expect(consistent_pages(f.cache_state(), f.cache_ways) == 64 && e.cache_evictions + 64 == e.cache_misses,
               "wait/race: no page lost or doubled");
    }
}

}  // namespace

int main(int argc, char** argv)
{
    const char* json_path = nullptr;
    bool wait_only = false;  // --wait: the in-kernel wait, not the settle step's modes
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--json" && i + 1 < argc) json_path = argv[++i];
        if (std::string(argv[i]) == "--wait") wait_only = true;
    }
    if (cuInit(0) != CUDA_SUCCESS) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    int devices = 0;
    if (cuDeviceGetCount(&devices) != CUDA_SUCCESS || devices == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    try {
        CUdevice device{};
        CUcontext context{};
        ck(cuDeviceGet(&device, 0), "device");
        ck(cuCtxCreate(&context, nullptr, 0, device), "context");
        const auto ptx = read_file(HBFSIM_SETTLE_LIVE_PTX);
        json << "[";
        if (wait_only) {
            check_wait(ptx);
        } else {
            check_equal_pools(ptx, false);
            check_equal_pools(ptx, true);
            check_mode(ptx, false);
            check_mode(ptx, true);
        }
        {
            // A module built without the cache claim must not run unmodeled
            // on a cached pool: its first launch traps. Last: the trap ends
            // the context.
            Fixture f(wait_only ? Fixture::wait_request(ptx) : Fixture::build_request(ptx, true, true));
            f.cache_sets = 64;
            f.cache_ways = 16;
            unsigned k = 1;
            std::vector<void*> args{&f.data, &k, &f.out};
            (void)f.configure(kPool, false, fs::Mode::Apply, {{0, kDataPages}});
            bool trapped = false;
            try {
                (void)f.launch(RunMode::Apply, "settle_chain", kBlocks, kThreads, args);
            } catch (const std::exception& e) {
                trapped = true;
                std::printf("no_cache_module: %s\n", e.what());
            }
            expect(trapped, "no_cache_module: traps on a cached pool");
        }
        json << "\n]\n";
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        ++failures;
    }
    if (json_path != nullptr) {
        std::ofstream out(json_path);
        out << "{\"status\":\"" << (failures == 0 ? "PASS" : "FAIL") << "\",\"failures\":" << failures
            << ",\"cases\":" << json.str() << "}\n";
    }
    std::printf("settle_cache_live: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
