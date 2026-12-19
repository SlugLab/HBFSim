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
    }
    {
        // Off-package pool: 1 us round trip, 128 GB/s link; every miss pays
        // the link terms (as the no-cache pool with the same link).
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
        expect(std::llabs(static_cast<long long>(r.cold.record.delay_ns) - static_cast<long long>(ref_link)) <=
                   static_cast<long long>(ref_link / 50 + 64),
               m + "/link: cold delay equals the no-cache linked delay (2 %)");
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
        // Pages filled beforehand under the reference key (logical page + 1,
        // set mix64(key) % sets), as the reference path's prefetch fills
        // them: those claims are hits, the others misses.
        Fixture f(ptx, slack, slack, {}, false, false, true);
        f.cache_sets = 1024;
        f.cache_ways = 16;
        unsigned k = 1;
        std::vector<void*> args{&f.data, &k, &f.out};
        (void)f.configure(kPool, false, fs::Mode::Apply, {{0, kDataPages}});
        std::vector<arch::TagEntry> entries(std::size_t{f.cache_sets} * f.cache_ways);
        std::vector<std::uint32_t> used(f.cache_sets, 0);
        for (std::uint64_t page = 0; page < kPages; page += 2) {
            const auto key = page + 1;  // file_offset = page * kPage in the fixture
            const auto set = static_cast<std::uint32_t>(arch::mix64(key) % f.cache_sets);
            if (used[set] >= f.cache_ways) throw std::runtime_error("prefill: set full");
            entries[std::size_t{set} * f.cache_ways + used[set]++] = {key, 0, 0};
        }
        ck(cuMemcpyHtoD(f.cache_tags + std::uint64_t{f.cache_sets} * sizeof(arch::TagSet), entries.data(),
                        entries.size() * sizeof(arch::TagEntry)),
           "prefill tags");
        const auto l = f.launch(RunMode::Apply, "settle_chain", kBlocks, kThreads, args);
        const auto c = f.pool_counters();
        record(m + "/prefilled", l, c);
        expect(c.cache_hits == kPages / 2 && c.cache_misses == kPages / 2, m + "/prefilled: half hit");
        expect(l.record.pages == kPages / 2, m + "/prefilled: misses are the requests");
        expect(l.out == native, m + "/prefilled: output equals native");

        // Every requested page is present, but its prefetch is still in flight.
        const auto tags = f.cache_tags + std::uint64_t{f.cache_sets} * sizeof(arch::TagSet);
        const auto bytes = entries.size() * sizeof(arch::TagEntry);
        ck(cuMemcpyDtoH(entries.data(), tags, bytes), "read filled tags");
        for (auto& entry : entries)
            if (entry.tag) entry.ready_ns = l.record.settle_begin_ns + 100'000'000;
        ck(cuMemcpyHtoD(tags, entries.data(), bytes), "mark outstanding fills");
        const auto pending = f.launch(RunMode::Apply, "settle_chain", kBlocks, kThreads, args);
        const auto after = f.pool_counters();
        record(m + "/outstanding", pending, after);
        expect(after.cache_inflight_hits == kPages && pending.record.pages == 0 &&
                   after.requests == c.requests, m + "/outstanding: no duplicate transfer");
        expect(pending.record.delay_ns > 0 && pending.record.realized_ns >= pending.record.delay_ns,
               m + "/outstanding: wait for unfinished prefetch");
    }
}

}  // namespace

int main(int argc, char** argv)
{
    const char* json_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--json" && i + 1 < argc) json_path = argv[++i];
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
        check_mode(ptx, false);
        check_mode(ptx, true);
        {
            // A module built without the cache claim must not run unmodeled
            // on a cached pool: its first launch traps. Last: the trap ends
            // the context.
            Fixture f(ptx, true, true);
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
