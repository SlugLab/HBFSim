// GPU check of FAST settle mode: plain kernels run natively and after the PTX
// pass in settle mode, against a hand-built control region, device timing
// state, range-table snapshot, architecture pool table and settle area.
// Per case and mode it checks the output against the native run, the
// launch record (pages, chain, delay) against the analytic value, and the
// GPU time of the launch: apply adds the delay, zero-injected and accumulate
// add nothing.
// Run: flock <lock> <build>/tests/gpu/settle_live_test [--json FILE]
// Exit 0 pass, 1 fail, 77 no CUDA device.
#include "transform.hpp"
#include "../../src/cuda_runtime/device/hbf_device.cuh"

#include <hbfsim/arch_pool.hpp>
#include <hbfsim/control_flags.hpp>
#include <hbfsim/fast_latency.hpp>
#include <hbfsim/fast_settle.hpp>

#include <cuda.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "settle_live_fixture.hpp"
#include <hbfsim/profile.hpp>

namespace {

using namespace settle_live;
using hbfsim::device::DeviceTimingState;
namespace fs = hbfsim::fast_settle;

struct Case {
    const char* name;
    Pool pool;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges;
    const char* kernel;
    std::uint32_t blocks, threads, k;  // k = 0: settle_shared
    std::uint64_t pages, chain, delay_ns;
    // Multi-wave launches: the chain may also be one wave longer than the
    // even split (the block scheduler need not spread blocks evenly).
    std::uint64_t chain_max{0};
    std::uint32_t smem{0};  // dynamic shared memory per block, bytes
    // Model provider: the table, and the launch's expected latency term (the
    // largest warp sum of first-touch latencies times the waves).
    LatencyTable latency{};
    std::uint64_t latency_ns{0};
};

// Delay of the 200 us, 1.536 TB/s pool of most cases: the longest chain of
// page services (sense and a 3 ns transfer), or the batch of all pages (one
// sense, 2,667 ps per page).
std::uint64_t slow_delay(std::uint64_t chain, std::uint64_t pages)
{
    return std::max(chain * 200'003, 200'000 + (pages * 2'667 + 999) / 1000);
}

int failures = 0;
std::ostringstream json;

bool registered(const Case& c, std::uint64_t page)
{
    for (const auto& [first, n] : c.ranges)
        if (page >= first && page < std::uint64_t{first} + n) return true;
    return false;
}

// In-range lane loads of one launch of the case's kernel (every load reads
// one uint4 = 16 bytes; see settle_live_kernels.cu).
std::uint64_t expected_accesses(const Case& c)
{
    const std::uint64_t warps = std::uint64_t{c.blocks} * c.threads / 32;
    std::uint64_t lanes = 0;
    for (std::uint64_t w = 0; w < warps; ++w) {
        if (std::string(c.kernel) == "settle_chain") {
            for (std::uint64_t i = 0; i < c.k; ++i) lanes += registered(c, w * c.k + i) ? 32 : 0;
        } else if (std::string(c.kernel) == "settle_shared") {
            lanes += registered(c, w / 32) ? 32 : 0;
        } else if (std::string(c.kernel) == "settle_waves") {
            lanes += registered(c, w) ? 32 : 0;
        } else if (std::string(c.kernel) == "settle_waves_regs") {
            lanes += registered(c, w) ? 32 * 40 : 0;
        } else if (std::string(c.kernel) == "settle_waves_idle") {
            lanes += w * 32 / c.threads < c.k && registered(c, w) ? 32 : 0;
        }
    }
    return lanes;
}

void expect(bool ok, const std::string& what)
{
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

void run_case(Fixture& f, const Case& c)
{
    unsigned k = c.k;
    std::vector<void*> args = c.k != 0 ? std::vector<void*>{&f.data, &k, &f.out}
                                       : std::vector<void*>{&f.data, &f.out};
    const auto native = f.launch(RunMode::Native, c.kernel, c.blocks, c.threads, args, c.smem);
    (void)f.launch(RunMode::Native, c.kernel, c.blocks, c.threads, args, c.smem);
    const auto native2 = f.launch(RunMode::Native, c.kernel, c.blocks, c.threads, args, c.smem);
    double gpu[4] = {native2.gpu_ms, 0, 0, 0};
    std::uint64_t applied_delay_ns = c.delay_ns;
    for (auto mode : {RunMode::Zero, RunMode::Apply, RunMode::Accumulate}) {
        auto d = f.configure(c.pool, mode == RunMode::Zero,
                                   mode == RunMode::Accumulate ? fs::Mode::Accumulate : fs::Mode::Apply,
                                   c.ranges, c.latency);
        const bool model = !c.latency.read_latency_ns.empty();
        if (model) {
            // As the settle step does: the stream starts with the fastest class.
            const auto entries = fl::service_entries(f.pool_params, 1, c.latency.read_latency_ns);
            d.sense_ns = fs::batch_sense_ns(d, fl::latency_of(*std::min_element(entries.begin(), entries.end())));
        }
        expect((model ? fs::settle_delay_latency_ns(d, c.pages, c.latency_ns)
                      : fs::settle_delay_ns(d, c.pages, c.chain)) == c.delay_ns,
               std::string(c.name) + ": analytic delay of the descriptor");
        // The settle step overlaps the transfer with the kernel's own run
        // (delay = max(latency, transfer - elapsed)): a bandwidth-bound case
        // is charged the transfer less the elapsed kernel time, so the
        // record lies between the rule at the zero run's GPU time + 50 us
        // and the rule at 0.
        const auto elapsed_bound =
            static_cast<std::uint64_t>((gpu[1] > 0 ? gpu[1] : 1.0) * 1e6) + 50'000;
        DeviceTimingState before{};
        // Check every launch. Use the median event time for the timing comparison
        // so that one slow control launch cannot hide an otherwise correct wait.
        struct Sample { double ms; std::uint64_t delay_ns; };
        std::array<Sample, 5> samples{};
        for (std::size_t repeat = 0; repeat < samples.size(); ++repeat) {
            ck(cuMemcpyDtoH(&before, f.state, sizeof(before)), "read state");
            const auto last = f.launch(mode, c.kernel, c.blocks, c.threads, args, c.smem);
            const auto tag = std::string(c.name) + "/" + name_of(mode) + "/" + std::to_string(repeat);
            expect(last.out == native.out, tag + ": output equals native");
            expect(last.record.pages == c.pages,
                   tag + ": pages " + std::to_string(last.record.pages) + " != " + std::to_string(c.pages));
            const auto chain_max = c.chain_max != 0 ? c.chain_max : c.chain;
            expect(last.record.chain >= c.chain && last.record.chain <= chain_max,
                   tag + ": chain " + std::to_string(last.record.chain) + " (waves " +
                       std::to_string(last.record.waves) + ") not in [" +
                       std::to_string(c.chain) + ", " + std::to_string(chain_max) + "]");
            const auto latency = model ? c.latency_ns : last.record.chain * d.page_service_ns;
            const auto high = fs::settle_delay_overlap_ns(d, c.pages, latency, 0);
            const auto low = fs::settle_delay_overlap_ns(d, c.pages, latency, elapsed_bound);
            expect(last.record.delay_ns <= high && last.record.delay_ns >= low &&
                       (c.chain_max != 0 || high == c.delay_ns),
                   tag + ": delay " + std::to_string(last.record.delay_ns) + " not in [" +
                       std::to_string(low) + ", " + std::to_string(high) + "]");
            expect(last.record.applied == (mode == RunMode::Apply ? 1U : 0U), tag + ": applied flag");
            expect(last.state.critical_wait_ns - before.critical_wait_ns == last.record.delay_ns,
                   tag + ": critical_wait_ns grew by the delay");
            expect(last.state.fast_requests - before.fast_requests == c.pages,
                   tag + ": fast_requests grew by the pages");
            // Request accounting: every in-range lane load is an admitted,
            // completed access of 16 bytes; each first-touched page is one
            // service request. Out-of-range loads are not counted.
            const auto accesses = expected_accesses(c);
            const auto& acc = last.accounting;
            expect(acc.in_range_accesses == accesses,
                   tag + ": in_range_accesses " + std::to_string(acc.in_range_accesses) + " != " +
                       std::to_string(accesses));
            expect(acc.in_range_intersection_bytes == 16 * accesses, tag + ": in-range bytes");
            expect(acc.modeled_admitted_accesses == accesses &&
                       acc.modeled_admitted_bytes == 16 * accesses,
                   tag + ": modeled admitted accesses " + std::to_string(acc.modeled_admitted_accesses));
            expect(acc.service_completed_accesses == accesses &&
                       acc.service_completed_bytes == 16 * accesses,
                   tag + ": service completed accesses");
            expect(acc.service_requests == c.pages,
                   tag + ": service_requests " + std::to_string(acc.service_requests) + " != pages " +
                       std::to_string(c.pages));
            const auto realized = last.state.realized_wait_ns - before.realized_wait_ns;
            if (mode == RunMode::Apply) {
                expect(realized >= last.record.delay_ns && realized < last.record.delay_ns + 20'000,
                       tag + ": realized " + std::to_string(realized));
            } else {
                expect(realized == 0, tag + ": realized is 0");
            }
            samples[repeat] = {last.gpu_ms, last.record.delay_ns};
        }
        auto mid = samples.begin() + samples.size() / 2;
        std::nth_element(samples.begin(), mid, samples.end(),
                         [](const Sample& a, const Sample& b) { return a.ms < b.ms; });
        gpu[static_cast<int>(mode)] = mid->ms;
        if (mode == RunMode::Apply) applied_delay_ns = mid->delay_ns;
    }
    const double delay_ms = applied_delay_ns / 1e6;
    const double added = gpu[2] - gpu[1];
    expect(added >= 0.95 * delay_ms && added <= 1.05 * delay_ms + 0.05,
           std::string(c.name) + ": apply - zero = " + std::to_string(added) + " ms vs delay " +
               std::to_string(delay_ms) + " ms");
    expect(gpu[3] <= 1.1 * gpu[1] + 0.02,
           std::string(c.name) + ": accumulate " + std::to_string(gpu[3]) + " ms vs zero " +
               std::to_string(gpu[1]) + " ms");
    std::printf("%-12s native %.4f zero %.4f apply %.4f accumulate %.4f ms; delay %.4f ms; pages %llu chain %llu\n",
                c.name, gpu[0], gpu[1], gpu[2], gpu[3], delay_ms,
                static_cast<unsigned long long>(c.pages),
                static_cast<unsigned long long>(applied_delay_ns == c.delay_ns ? c.chain : 0));
    json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"" << c.name << "\",\"native_ms\":" << gpu[0]
         << ",\"zero_ms\":" << gpu[1] << ",\"apply_ms\":" << gpu[2] << ",\"accumulate_ms\":" << gpu[3]
         << ",\"delay_ns\":" << c.delay_ns << ",\"pages\":" << c.pages << ",\"chain\":" << c.chain << "}";
}

// Every block reads the same 8 pages; 4,096 blocks of 256 threads are
// several waves. Only the first wave fetches the pages, so the launch is
// charged one wave's latency, not one per wave (access-cost K1/K4).
void run_reread(Fixture& f)
{
    const Pool slow{200'000, 1'536'000'000'000ULL};
    CUfunction kernel{};
    ck(cuModuleGetFunction(&kernel, f.native, "settle_reread"), "settle_reread");
    int per_sm = 0, sms = 0;
    CUdevice device{};
    ck(cuCtxGetDevice(&device), "device");
    ck(cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, 256, 0), "occupancy");
    ck(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "sms");
    const std::uint64_t blocks = 4096, resident = static_cast<std::uint64_t>(per_sm) * sms;
    const auto waves = (blocks + resident - 1) / resident;
    expect(waves >= 3, "reread: the launch must span at least 3 waves");
    std::vector<void*> args{&f.data, &f.out};
    const auto native = f.launch(RunMode::Native, "settle_reread", 4096, 256, args);
    (void)f.configure(slow, false, fs::Mode::Apply, {{0, kDataPages}});
    for (int r = 0; r < 3; ++r) {
        const auto last = f.launch(RunMode::Apply, "settle_reread", 4096, 256, args);
        const auto tag = "reread/" + std::to_string(r);
        expect(last.out == native.out, tag + ": output equals native");
        expect(last.record.pages == 8, tag + ": pages " + std::to_string(last.record.pages));
        expect(last.record.delay_ns >= 200'000 && last.record.delay_ns <= 300'000,
               tag + ": delay " + std::to_string(last.record.delay_ns) + " ns over " +
                   std::to_string(waves) + " waves, expected one wave's 200,000 ns");
        if (r == 2) {
            std::printf("reread: %llu waves, delay %.4f ms, GPU %.4f ms\n",
                        static_cast<unsigned long long>(waves), last.record.delay_ns / 1e6, last.gpu_ms);
            json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"reread\",\"waves\":" << waves
                 << ",\"delay_ns\":" << last.record.delay_ns << ",\"gpu_ms\":" << last.gpu_ms << "}";
        }
    }
}

// A kernel whose own run covers (or not) the transfer of its pages: 512
// warps read one page each on a 1 GB/s pool (2.097 ms of transfer), then
// spin. The settle step charges max(latency, transfer - elapsed): about
// transfer - 1 ms after a 1 ms spin, about the latency after a 3 ms spin.
void run_overlap_bandwidth(Fixture& f);

// Pool bandwidth by request size: a kernel whose loads read 128 bytes of
// each page per instruction, 1,024 pages on a 1 GB/s pool whose table gives
// 0.5 GB/s at 128-byte requests: the bandwidth term is 1,024 x 8,192 ns
// (8.389 ms), not the pool's 1,024 x 4,096 ns (4.194 ms). Without the table
// (same measuring module) the pool's bandwidth.
void run_request_bandwidth(const std::string& ptx)
{
    Fixture f(ptx, false, false, {}, false, true);
    const Pool pool{20'000, 1'000'000'000ULL};
    std::vector<void*> args{&f.data, &f.out};
    const auto native = f.launch(RunMode::Native, "settle_request", 32, 256, args);
    const std::vector<hbfsim::RequestBandwidthPoint> points{
        {16, 250'000'000ULL}, {128, 500'000'000ULL}, {512, 1'000'000'000ULL}};
    for (const bool with_table : {false, true}) {
        f.request_table = {};
        if (with_table && !fs::request_bandwidth_table(f.request_table, points, 4096, 1, 1))
            throw std::runtime_error("request table");
        (void)f.configure(pool, false, fs::Mode::Apply, {{0, kDataPages}});
        const auto last = f.launch(RunMode::Apply, "settle_request", 32, 256, args);
        const auto tag = std::string("request/") + (with_table ? "table" : "pool");
        expect(last.out == native.out, tag + ": output equals native");
        expect(last.record.pages == 1024, tag + ": pages " + std::to_string(last.record.pages));
        const double want = 0.02 + (with_table ? 8.388608 : 4.194304);  // one sense
        const double got = last.record.delay_ns / 1e6;
        expect(got >= want - 0.1 && got <= want + 0.01,
               tag + ": delay " + std::to_string(got) + " ms, expected about " + std::to_string(want) + " ms");
        std::printf("request: %s delay %.4f ms (batch %.4f ms)\n", with_table ? "table" : "pool", got, want);
        json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"request_bandwidth\",\"table\":"
             << (with_table ? "true" : "false") << ",\"delay_ns\":" << last.record.delay_ns << "}";
    }
    // Eight pages read by a million threads when the L2 cache keeps none of
    // them (l2_cached false): the transfer covers every byte loaded.
    for (const bool consume : {false, true}) {
        Fixture g(ptx, consume, false, {}, false, true);
        std::vector<void*> own{&g.data, &g.out};
        g.request_table = {};
        g.request_table.every_read = 1;
        (void)g.configure(pool, false, fs::Mode::Apply, {{0, kDataPages}});
        const auto plain = g.launch(RunMode::Native, "settle_reread", 4096, 256, own);
        const auto last = g.launch(RunMode::Apply, "settle_reread", 4096, 256, own);
        const auto bytes = last.accounting.in_range_intersection_bytes;
        const double want = (bytes + 4095) / 4096 * 4096 / 1e6;
        const auto tag = std::string("request/every read ") + (consume ? "wait" : "settle");
        expect(last.out == plain.out, tag + ": output equals native");
        expect(last.record.pages == 8 && bytes >= 100 * 8 * 4096, tag + ": pages and bytes");
        expect(last.gpu_ms >= want - 0.1 && last.gpu_ms <= want + 0.3,
               tag + ": kernel " + std::to_string(last.gpu_ms) + " ms, expected about " + std::to_string(want));
        std::printf("request: every read, %s: %llu bytes, kernel %.4f ms (transfer %.4f ms)\n",
                    consume ? "wait" : "settle", static_cast<unsigned long long>(bytes), last.gpu_ms, want);
    }
    // Two 64-byte rows per page and instruction: the request size is 64
    // bytes (bytes in one 128-byte line), not the 128 bytes the instruction
    // reads from the page. Table point 64 B at 0.4 GB/s: 1,024 x 10,240 ns.
    {
        const std::vector<hbfsim::RequestBandwidthPoint> rows{
            {16, 250'000'000ULL}, {64, 400'000'000ULL}, {128, 500'000'000ULL}};
        const auto native_rows = f.launch(RunMode::Native, "settle_request_rows", 32, 256, args);
        f.request_table = {};
        if (!fs::request_bandwidth_table(f.request_table, rows, 4096, 1, 1)) throw std::runtime_error("table");
        (void)f.configure(pool, false, fs::Mode::Apply, {{0, kDataPages}});
        const auto last = f.launch(RunMode::Apply, "settle_request_rows", 32, 256, args);
        expect(last.out == native_rows.out, "request/rows: output equals native");
        const double got = last.record.delay_ns / 1e6, want = 0.02 + 10.48576;
        expect(got >= want - 0.1 && got <= want + 0.01,
               "request/rows: delay " + std::to_string(got) + " ms, expected about 10.506 ms (64-byte requests)");
        std::printf("request: rows delay %.4f ms (batch %.4f ms)\n", got, want);
        json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"request_rows\",\"delay_ns\":" << last.record.delay_ns << "}";
    }
}

// Many waves (40 or 70), every wave busy, two claim pages: the first wave
// (8 shared pages) and one late wave (35, 8 more pages). The launch is
// charged two latencies (400 us), not the late wave's once per wave from the
// 32nd on (the shared last bucket gave 2 ms at 40 waves).
void run_late_wave(Fixture& f)
{
    const Pool slow{200'000, 1'536'000'000'000ULL};
    CUfunction kernel{};
    ck(cuModuleGetFunction(&kernel, f.native, "settle_late_wave"), "settle_late_wave");
    int per_sm = 0, sms = 0;
    CUdevice device{};
    ck(cuCtxGetDevice(&device), "device");
    ck(cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, 256, 0), "occupancy");
    ck(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "sms");
    const std::uint64_t resident = static_cast<std::uint64_t>(per_sm) * sms;
    for (const std::uint64_t waves : {40ULL, 70ULL}) {
        const auto blocks = static_cast<std::uint32_t>(resident * waves);
        if ((1u << 19) + resident * 256 > f.out_threads) throw std::runtime_error("late_wave: output buffer too small");
        unsigned first = static_cast<unsigned>(resident * 35), end = static_cast<unsigned>(resident * 36);
        std::vector<void*> args{&f.data, &first, &end, &f.out};
        const auto native = f.launch(RunMode::Native, "settle_late_wave", blocks, 256, args);
        (void)f.configure(slow, false, fs::Mode::Apply, {{0, kDataPages}});
        const auto last = f.launch(RunMode::Apply, "settle_late_wave", blocks, 256, args);
        const auto tag = "late_wave/" + std::to_string(waves);
        expect(last.out == native.out, tag + ": output equals native");
        expect(last.record.pages == 16, tag + ": pages " + std::to_string(last.record.pages));
        expect(last.record.delay_ns >= 400'000 && last.record.delay_ns <= 500'000,
               tag + ": delay " + std::to_string(last.record.delay_ns) +
                   " ns, expected two waves' 400,000 ns");
        // A second launch reuses the arena: no value left from the first.
        const auto again = f.launch(RunMode::Apply, "settle_late_wave", blocks, 256, args);
        expect(again.record.delay_ns >= 400'000 && again.record.delay_ns <= 500'000,
               tag + ": second launch delay " + std::to_string(again.record.delay_ns));
        std::printf("late_wave: %llu waves (resident %llu), delay %.4f / %.4f ms\n",
                    static_cast<unsigned long long>(waves), static_cast<unsigned long long>(resident),
                    last.record.delay_ns / 1e6, again.record.delay_ns / 1e6);
        json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"late_wave\",\"waves\":" << waves
             << ",\"delay_ns\":" << last.record.delay_ns << "}";
    }
}

void run_overlap_bandwidth(Fixture& f)
{
    const Pool narrow{1'000, 1'000'000'000ULL};
    const std::uint64_t transfer = 512ULL * 4'096;
    for (unsigned spin : {1'000'000u, 3'000'000u}) {
        std::vector<void*> args{&f.data, &spin, &f.out};
        const auto native = f.launch(RunMode::Native, "settle_spin", 64, 256, args);
        (void)f.configure(narrow, true, fs::Mode::Apply, {{0, kDataPages}});
        const auto zero = f.launch(RunMode::Zero, "settle_spin", 64, 256, args);
        (void)f.configure(narrow, false, fs::Mode::Apply, {{0, kDataPages}});
        const auto last = f.launch(RunMode::Apply, "settle_spin", 64, 256, args);
        const auto tag = "overlap_bw/" + std::to_string(spin);
        expect(last.out == native.out, tag + ": output equals native");
        expect(last.record.pages == 512, tag + ": pages");
        const auto elapsed = static_cast<std::uint64_t>(zero.gpu_ms * 1e6);
        if (spin < transfer) {
            expect(last.record.delay_ns + spin <= transfer &&
                       last.record.delay_ns + elapsed + 100'000 >= transfer,
                   tag + ": delay " + std::to_string(last.record.delay_ns) +
                       " not transfer - elapsed (transfer " + std::to_string(transfer) +
                       ", zero-run GPU time " + std::to_string(elapsed) + ")");
        } else {
            expect(last.record.delay_ns <= 50'000,
                   tag + ": delay " + std::to_string(last.record.delay_ns) +
                       " although the kernel ran longer than the transfer");
        }
        std::printf("overlap_bw: spin %.1f ms, zero %.4f ms, apply %.4f ms, delay %.4f ms (transfer %.4f ms)\n",
                    spin / 1e6, zero.gpu_ms, last.gpu_ms, last.record.delay_ns / 1e6, transfer / 1e6);
        json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"overlap_bw\",\"spin_ns\":" << spin
             << ",\"zero_ms\":" << zero.gpu_ms << ",\"apply_ms\":" << last.gpu_ms
             << ",\"delay_ns\":" << last.record.delay_ns << "}";
    }
}

// The settle wait lasts the modeled time even past the run's request
// timeout (on a slow NVMe tier, delays of 1.65 s were cut at 1.0006 s), and stops
// early only at a cap the run sets, which is counted in the totals.
void run_wait_cap(Fixture& f)
{
    const Pool five_ms{5'000'000, 1'536'000'000'000ULL};
    unsigned k = 1;
    std::vector<void*> args{&f.data, &k, &f.out};
    auto timeouts = [&] {
        fs::Totals t{};
        ck(cuMemcpyDtoH(&t, f.area + offsetof(fs::Area, totals), sizeof(t)), "totals");
        return t.timeouts;
    };
    f.request_timeout_ns = 1'000'000;
    for (std::uint64_t cap : {0ULL, 2'000'000ULL}) {
        f.wait_cap_ns = cap;
        const auto d = f.configure(five_ms, false, fs::Mode::Apply, {{0, kDataPages}});
        DeviceTimingState before{};
        ck(cuMemcpyDtoH(&before, f.state, sizeof(before)), "read state");
        const auto t0 = timeouts();
        const auto last = f.launch(RunMode::Apply, "settle_chain", 64, 256, args);
        const auto realized = last.state.realized_wait_ns - before.realized_wait_ns;
        const auto tag = std::string(cap == 0 ? "no_cap" : "cap");
        const auto service = d.page_service_ns, batch = fs::transfer_ns(d, last.record.pages);
        expect(last.record.delay_ns >= service && last.record.delay_ns <= std::max(service, batch),
               tag + ": delay " + std::to_string(last.record.delay_ns));
        if (cap == 0) {
            expect(realized >= 5'000'000 && realized < 5'100'000,
                   tag + ": realized " + std::to_string(realized) +
                       " with a 1 ms request timeout and no cap, expected the 5 ms delay");
            expect(timeouts() == t0, tag + ": no cap hit counted");
        } else {
            expect(realized >= cap && realized < cap + 100'000,
                   tag + ": realized " + std::to_string(realized) + " with a 2 ms cap");
            expect(timeouts() == t0 + 1, tag + ": the cap hit is counted");
        }
        std::printf("%s: request timeout 1 ms, delay %.3f ms, realized %.3f ms, GPU %.3f ms\n", tag.c_str(),
                    last.record.delay_ns / 1e6, realized / 1e6, last.gpu_ms);
    }
    f.request_timeout_ns = 30'000'000'000ULL;
    f.wait_cap_ns = 0;
}

// Re-fetch option: a launch whose pages were read by more than one block
// takes its bandwidth term from the measured weight bytes of its (kernel,
// grid) signature; one whose pages were each read by one block keeps P; an
// unmeasured signature keeps P and is listed for the offline measurement.
void run_refetch()
{
    Fixture f(read_file(HBFSIM_SETTLE_LIVE_PTX), false, false, "", true);
    const Pool narrow{1'000, 1'000'000'000ULL};  // 4,096 ns per page
    f.refetch_entries = {{"settle_reread", 4096, 1, 1, 800ULL * 4096, 0},
                         {"settle_chain", 64, 1, 1, 51'200ULL * 4096, 0}};
    std::vector<void*> reread_args{&f.data, &f.out};
    unsigned k = 1;
    std::vector<void*> chain_args{&f.data, &k, &f.out};
    const auto native = f.launch(RunMode::Native, "settle_reread", 4096, 256, reread_args);
    (void)f.configure(narrow, true, fs::Mode::Apply, {{0, kDataPages}});
    const auto zero = f.launch(RunMode::Zero, "settle_reread", 4096, 256, reread_args);
    (void)f.configure(narrow, false, fs::Mode::Apply, {{0, kDataPages}});
    // 8 pages, each read by every block: measured 800 pages of weight bytes.
    const auto a = f.launch(RunMode::Apply, "settle_reread", 4096, 256, reread_args);
    const std::uint64_t t800 = 800ULL * 4096;
    const auto bound = static_cast<std::uint64_t>(zero.gpu_ms * 1e6) + 100'000;
    expect(a.out == native.out, "refetch/reread: output equals native");
    expect(a.record.pages == 8, "refetch/reread: pages");
    expect(a.record.delay_ns <= t800 && a.record.delay_ns + bound >= t800,
           "refetch/reread: delay " + std::to_string(a.record.delay_ns) + ", expected about " +
               std::to_string(t800) + " less the kernel's run");
    // One block per page: the measured entry (100 x) is not used.
    const auto b = f.launch(RunMode::Apply, "settle_chain", 64, 256, chain_args);
    expect(b.record.pages == 512, "refetch/chain: pages");
    expect(b.record.delay_ns <= 512ULL * 4096,
           "refetch/chain: delay " + std::to_string(b.record.delay_ns) +
               " although every page was read by one block");
    // Unmeasured signature (grid 2048): P is kept and the signature listed.
    const auto c = f.launch(RunMode::Apply, "settle_reread", 2048, 256, reread_args);
    expect(c.record.delay_ns <= 8ULL * 4096 + 50'000, "refetch/missing: delay " + std::to_string(c.record.delay_ns));
    fs::RefetchTable table{};
    ck(cuMemcpyDtoH(&table, f.area + offsetof(fs::Area, refetch), sizeof(table)), "read refetch table");
    bool listed = false;
    for (std::uint32_t i = 0; i < table.missing_count && i < fs::kRefetchMissing; ++i)
        listed = listed || (table.missing[i].hash == fs::refetch_kernel_hash("settle_reread") &&
                             table.missing[i].grid_x == 2048);
    expect(listed, "refetch/missing: signature listed");
    std::printf("refetch: reread delay %.4f ms (800-page transfer %.4f ms), chain %.4f ms, missing %u\n",
                a.record.delay_ns / 1e6, t800 / 1e6, b.record.delay_ns / 1e6, table.missing_count);
}

// The model provider's table changes between launches (a new epoch): the
// next launch's delay follows the new latencies, the configuration and the
// page states stay. 512 warps, 4 first touches each.
void run_epoch(Fixture& f)
{
    const Pool slow{200'000, 1'536'000'000'000ULL};
    auto d = f.configure(slow, false, fs::Mode::Apply, {{0, kDataPages}},
                         LatencyTable{0, {5'000}});
    unsigned k = 4;
    std::vector<void*> args{&f.data, &k, &f.out};
    const std::uint64_t pages = 2048;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> steps{
        {5'000, 20'012}, {20'000, 80'012}, {200'000, 800'012}, {5'000, 20'012}};
    std::uint64_t epoch = 1;
    for (const auto& [read_latency, expected_latency] : steps) {
        if (epoch > 1) f.publish(LatencyTable{0, {read_latency}});
        const auto launch = f.launch(RunMode::Apply, "settle_chain", 64, 256, args);
        d.sense_ns = read_latency;  // the table's one class (batch_sense_ns)
        const auto want = fs::settle_delay_latency_ns(d, pages, expected_latency);
        const auto tag = "epoch/" + std::to_string(epoch);
        expect(want == expected_latency, tag + ": latency-bound by construction");
        expect(launch.record.delay_ns == want,
               tag + ": delay " + std::to_string(launch.record.delay_ns) + " != " + std::to_string(want));
        expect(launch.record.pages == pages && launch.record.chain == 4, tag + ": pages and chain");
        std::printf("epoch %llu: read latency %llu ns -> delay %llu ns (GPU %.4f ms)\n",
                    static_cast<unsigned long long>(epoch), static_cast<unsigned long long>(read_latency),
                    static_cast<unsigned long long>(launch.record.delay_ns), launch.gpu_ms);
        json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"epoch\",\"epoch\":" << epoch
             << ",\"read_latency_ns\":" << read_latency << ",\"delay_ns\":" << launch.record.delay_ns
             << ",\"gpu_ms\":" << launch.gpu_ms << "}";
        ++epoch;
    }
}

// Which overlap the settle wait allows (apply mode). The settling thread of
// launch A waits on the GPU clock at the end of A, on A's stream: the host is
// not blocked (cuLaunchKernel returns at once), a kernel on another stream
// runs during the wait, and the next kernel on A's stream starts after it.
void run_overlap(Fixture& f)
{
    const Pool two_ms{2'000'000, 1'536'000'000'000ULL};
    (void)f.configure(two_ms, false, fs::Mode::Apply, {{0, kDataPages}});
    CUfunction settled{}, native{};
    ck(cuModuleGetFunction(&settled, f.settled, "settle_chain"), "settle_chain");
    ck(cuModuleGetFunction(&native, f.native, "settle_chain"), "settle_chain native");
    CUstream other{}, own{};
    ck(cuStreamCreate(&own, CU_STREAM_NON_BLOCKING), "stream");
    ck(cuStreamCreate(&other, CU_STREAM_NON_BLOCKING), "stream");
    CUdeviceptr out2{};
    ck(cuMemAlloc(&out2, std::size_t{64} * 256 * sizeof(unsigned)), "alloc out2");
    unsigned k = 1;
    std::vector<void*> a_args{&f.data, &k, &f.out};
    std::vector<void*> b_args{&f.data, &k, &out2};
    CUevent start{}, a_end{}, b_end{}, c_end{};
    for (auto* e : {&start, &a_end, &b_end, &c_end}) ck(cuEventCreate(e, CU_EVENT_DEFAULT), "event");
    ck(cuCtxSynchronize(), "sync");
    ck(cuEventRecord(start, own), "record");
    ck(cuStreamWaitEvent(other, start, 0), "wait start");
    const auto host_begin = std::chrono::steady_clock::now();
    ck(cuLaunchKernel(settled, 64, 1, 1, 256, 1, 1, 0, own, a_args.data(), nullptr), "launch A");
    const auto host_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - host_begin).count();
    ck(cuEventRecord(a_end, own), "record");
    ck(cuLaunchKernel(native, 64, 1, 1, 256, 1, 1, 0, other, b_args.data(), nullptr), "launch B");
    ck(cuEventRecord(b_end, other), "record");
    ck(cuLaunchKernel(native, 64, 1, 1, 256, 1, 1, 0, own, b_args.data(), nullptr), "launch C");
    ck(cuEventRecord(c_end, own), "record");
    ck(cuCtxSynchronize(), "sync");
    float a_ms = 0, b_ms = 0, c_ms = 0;
    ck(cuEventElapsedTime(&a_ms, start, a_end), "elapsed");
    ck(cuEventElapsedTime(&b_ms, start, b_end), "elapsed");
    ck(cuEventElapsedTime(&c_ms, start, c_end), "elapsed");
    std::printf("overlap: host launch %.3f ms; from A's start: A ends %.3f ms, B (other stream) "
                "%.3f ms, C (A's stream) %.3f ms; delay 2.000 ms\n", host_ms, a_ms, b_ms, c_ms);
    expect(a_ms >= 2.0, "overlap: A waits its 2 ms delay");
    expect(host_ms < 1.0, "overlap: the host does not wait for the delay");
    expect(b_ms < 1.0, "overlap: a kernel on another stream runs during the wait");
    expect(c_ms >= a_ms, "overlap: the next kernel on A's stream starts after the wait");
    json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"overlap\",\"host_launch_ms\":" << host_ms
         << ",\"a_end_ms\":" << a_ms << ",\"b_other_stream_end_ms\":" << b_ms
         << ",\"c_same_stream_end_ms\":" << c_ms << "}";
    for (auto e : {start, a_end, b_end, c_end}) cuEventDestroy(e);
    cuMemFree(out2);
    cuStreamDestroy(other);
    cuStreamDestroy(own);
}

// Keep eight adjacent CUDA pages and their contents fixed. Register each
// separately, with file offsets 0,1,... or 0,8,... to isolate TSV contention.
void run_interleaved()
{
    auto profile = hbfsim::load_profile(std::filesystem::path(__FILE__).parent_path().parent_path()
        .parent_path() / "configs/profiles/arch/a4-interleaved.json");
    Fixture f(read_file(HBFSIM_SETTLE_LIVE_PTX), false, false, {}, false, false, false, true);
    std::vector<std::pair<unsigned, unsigned>> ranges;
    for (unsigned i = 0; i < 8; ++i) ranges.emplace_back(i, 1);
    auto launch = [&](RunMode mode) {
        return f.launch(mode, "settle_waves", 1, 256, {&f.data, &f.out});
    };
    const auto native = launch(RunMode::Native);
    auto check = [&](unsigned stride, std::uint64_t bound) {
        const auto pool = hbfsim::make_arch_pool_image(profile, kGeneration, 0).table.pools[0];
        f.file_page_stride = stride;
        f.configure({pool.read_latency_ns, pool.bandwidth_bytes_per_s, 0, 0, false, pool.stacks},
                    false, fs::Mode::Apply, ranges);
        const auto actual = launch(RunMode::Apply);
        const auto& r = actual.record;
        std::printf("interleaved stride=%u u=%.1f bound=%llu delay=%llu realized=%llu\n",
                    stride, *profile.pools[0].native_tsv_utilization, (unsigned long long)bound,
                    (unsigned long long)r.delay_ns, (unsigned long long)r.realized_ns);
        expect(actual.out == native.out && r.pages == 8, "interleaved: native output and page count");
        expect(r.delay_ns <= bound && r.delay_ns >= bound * 9 / 10 && r.realized_ns >= r.delay_ns,
               "interleaved: selected TSV queue controls the applied delay");
    };
    check(8, 20'342);  // at peak bandwidth, the read latency dominates
    profile.pools[0].bandwidth_bytes_per_s = 32'768'000;  // 1 ms per stack page before HBM
    check(1, 2'020'000);
    check(8, 16'020'000);
    profile.pools[0].native_tsv_utilization = 0;
    check(8, 8'020'000);

    const auto lane = [&](RunMode mode) {
        return f.launch(mode, "settle_lane", 1, 32, {&f.data, &f.out});
    };
    const auto reference = lane(RunMode::Native);
    const auto pool = hbfsim::make_arch_pool_image(profile, kGeneration, 0).table.pools[0];
    f.configure({pool.read_latency_ns, pool.bandwidth_bytes_per_s, 0, 0, false, pool.stacks},
                false, fs::Mode::Apply, {{1, 1}});
    const auto single = lane(RunMode::Apply);
    expect(single.out == reference.out && single.record.pages == 1 &&
               single.record.delay_ns >= 900'000 && single.record.delay_ns <= 1'020'000,
           "interleaved: the settling lane sees another lane's page");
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
        {
            Fixture f(read_file(HBFSIM_SETTLE_LIVE_PTX));
            json << "[";
            const Pool slow{200'000, 1'536'000'000'000ULL};
            const Pool narrow{20'000, 1'000'000'000ULL};
            // A single returning warp owns the whole launch, including the
            // in-range byte counters. Repeated launches reuse the slot format.
            run_case(f, {"one_warp", slow, {{0, kDataPages}}, "settle_chain", 1, 32, 4,
                         4, 4, slow_delay(4, 4)});
            // Latency-bound: 512 warps, 4 first touches each.
            run_case(f, {"chain4", slow, {{0, kDataPages}}, "settle_chain", 64, 256, 4,
                         2048, 4, slow_delay(4, 2048)});
            // Bandwidth-bound: 1,024 pages at 4,096 ns each.
            run_case(f, {"bandwidth", narrow, {{0, kDataPages}}, "settle_chain", 128, 256, 1,
                         1024, 1, 20'000 + 1024ULL * 4096});
            // 32 warps share each page: each page counted once.
            run_case(f, {"shared", slow, {{0, kDataPages}}, "settle_shared", 512, 256, 0,
                         128, 1, slow_delay(1, 128)});
            // The access-cost K1 shape: 4,096 warps, one first touch each.
            run_case(f, {"wide", slow, {{0, kDataPages}}, "settle_chain", 512, 256, 1,
                         4096, 1, slow_delay(1, 4096)});
            {
                // More blocks than fit at once: each later wave touches new
                // pages after the earlier one ended and waits again, as a
                // warp would on the device. 16,384 warps of 1,024-thread
                // blocks, one page each. The chain is the warp chain times
                // the waves of an even split of the blocks over the SMs at
                // the SM thread and block limits; it must not depend on how
                // the scheduler happened to spread the blocks.
                CUfunction waves{};
                ck(cuModuleGetFunction(&waves, f.settled, "settle_waves"), "settle_waves");
                int per_sm = 0, sms = 0;
                CUdevice device{};
                ck(cuCtxGetDevice(&device), "device");
                // Registers and shared memory do not limit this kernel below
                // one 1,024-thread block per SM, so the occupancy equals the
                // thread limit the settle rule uses.
                ck(cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, waves, 1024, 0), "occupancy");
                ck(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "sms");
                int settled_regs = 0;
                ck(cuFuncGetAttribute(&settled_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, waves), "regs");
                std::printf("waves: settled kernel %d registers\n", settled_regs);
                std::fflush(stdout);
                if (per_sm == 0) throw std::runtime_error("settle_waves: no 1,024-thread block fits an SM");
                const std::uint64_t blocks = 512;
                const std::uint64_t resident = static_cast<std::uint64_t>(per_sm) * sms;
                const std::uint64_t waves_n = (blocks + resident - 1) / resident;
                std::printf("waves: %d blocks per SM, %d SMs, %llu waves\n", per_sm, sms,
                            static_cast<unsigned long long>(waves_n));
                Case c{"waves", slow, {{0, kAllocatedPages}}, "settle_waves", 512, 1024, 0,
                       16384, waves_n, slow_delay(waves_n, 16384)};
                run_case(f, c);
            }
            {
                // Shared memory limits the blocks per SM below the thread
                // limit: 2,048 blocks of 256 threads with 30 KiB of dynamic
                // shared memory each, one page per warp. The waves follow the
                // driver's occupancy for that block size and shared memory.
                CUfunction waves{};
                ck(cuModuleGetFunction(&waves, f.settled, "settle_waves"), "settle_waves");
                int per_sm = 0, sms = 0, sm_threads = 0;
                CUdevice device{};
                ck(cuCtxGetDevice(&device), "device");
                const std::uint32_t smem = 30 * 1024;
                ck(cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, waves, 256, smem), "occupancy");
                ck(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "sms");
                ck(cuDeviceGetAttribute(&sm_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, device), "threads");
                const std::uint64_t blocks = 2048;
                const std::uint64_t resident = static_cast<std::uint64_t>(per_sm) * sms;
                const std::uint64_t waves_n = (blocks + resident - 1) / resident;
                std::printf("waves_smem: %d blocks per SM (thread limit %d), %d SMs, %llu waves\n", per_sm,
                            sm_threads / 256, sms, static_cast<unsigned long long>(waves_n));
                expect(per_sm < sm_threads / 256, "waves_smem: shared memory must bind below the thread limit");
                Case c{"waves_smem", slow, {{0, kAllocatedPages}}, "settle_waves", 2048, 256, 0,
                       16384, waves_n, slow_delay(waves_n, 16384), 0, smem};
                run_case(f, c);
            }
            {
                // Registers limit the blocks per SM below the thread limit:
                // 2,048 blocks of 256 threads, one page per warp, with the
                // register count of the native kernel (the pass reads it with
                // ptxas). The waves follow the driver's occupancy of the
                // native kernel.
                CUfunction native_regs{};
                ck(cuModuleGetFunction(&native_regs, f.native, "settle_waves_regs"), "settle_waves_regs");
                int per_sm = 0, sms = 0, sm_threads = 0, regs = 0;
                CUdevice device{};
                ck(cuCtxGetDevice(&device), "device");
                ck(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, native_regs), "regs");
                ck(cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, native_regs, 256, 0), "occupancy");
                ck(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "sms");
                ck(cuDeviceGetAttribute(&sm_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, device), "threads");
                const std::uint64_t blocks = 2048;
                const std::uint64_t resident = static_cast<std::uint64_t>(per_sm) * sms;
                const std::uint64_t waves_n = (blocks + resident - 1) / resident;
                std::printf("waves_regs: %d registers, %d blocks per SM (thread limit %d), %d SMs, %llu waves\n",
                            regs, per_sm, sm_threads / 256, sms, static_cast<unsigned long long>(waves_n));
                expect(per_sm < sm_threads / 256, "waves_regs: registers must bind below the thread limit");
                Case c{"waves_regs", slow, {{0, kAllocatedPages}}, "settle_waves_regs", 2048, 256, 0,
                       16384, waves_n, slow_delay(waves_n, 16384)};
                run_case(f, c);
            }
            {
                // Blocks that read nothing (they return at once, like the
                // padding blocks of fused_moe) do not form waves: 512 blocks
                // of 1,024 threads, only the first 300 read (one page per
                // warp). One block per SM by the thread limit: 300 busy
                // blocks take 2 waves, not the 3 of the whole grid.
                CUfunction idle{};
                ck(cuModuleGetFunction(&idle, f.native, "settle_waves_idle"), "settle_waves_idle");
                int per_sm = 0, sms = 0;
                CUdevice device{};
                ck(cuCtxGetDevice(&device), "device");
                ck(cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, idle, 1024, 0), "occupancy");
                ck(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "sms");
                const std::uint64_t active = 300;
                const std::uint64_t resident = static_cast<std::uint64_t>(per_sm) * sms;
                const std::uint64_t waves_n = (active + resident - 1) / resident;
                std::printf("waves_idle: %d blocks per SM, %d SMs, %llu busy blocks, %llu waves\n", per_sm,
                            sms, static_cast<unsigned long long>(active),
                            static_cast<unsigned long long>(waves_n));
                // k carries the number of busy blocks (kernel argument).
                Case c{"waves_idle", slow, {{0, kAllocatedPages}}, "settle_waves_idle", 512, 1024,
                       static_cast<std::uint32_t>(active), active * 32, waves_n, slow_delay(waves_n, active * 32)};
                run_case(f, c);
            }
            // Pages in the hull that belong to no range are not counted.
            run_case(f, {"gap", slow, {{0, 1024}, {2048, 1024}}, "settle_chain", 64, 256, 4,
                         1024, 4, slow_delay(4, 1024)});
            // Model provider, latency per page: pages alternate 5 / 20 us
            // (2 classes, shift 0); each warp claims 4 consecutive pages, so
            // every warp sums 5 + 20 + 5 + 20 = 50 us (the fixed rule would
            // charge 4 x the pool's 200 us).
            {
                Case c{"per_page", slow, {{0, kDataPages}}, "settle_chain", 64, 256, 4,
                       2048, 4, 50'012};
                c.latency = LatencyTable{0, {5'000, 20'000}};
                c.latency_ns = 50'012;
                run_case(f, c);
            }
            // Classes in blocks of 4 pages (shift 2): warp w's 4 pages are
            // all of class w & 1, so even warps sum 20 us and odd warps 80 us;
            // the launch charges the largest warp, 80 us.
            {
                Case c{"class_blocks", slow, {{0, kDataPages}}, "settle_chain", 64, 256, 4,
                       2048, 4, 80'012};
                c.latency = LatencyTable{2, {5'000, 20'000}};
                c.latency_ns = 80'012;
                run_case(f, c);
            }
            run_epoch(f);
            run_reread(f);
            run_late_wave(f);
            run_overlap_bandwidth(f);
            run_wait_cap(f);
            run_overlap(f);
        }
        {
            // L2 eviction priority of HBF reads (TransformRequest::l2_priority
            // "last"): the hinted loads give the native output and the same
            // delays (the hint changes caching, not the model).
            Fixture f(read_file(HBFSIM_SETTLE_LIVE_PTX), false, false, "last");
            const Pool slow{200'000, 1'536'000'000'000ULL};
            const Pool narrow{20'000, 1'000'000'000ULL};
            run_case(f, {"l2last_chain4", slow, {{0, kDataPages}}, "settle_chain", 64, 256, 4,
                         2048, 4, slow_delay(4, 2048)});
            run_case(f, {"l2last_bandwidth", narrow, {{0, kDataPages}}, "settle_chain", 128, 256, 1,
                         1024, 1, 20'000 + 1024ULL * 4096});
            run_case(f, {"l2last_gap", slow, {{0, 1024}, {2048, 1024}}, "settle_chain", 64, 256, 4,
                         1024, 4, slow_delay(4, 1024)});
        }
        run_interleaved();
        run_refetch();
        run_request_bandwidth(read_file(HBFSIM_SETTLE_LIVE_PTX));
        json << "]";
        cuCtxDestroy(context);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
    if (json_path) {
        std::ofstream(json_path) << "{\"schema\":\"hbfsim.settle_live.v1\",\"cases\":" << json.str()
                                 << ",\"failures\":" << failures << "}\n";
    }
    std::printf("{\"status\":\"%s\",\"failures\":%d}\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}