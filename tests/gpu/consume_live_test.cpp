// GPU check of FAST settle with the consume-point wait
// (TransformRequest::fast_consume): plain kernels run natively and after the
// PTX pass, against the hand-built settle fixture. The warp must wait for a
// page where the data is first needed, not where the copy or load is issued:
//   pair      two pages copied in one commit group: one page service, not two
//   overlap   a copy, then independent work, then the wait: service - work
//   load      an ordinary load, independent straight-line work, then the use
//   pipeline  prefetch distance 1 over k pages: about k/2 services, not k
//   bandwidth 1,024 first touches on a narrow pool: pages x transfer (queue)
// Zero-injected runs do the bookkeeping without the wait; the settle record
// of every launch carries the settle rule's delay, never applied.
// The computed-stall variant (--slack: fast_consume_slack) runs the same
// cases: the kernel never waits, it adds the time each wait point would have
// waited to a per-thread stall, and the settle step applies the launch's
// stall after the kernel; apply - zero must match the same expectations.
// Run: flock <lock> <build>/tests/gpu/consume_live_test [--json FILE]
// Exit 0 pass, 1 fail, 77 no CUDA device.
#include "settle_live_fixture.hpp"

#include <algorithm>

namespace {

using namespace settle_live;
namespace fs = hbfsim::fast_settle;

int failures = 0;
bool slack_mode = false;
bool ready_mode = false;  // --ready: the in-kernel wait for page ready times
bool long_only = false;  // --long-only: only the 5 s case
std::ostringstream json;

void expect(bool ok, const std::string& what)
{
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct Case {
    const char* name;
    Pool pool;
    const char* kernel;
    std::uint32_t blocks, threads;
    unsigned argument;   // ns of independent work, or k; ~0u: no argument
    double expected_ms;  // added time (apply - zero) the consume wait must give
    std::uint64_t settle_pages;
    LatencyTable latency{};  // empty: the fixed provider (the pool's latency)
};

double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void run_case(Fixture& f, const Case& c, double expected_ms)
{
    unsigned argument = c.argument;
    std::vector<void*> args = c.argument != ~0u ? std::vector<void*>{&f.data, &argument, &f.out}
                                                 : std::vector<void*>{&f.data, &f.out};
    const auto native = f.launch(RunMode::Native, c.kernel, c.blocks, c.threads, args);
    std::vector<double> native_ms, ms[2];
    for (int r = 0; r < 3; ++r)
        native_ms.push_back(f.launch(RunMode::Native, c.kernel, c.blocks, c.threads, args).gpu_ms);
    std::uint64_t rule_ns = 0;
    for (int zero = 1; zero >= 0; --zero) {
        (void)f.configure(c.pool, zero == 1, fs::Mode::Apply, {{0, kDataPages}}, c.latency);
        for (int r = 0; r < 3; ++r) {
            const auto last = f.launch(zero ? RunMode::Zero : RunMode::Apply, c.kernel, c.blocks,
                                       c.threads, args);
            const auto tag = std::string(c.name) + (zero ? "/zero/" : "/apply/") + std::to_string(r);
            expect(last.out == native.out, tag + ": output equals native");
            // The settle step marks a launch applied only when it waited a
            // non-zero delay (a slack launch whose waits were all hidden
            // computes 0 and waits nothing).
            expect(last.record.applied ==
                       (slack_mode && zero == 0 && last.record.delay_ns != 0 ? 1U : 0U),
                   tag + ": applied flag (slack applies its computed stall; the wait variant never applies)");
            expect(last.record.pages == c.settle_pages,
                   tag + ": pages " + std::to_string(last.record.pages) + " != " +
                       std::to_string(c.settle_pages));
            rule_ns = last.record.delay_ns;
            ms[zero].push_back(last.gpu_ms);
        }
    }
    const double zero_ms = median(ms[1]), apply_ms = median(ms[0]);
    const double added = apply_ms - zero_ms;
    // The wait variant: a warp that reads a page another warp is fetching
    // does not wait for it (docs/perf/fast-consume.md, known limit), so a
    // shared page can be charged less than one service; only the upper
    // bound holds there.
    // The in-kernel wait for ready times (--ready) has no such limit.
    const double low = (!slack_mode && !ready_mode && std::string(c.name) == "reread") ? -1.0
                                                                          : 0.85 * expected_ms - 0.02;
    expect(added >= low && added <= 1.15 * expected_ms + 0.03,
           std::string(c.name) + ": apply - zero = " + std::to_string(added) + " ms, expected " +
               std::to_string(expected_ms) + " ms");
    std::printf("%-10s native %.4f zero %.4f apply %.4f ms; added %.4f expected %.4f; record delay %.4f ms\n",
                c.name, median(native_ms), zero_ms, apply_ms, added, expected_ms, rule_ns / 1e6);
    json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"" << c.name << "\",\"native_ms\":"
         << median(native_ms) << ",\"zero_ms\":" << zero_ms << ",\"apply_ms\":" << apply_ms
         << ",\"added_ms\":" << added << ",\"expected_ms\":" << expected_ms
         << ",\"settle_rule_ms\":" << rule_ns / 1e6 << "}";
}

// The model provider's table changes between launches (a new epoch): the
// consume wait / computed stall of the next launch follows the new latency.
// Pair kernel (one service per warp), pool latency 1 ms (what the fixed
// provider would charge), table latencies 50 / 150 / 400 us.
void run_epoch(Fixture& f)
{
    const Pool pool{1'000'000, 1'536'000'000'000ULL};
    std::vector<void*> args{&f.data, &f.out};
    const auto native = f.launch(RunMode::Native, "consume_pair", 64, 256, args);
    (void)f.configure(pool, true, fs::Mode::Apply, {{0, kDataPages}}, LatencyTable{0, {50'000}});
    std::vector<double> z;
    for (int r = 0; r < 3; ++r) z.push_back(f.launch(RunMode::Zero, "consume_pair", 64, 256, args).gpu_ms);
    const double zero_ms = median(z);
    (void)f.configure(pool, false, fs::Mode::Apply, {{0, kDataPages}}, LatencyTable{0, {50'000}});
    int epoch = 1;
    for (std::uint64_t latency : {50'000ULL, 150'000ULL, 400'000ULL}) {
        if (epoch > 1) f.publish(LatencyTable{0, {latency}});
        std::vector<double> a;
        for (int r = 0; r < 3; ++r) {
            const auto last = f.launch(RunMode::Apply, "consume_pair", 64, 256, args);
            expect(last.out == native.out, "epoch: output equals native");
            a.push_back(last.gpu_ms);
        }
        const double added = median(a) - zero_ms, want = latency / 1e6;
        expect(added >= 0.85 * want - 0.02 && added <= 1.15 * want + 0.03,
               "epoch/" + std::to_string(epoch) + ": apply - zero = " + std::to_string(added) +
                   " ms, expected " + std::to_string(want) + " ms");
        std::printf("epoch %d: read latency %.3f ms -> added %.4f ms\n", epoch, want, added);
        json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"epoch\",\"epoch\":" << epoch
             << ",\"read_latency_ns\":" << latency << ",\"added_ms\":" << added << "}";
        ++epoch;
    }
}

// A wait longer than 2^32 ns (about 4.295 s): the consume-wait target and
// the computed stall are 64-bit, so a 5 s page read adds 5 s, not a value
// wrapped or clipped at 32 bits. One warp, one pair (one service).
void run_long(Fixture& f)
{
    const Pool pool{5'000'000'000ULL, 1'536'000'000'000ULL};
    std::vector<void*> args{&f.data, &f.out};
    const auto native = f.launch(RunMode::Native, "consume_pair", 1, 32, args);
    (void)f.configure(pool, true, fs::Mode::Apply, {{0, kDataPages}});
    const auto zero = f.launch(RunMode::Zero, "consume_pair", 1, 32, args);
    (void)f.configure(pool, false, fs::Mode::Apply, {{0, kDataPages}});
    const auto apply = f.launch(RunMode::Apply, "consume_pair", 1, 32, args);
    expect(apply.out == native.out, "long: output equals native");
    const double added = apply.gpu_ms - zero.gpu_ms;
    expect(added >= 4'990.0 && added <= 5'050.0,
           "long: apply - zero = " + std::to_string(added) + " ms, expected 5000 ms (a 5 s read)");
    if (slack_mode) {
        // 5 s less the few ns of the warp's own work between claim and use.
        expect(apply.record.delay_ns >= 4'999'000'000ULL && apply.record.delay_ns <= 5'010'000'000ULL,
               "long: computed stall " + std::to_string(apply.record.delay_ns) + " ns, expected 5 s");
    }
    std::printf("long: read latency 5 s -> added %.4f ms, record delay %.4f ms\n", added,
                apply.record.delay_ns / 1e6);
    json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"long\",\"added_ms\":" << added
         << ",\"delay_ns\":" << apply.record.delay_ns << "}";
}

}  // namespace

int main(int argc, char** argv)
{
    const char* json_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--json" && i + 1 < argc) json_path = argv[++i];
        if (std::string(argv[i]) == "--slack") slack_mode = true;
        if (std::string(argv[i]) == "--ready") ready_mode = true;
        if (std::string(argv[i]) == "--long-only") long_only = true;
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
            const auto ptx = read_file(HBFSIM_CONSUME_LIVE_PTX);
            Fixture f(ready_mode ? Fixture::wait_request(ptx)
                                 : Fixture::build_request(ptx, true, slack_mode, {}, false, false, false, false));
            expect(f.waits == ready_mode, "the module has the requested mode " + f.refusal);
            std::printf("mode: %s\n", ready_mode   ? "wait for the page's ready time"
                                      : slack_mode ? "slack (computed stall)"
                                                   : "wait (consume point)");
            json << "[";
            const Pool slow{200'000, 1'536'000'000'000ULL};
            const Pool narrow{20'000, 1'000'000'000ULL};
            const double L = 0.2;
            if (long_only) {
                run_long(f);
                json << "]";
                std::printf("{\"status\":\"%s\",\"failures\":%d}\n", failures == 0 ? "PASS" : "FAIL", failures);
                cuCtxDestroy(context);
                return failures == 0 ? 0 : 1;
            }
            if (!slack_mode) {
                // Check the per-lane completion, not just the kernel runtime.
                for (const unsigned lanes : {19U, 32U}) {
                    f.configure(slow, false, fs::Mode::Apply, {{0, 1}});
                    const auto peers = f.launch(RunMode::Apply, "consume_page_peers", 1, lanes,
                                                {&f.data, &f.out});
                    expect(peers.record.pages == 1 && peers.accounting.service_requests == 1 &&
                               peers.accounting.in_range_intersection_bytes == lanes * 16,
                           "shared page: one request for all lanes");
                    expect(*std::min_element(peers.out.begin(), peers.out.end()) >= 180'000,
                           "shared page: all lanes wait at least 90% of 200 us");
                }
            }
            // 512 warps, two first touches each in one group: one service.
            run_case(f, {"pair", slow, "consume_pair", 64, 256, ~0u, L, 1024}, L);
            // Independent work of 150 us between copy and wait: 50 us left.
            run_case(f, {"overlap", slow, "consume_overlap", 64, 256, 150'000, 0, 512}, L - 0.15);
            {
                // Ordinary load, straight-line sleeps between load and use;
                // the sleep length is measured from the native kernel.
                unsigned none = 0, ns = 150'000;
                std::vector<void*> a0{&f.data, &none, &f.out}, a1{&f.data, &ns, &f.out};
                std::vector<double> t0, t1;
                for (int r = 0; r < 3; ++r) {
                    t0.push_back(f.launch(RunMode::Native, "consume_load", 64, 256, a0).gpu_ms);
                    t1.push_back(f.launch(RunMode::Native, "consume_load", 64, 256, a1).gpu_ms);
                }
                const double work = median(t1) - median(t0);
                expect(work >= 0.14 && work <= 0.16,
                       "load: independent work must leave 40-60 us of service");
                std::printf("load: independent work %.4f ms\n", work);
                run_case(f, {"load", slow, "consume_load", 64, 256, ns, 0, 512},
                         std::max(0.0, L - work));
            }
            // Prefetch distance 1 over 4 pages: pages 0 and 1 arrive at L,
            // pages 2 and 3 at 2L (settle's rule charges 4L).
            run_case(f, {"pipeline", slow, "consume_pipeline", 64, 256, 4, 0, 2048}, 2 * L);
            // 512 pages on a 1 GB/s pool: 4,096 ns each through the queue.
            run_case(f, {"bandwidth", narrow, "consume_pair", 32, 256, ~0u, 0, 512}, 512 * 0.004096);
            if (ready_mode) {
                // Seven of eight warps read pages that are in HBM: only the
                // others' pages take the pool's bandwidth.
                std::vector<void*> args{&f.data, &f.out};
                std::vector<std::uint64_t> hbm;
                for (std::uint64_t page = 0; page < 512; ++page)
                    if (page / 2 % 8 != 5) hbm.push_back(page);
                const auto native = f.launch(RunMode::Native, "consume_pair", 32, 256, args);
                double ms[2];
                for (int zero = 1; zero >= 0; --zero) {
                    (void)f.configure(narrow, zero == 1, fs::Mode::Apply, {{0, kDataPages}});
                    f.place_in_hbm(hbm);
                    std::vector<double> runs;
                    for (int r = 0; r < 3; ++r) {
                        const auto l = f.launch(zero ? RunMode::Zero : RunMode::Apply, "consume_pair", 32, 256, args);
                        expect(l.out == native.out && l.record.pages == 64, "hbm: output and pages");
                        runs.push_back(l.gpu_ms);
                    }
                    ms[zero] = median(runs);
                }
                const double added = ms[0] - ms[1], expected = 64 * 0.004096;
                std::printf("hbm        64 of 512 pages in HBF: added %.4f ms, expected %.4f\n", added, expected);
                expect(added >= 0.85 * expected && added <= 1.15 * expected + 0.03,
                       "hbm: pages in HBM take no turns, added " + std::to_string(added) + " ms");
            }
            // Per-page latency (model provider, 2 classes, shift 0): page 2w
            // is 50 us, page 2w+1 150 us; the pair's wait is the slower page,
            // 150 us, not the pool's 1 ms (the fixed provider's charge).
            {
                const Pool pool{1'000'000, 1'536'000'000'000ULL};
                Case c{"per_page", pool, "consume_pair", 64, 256, ~0u, 0, 1024};
                c.latency = LatencyTable{0, {50'000, 150'000}};
                run_case(f, c, 0.15);
            }
            run_epoch(f);
            // Every block copies the same 16 pages, 4,096 blocks (several
            // waves): only the first wave waits, one service in all.
            run_case(f, {"reread", slow, "consume_reread", 4096, 256, ~0u, 0, 16}, L);
            if (ready_mode) {
                // Two independent loads of pages with different latencies.
                // Every use waits for its own load. With
                // HBFSIM_FAST_LOAD_WAIT=together the first use of either waits
                // for both, and a branch between the loads puts one read
                // behind the other.
                const bool each = hbfsim::fast_impl::each_load_from_environment();
                const auto stamps = [&](const char* kernel, std::vector<std::uint64_t> latency, std::vector<void*> args) {
                    (void)f.configure({1'000'000, 1'536'000'000'000ULL}, false, fs::Mode::Apply, {{0, kDataPages}},
                                      LatencyTable{0, std::move(latency)});
                    (void)f.launch(RunMode::Apply, kernel, 1, 32, args);
                    const auto l = f.launch(RunMode::Apply, kernel, 1, 32, args);
                    expect(l.record.pages == 2, std::string(kernel) + ": two pages");
                    std::printf("%s: first use %u ns, second %u ns\n", kernel, l.out[0], l.out[31]);
                    return std::pair{l.out[0] / 1000.0, l.out[31] / 1000.0};
                };
                std::vector<void*> args{&f.data, &f.out};
                for (const bool reverse : {false, true}) {
                    const auto* kernel = reverse ? "consume_two_reverse" : "consume_two";
                    const std::vector<std::uint64_t> quick_first = reverse ? std::vector<std::uint64_t>{300'000, 50'000}
                                                                           : std::vector<std::uint64_t>{50'000, 300'000};
                    auto [first, second] = stamps(kernel, quick_first, args);
                    expect(each ? first >= 48 && first <= 80 : first >= 295, std::string(kernel) + ": the first use waits for " +
                               (each ? "its own load" : "both loads"));
                    expect(second >= 295 && second <= 330, std::string(kernel) + ": the second use waits for the slow load");
                    std::tie(first, second) = stamps(kernel, {quick_first[1], quick_first[0]}, args);
                    expect(first >= 295 && second <= 330, std::string(kernel) + ": the slow load first");
                }
                unsigned both = 1;
                const auto [first, second] = stamps("consume_two_branch", {200'000, 200'000}, {&f.data, &both, &f.out});
                expect(first >= 195 && (each ? second >= 195 && second <= 230 : second >= 395),
                       each ? "a branch leaves the reads side by side" : "a branch waits for the read before it");
            }
            if (ready_mode) {
                // Warps whose lanes wait for different claims must not lose
                // each other (a warp that does hangs the launch).
                unsigned steps = 64;
                std::vector<void*> args{&f.data, &steps, &f.out};
                const auto native = f.launch(RunMode::Native, "consume_straddle", 1024, 256, args);
                (void)f.configure({20'000, 1'536'000'000'000ULL}, false, fs::Mode::Apply, {{0, kDataPages}});
                double ms = 0;
                for (int i = 0; i < 100; ++i) {
                    const auto l = f.launch(RunMode::Apply, "consume_straddle", 1024, 256, args);
                    expect(l.out == native.out && l.record.pages == steps + 1, "straddle: output and pages");
                    ms = l.gpu_ms;
                }
                std::printf("straddle   %u steps of 0.02 ms: %.4f ms\n", steps, ms);
                expect(ms >= steps * 0.02 && ms <= steps * 0.023, "straddle: one latency per step");
            }
            run_long(f);
            json << "]";
        }
        cuCtxDestroy(context);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
    if (json_path) {
        std::ofstream(json_path) << "{\"schema\":\"hbfsim.consume_live.v1\",\"cases\":" << json.str()
                                 << ",\"failures\":" << failures << "}\n";
    }
    std::printf("{\"status\":\"%s\",\"failures\":%d}\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}