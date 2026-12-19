// GPU check of the FAST settle modules on a latency-bound dependent chain
// (tests/gpu/chain_live_kernels.cu: one warp, every load on its own 4 KiB
// page, its address taken from the previous load). The GPU L2 is flushed
// before every launch, so every hop reads device memory (about 0.4 us).
//
// Expected modeled time of a chain of H hops at read latency L: the kernel's
// fixed part c plus H x max(L, d), d the native time of one hop: a hop of the
// modeled tier takes L, which replaces the device load the native hop waits
// for; it is not added to it. c and d come from native runs of 128 and 512
// hops (c + H d). Checked here:
//   cost      instrumented with no delay injected: the time each hop adds
//             to the native hop (slope from 128 to 512 hops) stays below a
//             bound per mode (max_added_per_hop; see there);
//   device    the modeled time at L = 2 us and 8 us (128 hops) is within 10 %
//             (+ 0.01 ms) of c + H max(L, d) (consume-point wait and computed
//             stall; the settle rule adds its charge to the kernel's own run
//             by definition and is not checked here);
//   host      the same with the data in pinned host memory read over PCIe
//             (d about 1 us): the time the real load takes is part of the
//             modeled hop, not added to it;
// and in every run: outputs equal native, one charge per page per launch.
// Run: flock <lock> <build>/tests/gpu/chain_live_test --mode wait|slack|settle [--json FILE]
// Exit 0 pass, 1 fail, 77 no CUDA device.
#include "settle_live_fixture.hpp"

#include <algorithm>

namespace {

using namespace settle_live;
namespace fs = hbfsim::fast_settle;

int failures = 0;
std::string mode = "wait";
std::ostringstream json;

void expect(bool ok, const std::string& what)
{
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

constexpr std::size_t kFlushBytes = std::size_t{256} << 20;
constexpr int kRepeats = 5;
// Largest time an instrumented hop may add to the native hop, as a fraction
// of the native hop d (no delay injected). Before the dependent-chain fixes a
// hop added 1.33 d (settle rule), 1.42 d (computed stall) and 3.03 d
// (consume-point wait); after them 0.27 d, 0.55 d and 1.73 d (RTX PRO 6000,
// docs/perf/fast-timing-modes.md, "Dependent chains"). The bounds guard that
// gain with room for run-to-run noise. The goal of a quarter of d is not
// reached: the claim is an atomic on the page's state word, which a cold L2
// (flushed here) serves about 0.1 us slower than the load itself, and the
// wait variant reserves the pool queue with a second atomic.
double max_added_per_hop()
{
    if (mode == "settle") return 0.45;
    if (mode == "slack") return 0.75;
    return 2.2;
}

struct Chain {
    Fixture& f;
    CUdeviceptr flush{};
    explicit Chain(Fixture& fixture) : f(fixture)
    {
        ck(cuMemAlloc(&flush, kFlushBytes), "alloc flush buffer");
    }
    ~Chain() { cuMemFree(flush); }
    // Median launch time of kRepeats launches, the GPU L2 flushed before each.
    std::pair<double, Launch> run(RunMode m, unsigned hops, const std::vector<unsigned>* reference,
                                  const std::string& tag)
    {
        std::vector<double> t;
        Launch last{};
        for (int i = 0; i < kRepeats; ++i) {
            ck(cuMemsetD32(flush, static_cast<unsigned>(i + 1), kFlushBytes / 4), "flush L2");
            ck(cuCtxSynchronize(), "synchronize");
            std::vector<void*> args{&f.data, &hops, &f.out};
            last = f.launch(m, "chain_c1", 1, 32, args);
            t.push_back(last.gpu_ms);
            if (reference != nullptr) {
                expect(last.out == *reference, tag + ": output equals native");
            }
            if (m != RunMode::Native) {
                expect(last.record.pages == hops, tag + ": pages " + std::to_string(last.record.pages) +
                                                      " != " + std::to_string(hops) +
                                                      " (one charge per page per launch)");
            }
        }
        return {median(t), last};
    }
};

struct Native {
    double c, d, t128;
    std::vector<unsigned> out128, out512;
};

Native measure_native(Chain& chain, const std::string& where)
{
    auto a = chain.run(RunMode::Native, 128, nullptr, where + "/native/128");
    auto b = chain.run(RunMode::Native, 512, nullptr, where + "/native/512");
    Native n{};
    n.d = (b.first - a.first) / 384.0;
    n.c = a.first - 128.0 * n.d;
    n.t128 = a.first;
    n.out128 = a.second.out;
    n.out512 = b.second.out;
    std::printf("%s native: 128 hops %.4f ms, 512 hops %.4f ms; hop %.1f ns, fixed %.4f ms\n", where.c_str(),
                a.first, b.first, n.d * 1e6, n.c);
    return n;
}

void check_cost(Chain& chain, const Native& n)
{
    const Pool pool{2'000, 1'536'000'000'000ULL};
    (void)chain.f.configure(pool, true, fs::Mode::Apply, {{0, kAllocatedPages}});
    const auto a = chain.run(RunMode::Zero, 128, &n.out128, "cost/zero/128");
    const auto b = chain.run(RunMode::Zero, 512, &n.out512, "cost/zero/512");
    const double hop = (b.first - a.first) / 384.0;
    const double added = hop - n.d;
    expect(added <= max_added_per_hop() * n.d,
           "cost: an instrumented hop adds " + std::to_string(added * 1e6) + " ns to the native " +
               std::to_string(n.d * 1e6) + " ns (limit " + std::to_string(max_added_per_hop() * n.d * 1e6) +
               " ns)");
    std::printf("cost (%s): zero 128 hops %.4f ms, 512 hops %.4f ms; hop %.1f ns, added %.1f ns per hop\n",
                mode.c_str(), a.first, b.first, hop * 1e6, added * 1e6);
    json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"cost\",\"native_hop_ns\":" << n.d * 1e6
         << ",\"zero_hop_ns\":" << hop * 1e6 << ",\"added_per_hop_ns\":" << added * 1e6
         << ",\"zero_128_ms\":" << a.first << ",\"zero_512_ms\":" << b.first << "}";
}

void check_modeled(Chain& chain, const Native& n, const std::string& where, std::uint64_t latency_ns)
{
    const Pool pool{latency_ns, 1'536'000'000'000ULL};
    (void)chain.f.configure(pool, false, fs::Mode::Apply, {{0, kAllocatedPages}});
    const auto tag = where + "/" + std::to_string(latency_ns) + "ns";
    const auto a = chain.run(RunMode::Apply, 128, &n.out128, tag);
    const double L = latency_ns / 1e6;
    const double expected = n.c + 128.0 * std::max(L, n.d);
    const double error = (a.first - expected) / expected;
    expect(std::abs(a.first - expected) <= 0.10 * expected + 0.01,
           tag + ": modeled " + std::to_string(a.first) + " ms, expected " + std::to_string(expected) +
               " ms = fixed + 128 x max(L, native hop) (" + std::to_string(100 * error) + " %)");
    std::printf("%s (%s): L %.1f us, 128 hops: modeled %.4f ms, expected %.4f ms (%+.1f %%), native %.4f ms, "
                "record delay %.4f ms\n",
                where.c_str(), mode.c_str(), L * 1e3, a.first, expected, 100 * error, n.t128,
                a.second.record.delay_ns / 1e6);
    json << (json.tellp() > 1 ? "," : "") << "{\"case\":\"" << where << "\",\"latency_ns\":" << latency_ns
         << ",\"modeled_ms\":" << a.first << ",\"expected_ms\":" << expected << ",\"native_ms\":" << n.t128
         << ",\"native_hop_ns\":" << n.d * 1e6 << ",\"error\":" << error << "}";
}

}  // namespace

int main(int argc, char** argv)
{
    const char* json_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--json" && i + 1 < argc) json_path = argv[++i];
        if (std::string(argv[i]) == "--mode" && i + 1 < argc) mode = argv[++i];
    }
    if (mode != "wait" && mode != "slack" && mode != "settle") {
        std::fprintf(stderr, "--mode must be wait, slack or settle\n");
        return 2;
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
    CUdeviceptr host_device{};
    void* host = nullptr;
    try {
        CUdevice device{};
        CUcontext context{};
        ck(cuDeviceGet(&device, 0), "device");
        ck(cuCtxCreate(&context, nullptr, 0, device), "context");
        {
            Fixture f(read_file(HBFSIM_CHAIN_LIVE_PTX), mode != "settle", mode == "slack");
            Chain chain(f);
            json << "[";
            std::printf("mode: %s\n", mode.c_str());
            const auto device_native = measure_native(chain, "device");
            check_cost(chain, device_native);
            if (mode != "settle") {
                for (std::uint64_t latency : {2'000ULL, 8'000ULL}) check_modeled(chain, device_native, "device", latency);
                // The same chain with its data in pinned host memory.
                const std::size_t bytes = std::size_t{kAllocatedPages} * kPage;
                ck(cuMemHostAlloc(&host, bytes, CU_MEMHOSTALLOC_DEVICEMAP), "alloc host data");
                ck(cuMemcpyDtoH(host, f.data, bytes), "copy data to host");
                ck(cuMemHostGetDevicePointer(&host_device, host, 0), "host data pointer");
                const auto device_data = f.data;
                f.data = host_device;
                try {
                    const auto host_native = measure_native(chain, "host");
                    for (std::uint64_t latency : {2'000ULL, 4'000ULL}) check_modeled(chain, host_native, "host", latency);
                } catch (...) {
                    f.data = device_data;
                    throw;
                }
                f.data = device_data;
            }
            json << "]";
        }
        if (host != nullptr) cuMemFreeHost(host);
        cuCtxDestroy(context);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
    if (json_path) {
        std::ofstream(json_path) << "{\"schema\":\"hbfsim.chain_live.v1\",\"mode\":\"" << mode
                                 << "\",\"cases\":" << json.str() << ",\"failures\":" << failures << "}\n";
    }
    std::printf("{\"status\":\"%s\",\"failures\":%d}\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
