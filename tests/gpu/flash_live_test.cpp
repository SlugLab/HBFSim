// GPU check of the flash effects of the FAST claims (hbfsim/fast_flash.hpp):
// the trace of claims and ready times must follow the header's arithmetic,
// and the kernel must wait for the last ready page.
// Exit 0 pass, 1 fail, 77 no CUDA device.
#include "settle_live_fixture.hpp"

#include <algorithm>
#include <array>
#include <memory>

namespace {
using namespace settle_live;
namespace ff = hbfsim::fast_flash;

int failures = 0;
void check(bool ok, const char* name, const std::string& detail = {})
{
    std::printf("%s %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    failures += ok ? 0 : 1;
}

constexpr std::uint32_t kPages = 64;
constexpr std::uint64_t kLatency = 20'000;
const Pool kPool{kLatency, 1'000'000'000'000'000ULL};  // bandwidth out of the way

struct Trace { std::uint64_t claim, ready; };
struct Case {
    Launch launch;
    std::vector<Trace> trace;
    std::shared_ptr<ff::State> state;  // too large for the stack
    double held_us{0};
};

Case run(Fixture& f, const char* kernel, const ff::Config& c, bool zero,
         const std::vector<std::uint32_t>& latency = {}, const Pool& pool = kPool)
{
    CUdeviceptr trace{}, table{};
    ck(cuMemAlloc(&trace, kPages * sizeof(Trace)), "trace");
    if (!latency.empty()) {
        ck(cuMemAlloc(&table, latency.size() * 4), "latency");
        ck(cuMemcpyHtoD(table, latency.data(), latency.size() * 4), "latency");
    }
    Case best{};
    for (int i = 0; i < 4; ++i) {
        f.configure(pool, zero, fs::Mode::Apply, {{0, kPages}});
        ck(cuMemsetD8(trace, 0, kPages * sizeof(Trace)), "clear trace");
        Case r{};
        r.state = std::make_shared<ff::State>(f.set_flash(c, table, trace));
        r.launch = f.launch(zero ? RunMode::Zero : RunMode::Apply, kernel, kPages, 32, {&f.data, &f.out});
        std::uint64_t span[2]{};
        if (f.waits) {
            std::vector<std::array<std::uint64_t, 4>> spans(ff::kSpanRing);
            ck(cuMemcpyDtoH(spans.data(), f.area + offsetof(fs::Area, flash) + offsetof(ff::State, span),
                            sizeof(ff::State::span)), "read spans");
            const auto last = *std::max_element(spans.begin(), spans.end());
            span[0] = last[1], span[1] = last[2];
        } else {
            ck(cuMemcpyDtoH(span, f.area + offsetof(fs::Area, flash) + offsetof(ff::State, launch), sizeof(span)),
               "read span");
        }
        r.held_us = (span[1] - span[0]) / 1000.0;
        r.trace.resize(kPages);
        ck(cuMemcpyDtoH(r.trace.data(), trace, kPages * sizeof(Trace)), "read trace");
        if (i == 0 || r.launch.gpu_ms < best.launch.gpu_ms) best = std::move(r);
    }
    cuMemFree(trace);
    if (table) cuMemFree(table);
    return best;
}

double span_us(const Case& c)
{
    std::uint64_t first = ~0ULL, last = 0;
    for (const auto& t : c.trace) first = std::min(first, t.claim), last = std::max(last, t.ready);
    return (last - first) / 1000.0;
}

void cases(Fixture& f, const char* kernel, const char* timing)
{
    // An ordinary load is issued before its claim, and the queues are walked
    // when the claim's atomics run: ready times are exact up to that delay. A
    // copy is claimed first, so its times are exact up to the bus's own delay.
    const std::uint64_t slop = 2'000;
    const std::string tag = std::string(kernel) + "/" + timing;
    const auto name = [&](const char* what) { return tag + " " + what; };
    const auto native = f.launch(RunMode::Native, kernel, kPages, 32, {&f.data, &f.out});

    // No banks, no table: every page is ready one latency after its claim.
    const auto plain = run(f, kernel, {}, false);
    bool ok = plain.launch.out == native.out && plain.launch.record.pages == kPages;
    for (const auto& t : plain.trace) ok = ok && t.claim != 0 && t.ready - t.claim >= kLatency &&
                                           t.ready - t.claim <= kLatency + 100;
    ok = ok && plain.held_us >= kLatency / 1000.0 && plain.held_us <= plain.launch.gpu_ms * 1000 + 1;
    check(ok, name("trace").c_str(), std::to_string(span_us(plain)) + " us");

    // 8 banks, 8 pages each: a bank reads one page at a time.
    const auto zero = run(f, kernel, {.banks = 8}, true);
    const auto queue = run(f, kernel, {.banks = 8}, false);
    ok = queue.launch.out == native.out;
    for (std::uint64_t bank = 0; bank < 8; ++bank) {
        std::vector<std::uint64_t> ready;
        for (std::uint32_t p = 0; p < kPages; ++p)
            if (ff::bank_of(*queue.state, p) == bank) ready.push_back(queue.trace[p].ready);
        std::sort(ready.begin(), ready.end());
        ok = ok && ready.size() == 8;
        for (std::size_t i = 1; i < ready.size(); ++i) ok = ok && ready[i] - ready[i - 1] + slop >= kLatency;
    }
    const double added = (queue.launch.gpu_ms - zero.launch.gpu_ms) * 1000;
    ok = ok && added > 0.9 * 8 * 20 && added < 1.15 * 8 * 20;
    check(ok, name("bank queue").c_str(), std::to_string(added) + " us added, 160 expected");

    // 64 banks behind 4 buses of 2 us per page: 16 pages leave one by one
    // after the array read, not during it.
    const Pool narrow{kLatency, 4096ULL * 2'000'000};
    const auto bus = run(f, kernel, {.banks = 64, .channels = 4}, false, {}, narrow);
    ok = bus.launch.out == native.out;
    for (std::uint32_t channel = 0; channel < 4; ++channel) {
        std::vector<std::uint64_t> ready;
        for (std::uint32_t p = channel; p < kPages; p += 4) ready.push_back(bus.trace[p].ready);
        std::sort(ready.begin(), ready.end());
        for (std::size_t i = 1; i < ready.size(); ++i) ok = ok && ready[i] - ready[0] + slop >= 2'000 * i;
    }
    ok = ok && span_us(bus) > 50 && span_us(bus) < 55;
    check(ok, name("channel bus").c_str(), std::to_string(span_us(bus)) + " us, 52 expected");

    // Eight consecutive pages on one bank: the same depth, other pages.
    const auto striped = run(f, kernel, {.banks = 8, .stripe_shift = 3}, false);
    std::uint64_t low = ~0ULL, high = 0;
    for (std::uint32_t p = 0; p < 8; ++p)
        low = std::min(low, striped.trace[p].ready), high = std::max(high, striped.trace[p].ready);
    check(high - low + slop >= 7 * kLatency, name("stripe").c_str(), std::to_string((high - low) / 1000.0) + " us");

    // One slow page delays the kernel by its own read time.
    std::vector<std::uint32_t> latency(kPages, 20'000);
    latency[5] = 200'000;
    const auto tail = run(f, kernel, {}, false, latency);
    const auto slow = tail.trace[5].ready - tail.trace[5].claim;
    const double wait = (tail.launch.gpu_ms - zero.launch.gpu_ms) * 1000;
    check(slow >= 200'000 && slow <= 200'100 && wait > 190 && wait < 230 &&
              tail.trace[6].ready - tail.trace[6].claim <= 20'100,
          name("slow page").c_str(), std::to_string(wait) + " us added, 200 expected");

    // Program windows: each page waits exactly the rest of its unit's window.
    const ff::Config busy{.banks = 64, .busy_period_log2 = 24, .busy_ns = 2'000'000,
                          .busy_stride_ns = (1ULL << 24) / 64};
    const auto window = run(f, kernel, busy, false);
    unsigned hit = 0;
    ok = true;
    for (std::uint32_t p = 0; p < kPages; ++p) {
        const auto rest = ff::busy_wait(*window.state, ff::bank_of(*window.state, p), window.trace[p].claim);
        const auto took = window.trace[p].ready - window.trace[p].claim;
        hit += rest != 0;
        ok = ok && (took + slop >= kLatency + rest && took <= kLatency + rest + slop);
    }
    check(ok && hit >= 5 && hit <= 11, name("program window").c_str(), std::to_string(hit) + " of 64 pages");
    auto capped = busy;
    capped.busy_cap_ns = 10'000;
    const auto suspend = run(f, kernel, capped, false);
    ok = true;
    for (const auto& t : suspend.trace) ok = ok && t.ready - t.claim <= 30'000 + slop;
    check(ok, name("program suspend").c_str());
}
}  // namespace

int main()
{
    if (cuInit(0) != CUDA_SUCCESS) return 77;
    int devices = 0;
    if (cuDeviceGetCount(&devices) != CUDA_SUCCESS || devices == 0) return 77;
    try {
        CUdevice device{};
        CUcontext context{};
        ck(cuDeviceGet(&device, 0), "device");
        ck(cuDevicePrimaryCtxRetain(&context, device), "context");
        ck(cuCtxSetCurrent(context), "context");
        const auto ptx = read_file(HBFSIM_FLASH_LIVE_PTX);
        {
            Fixture f(Fixture::wait_request(ptx, {.flash = true}));  // the default timing
            check(f.waits, "the kernels wait");
            cases(f, "burst", "wait");
            cases(f, "burst_copy", "wait");
        }
        for (bool slack : {false, true}) {
            Fixture f(Fixture::build_request(ptx, true, slack, {}, false, false, false, false, false, true));
            cases(f, "burst", slack ? "slack" : "consume");
            cases(f, "burst_copy", slack ? "slack" : "consume");
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    std::printf("%s\n", failures == 0 ? "all passed" : "failed");
    return failures == 0 ? 0 : 1;
}
