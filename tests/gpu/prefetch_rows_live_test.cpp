// GPU check of the row prefetch kernel (src/cuda_runtime/device/
// prefetch_kernel.cu, __hbfsim_prefetch_routed_v1): the rows named by indices
// or by router scores, in one or two matrices, are requested once each and
// installed; resident rows cost a read of their directory words and no
// request; a later kernel waits only for what is left. Prints the kernel's
// GPU time for the experts of Qwen3-30B (1,536 + 768 pages each).
// Run: flock <lock> <build>/tests/gpu/prefetch_rows_live_test
// Exit 0 pass, 1 fail, 77 no CUDA device.
#include "transform.hpp"
#include "../../src/cuda_runtime/device/hbf_device.cuh"

#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_settle.hpp>
#include <hbfsim/fast_settle_cache.hpp>

#include <cuda.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "settle_live_fixture.hpp"

namespace {

using namespace settle_live;
namespace fs = hbfsim::fast_settle;
namespace arch = hbfsim::arch;

int failures = 0;
void expect(bool ok, const std::string& what)
{
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

const Pool kPool{20'000, 1'536'000'000'000ULL};

struct Rows {
    std::uint64_t first, second;         // first page of each matrix
    std::uint64_t first_pages, second_pages;  // pages per row; second 0: one matrix
    unsigned count;
};

struct Prefetcher {
    CUmodule module{};
    CUfunction kernel{};
    CUdeviceptr ids{};
    explicit Prefetcher(Fixture& f)
    {
        const auto ptx = read_file(HBFSIM_PREFETCH_LIVE_PTX);
        ck(cuModuleLoadData(&module, ptx.c_str()), "load prefetch PTX");
        ck(cuModuleGetFunction(&kernel, module, "__hbfsim_prefetch_routed_v1"), "prefetch kernel");
        ck(cuMemAlloc(&ids, 1 << 20), "alloc ids");
        bind(f);
    }
    ~Prefetcher()
    {
        if (ids) cuMemFree(ids);
        if (module) cuModuleUnload(module);
    }
    void bind(Fixture& f)
    {
        f.put(module, "__hbfsim_control", static_cast<unsigned long long>(f.control));
        f.put(module, "__hbfsim_control_generation", static_cast<unsigned long long>(kGeneration));
        const unsigned long long cache[3] = {0, 0, 0};
        f.put(module, "__hbfsim_device_state_cache", cache);
    }
    // Returns the GPU time in microseconds. best 0: 'values' are indices.
    double run(CUdeviceptr data, const Rows& r, const void* values, std::size_t bytes, unsigned count,
               unsigned best = 0)
    {
        ck(cuMemcpyHtoD(ids, values, bytes), "write ids");
        std::uint64_t base = data + r.first * kPage, stride = r.first_pages * kPage;
        std::uint64_t base2 = r.second_pages ? data + r.second * kPage : 0, stride2 = r.second_pages * kPage;
        unsigned rows = r.count;
        void* args[] = {&base, &stride, &ids, &count, &rows, &base2, &stride2, &best};
        // The grid of the host entry (launch_gate.cpp).
        const auto pages = (r.first_pages + r.second_pages) *
                           std::min<std::uint64_t>(rows, std::uint64_t{count} * std::max(best, 1U));
        const unsigned blocks = static_cast<unsigned>(std::clamp<std::uint64_t>((pages + 511) / 512, 1, 128));
        CUevent begin{}, end{};
        ck(cuEventCreate(&begin, CU_EVENT_DEFAULT), "event");
        ck(cuEventCreate(&end, CU_EVENT_DEFAULT), "event");
        ck(cuEventRecord(begin, nullptr), "record");
        ck(cuLaunchKernel(kernel, blocks, 1, 1, 512, 1, 1, 0, nullptr, args, nullptr), "launch prefetch");
        ck(cuEventRecord(end, nullptr), "record");
        ck(cuCtxSynchronize(), "synchronize");
        float ms = 0;
        ck(cuEventElapsedTime(&ms, begin, end), "elapsed");
        cuEventDestroy(begin);
        cuEventDestroy(end);
        return ms * 1000.0;
    }
};

std::set<std::uint64_t> pages_of(const Rows& r, const std::set<unsigned>& rows)
{
    std::set<std::uint64_t> pages;
    for (const auto row : rows) {
        for (std::uint64_t p = 0; p < r.first_pages; ++p) pages.insert(r.first + row * r.first_pages + p);
        for (std::uint64_t p = 0; p < r.second_pages; ++p) pages.insert(r.second + row * r.second_pages + p);
    }
    return pages;
}

std::set<std::uint64_t> installed(const Fixture::CacheState& s)
{
    std::set<std::uint64_t> pages;
    for (std::uint64_t i = 0; i < s.words.size(); ++i)
        if (s.words[i] & arch::kDirectoryInstalled) pages.insert(i);
    return pages;
}

std::uint16_t bf16(float v) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16); }

void check_rows(const std::string& ptx)
{
    Fixture f(ptx, true, true, {}, false, false, true);
    f.cache_sets = 1024;
    f.cache_ways = 16;
    (void)f.configure(kPool, false, fs::Mode::Apply, {{0, 12288}});
    Prefetcher p(f);
    const Rows two{0, 8192, 256, 128, 32};
    // Repeated, negative and out-of-range indices.
    const int ids[] = {3, 7, 3, -1, 32, 7};
    (void)p.run(f.data, two, ids, sizeof(ids), 6);
    const auto wanted = pages_of(two, {3, 7});
    auto state = f.cache_state();
    auto c = f.pool_counters();
    expect(installed(state) == wanted, "indices: exactly the pages of the chosen rows are installed");
    expect(c.prefetch_requests == wanted.size() && c.requests == wanted.size() &&
               c.bytes == wanted.size() * kPage && c.prefetch_already_present == 0,
           "indices: one request per page");
    // The fills are one batch on the pool's queue.
    std::vector<std::uint64_t> ready;
    for (const auto& e : state.entries)
        if (e.tag) ready.push_back(e.ready_ns);
    std::sort(ready.begin(), ready.end());
    expect(ready.size() == wanted.size() && ready.back() - ready.front() == 3 * (wanted.size() - 1),
           "indices: transfers follow each other without a gap");

    (void)p.run(f.data, two, ids, sizeof(ids), 6);
    c = f.pool_counters();
    expect(c.prefetch_already_present == wanted.size() && c.prefetch_requests == wanted.size(),
           "resident rows: looked at, not requested");

    // Warp w reads page 768 + w: 256 pages of row 3, the rest is not resident.
    CUdeviceptr row = f.data + 768 * kPage;
    unsigned k = 1;
    std::vector<void*> args{&row, &k, &f.out};
    const auto l = f.launch(RunMode::Apply, "settle_chain", 32, 256, args);
    c = f.pool_counters();
    expect(l.record.pages == 0 && c.cache_hits + c.cache_inflight_hits == 256 && c.cache_misses == 0,
           "demand after the prefetch: no second request");

    // Scores: each token's best rows, ties to the lower row.
    std::vector<std::uint16_t> scores(3 * 32, bf16(-1.0F));
    scores[0 * 32 + 10] = bf16(4.0F);
    scores[0 * 32 + 11] = bf16(3.0F);
    scores[0 * 32 + 12] = bf16(3.0F);
    scores[1 * 32 + 10] = bf16(1.0F);
    scores[1 * 32 + 20] = bf16(9.0F);
    scores[2 * 32 + 31] = bf16(0.5F);
    scores[2 * 32 + 0] = bf16(0.25F);
    const Rows one{0, 0, 256, 0, 32};
    (void)p.run(f.data, one, scores.data(), scores.size() * 2, 3, 2);
    auto expected = wanted;
    for (const auto page : pages_of(one, {0, 10, 11, 20, 31})) expected.insert(page);
    state = f.cache_state();
    expect(installed(state) == expected, "scores: the best two rows of every token, one matrix");
}

// The routed experts of one Qwen3-30B layer. The kernel reads no weights, so
// the range needs no memory behind it.
void time_experts(const std::string& ptx)
{
    Fixture f(ptx, true, true, {}, false, false, true);
    f.cache_sets = 32768;
    f.cache_ways = 16;
    constexpr std::uint32_t kExperts = 128, kFirst = 1536, kSecond = 768;
    const auto real = f.data;
    f.data = 0x600000000000ULL;
    const auto reset = [&] {
        (void)f.configure(kPool, false, fs::Mode::Apply, {{0, kExperts * (kFirst + kSecond)}});
    };
    reset();
    Prefetcher p(f);
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const Rows both{0, std::uint64_t{kExperts} * kFirst, kFirst, kSecond, kExperts};
    const Rows w2{std::uint64_t{kExperts} * kFirst, 0, kSecond, 0, kExperts};
    for (const auto& [name, rows] : {std::pair{"W2", w2}, std::pair{"W13+W2", both}}) {
        std::vector<int> eight{5, 17, 33, 60, 61, 90, 101, 127}, all;
        for (int t = 0; t < 8192; ++t)
            for (int i = 0; i < 8; ++i) all.push_back((t * 7 + i * 13) % 128);
        std::vector<double> none, cold, partial, warm, scored, whole, whole_warm;
        std::vector<std::uint16_t> scores(kExperts, bf16(0.0F));  // one token that chooses 'next'
        const int absent = -1;  // chooses nothing: what a launch costs by itself
        for (int i = 0; i < 21; ++i) {
            reset();
            p.bind(f);
            cold.push_back(p.run(f.data, rows, eight.data(), 32, 8));
            auto next = eight;
            next[0] = 6;  // seven of eight stay resident
            partial.push_back(p.run(f.data, rows, next.data(), 32, 8));
            for (int r = 0; r < 3; ++r) warm.push_back(p.run(f.data, rows, next.data(), 32, 8));
            for (const auto e : next) scores[static_cast<unsigned>(e)] = bf16(1.0F);
            for (int r = 0; r < 3; ++r) scored.push_back(p.run(f.data, rows, scores.data(), kExperts * 2, 1, 8));
            none.push_back(p.run(f.data, rows, &absent, 4, 1));
            whole.push_back(p.run(f.data, rows, all.data(), all.size() * 4, static_cast<unsigned>(all.size())));
            whole_warm.push_back(p.run(f.data, rows, all.data(), all.size() * 4, static_cast<unsigned>(all.size())));
        }
        std::printf("time %-7s nothing chosen %.2f us; 8 experts: missing %.2f us, 7 of 8 resident %.2f us, resident %.2f us, by scores %.2f us; "
                    "65,536 indices, 128 experts: missing %.2f us, resident %.2f us\n",
                    name, median(none), median(cold), median(partial), median(warm), median(scored), median(whole), median(whole_warm));
    }
    f.data = real;
}

}  // namespace

int main()
{
    int devices = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&devices) != CUDA_SUCCESS || devices == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    try {
        CUdevice device{};
        CUcontext context{};
        ck(cuDeviceGet(&device, 0), "device");
        ck(cuCtxCreate(&context, nullptr, 0, device), "context");
        const auto ptx = read_file(HBFSIM_SETTLE_LIVE_PTX);
        check_rows(ptx);
        time_experts(ptx);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        ++failures;
    }
    std::printf("prefetch_rows_live: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
