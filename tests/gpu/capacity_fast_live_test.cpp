// GPU check of the FAST capacity path (include/hbfsim/fast_capacity.hpp):
// a capacity range (reserved virtual addresses, no memory) read by a settle
// module built with the capacity sequence. Misses go through the mailbox to
// the capacity page service (backing pages from a host image, copied into
// frames of a small HBM cache); hits read the device page table and never
// reach the host. Outputs must equal the native kernel's on an ordinary
// buffer with the same bytes. Exit 77 without a GPU.
#include "settle_live_fixture.hpp"

#include "../../src/cuda_runtime/capacity_fast.hpp"
#include "../../src/cuda_runtime/hbm_cache.hpp"
#include "../../src/host_service/capacity_page_service.hpp"

#include <hbfsim/fast_capacity.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef HBFSIM_CAPACITY_LIVE_PTX
#error "HBFSIM_CAPACITY_LIVE_PTX must name the kernels' PTX"
#endif

namespace {

using settle_live::ck;
using settle_live::kPage;
namespace fc = hbfsim::fast_capacity;
namespace hs = hbfsim::host_service;

int failures = 0;
#define EXPECT(condition)                                                            \
    do {                                                                             \
        if (!(condition)) {                                                          \
            std::fprintf(stderr, "EXPECT failed at line %d: %s\n", __LINE__, #condition); \
            ++failures;                                                              \
        }                                                                            \
    } while (false)

constexpr std::uint32_t kLogicalPages = 64;
constexpr std::uint32_t kFrames = 16;
constexpr std::uint32_t kBlocks = 8, kThreads = 256;  // 64 warps

std::vector<std::byte> page_image(std::uint64_t page)
{
    // The fixture's data pattern: word i = i * 2654435761 + 12345.
    std::vector<std::byte> bytes(kPage);
    auto* words = reinterpret_cast<std::uint32_t*>(bytes.data());
    for (std::uint32_t w = 0; w < kPage / 4; ++w) {
        const auto i = page * (kPage / 4) + w;
        words[w] = static_cast<std::uint32_t>(i * 2654435761u + 12345u);
    }
    return bytes;
}

std::string capacity_module(const std::string& ptx, bool wait)
{
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = ptx;
    request.fast_settle = true;
    request.fast_capacity = true;
    request.fast_wait = wait;  // the default timing: the kernel itself waits
#if defined(HBFSIM_SETTLE_LIVE_PTXAS)
    request.ptxas = HBFSIM_SETTLE_LIVE_PTXAS;
#endif
    const auto result = hbfsim::ptx::transform_ptx(request);
    if (!result.modified) throw std::runtime_error("capacity pass did not modify the module");
    if ((result.wait_mode == "wait") != wait) throw std::runtime_error("mode: " + result.consume_refusal);
    return result.output_ptx;
}

}  // namespace

// --wait: the module has the in-kernel wait instead of the settle rule.
int main(int argc, char** argv)
{
    const bool wait = argc > 1 && std::string(argv[1]) == "--wait";
    int devices = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&devices) != CUDA_SUCCESS || devices == 0) {
        std::puts("{\"status\":\"SKIP\",\"reason\":\"no CUDA device\"}");
        return 77;
    }
    CUdevice device{};
    CUcontext context{};
    ck(cuDeviceGet(&device, 0), "device");
    ck(cuDevicePrimaryCtxRetain(&context, device), "context");
    ck(cuCtxSetCurrent(context), "current");
    const auto ptx = settle_live::read_file(HBFSIM_CAPACITY_LIVE_PTX);
    {
        settle_live::Fixture fx(ptx);
        // Replace the plain settle module with the capacity one.
        ck(cuModuleUnload(fx.settled), "unload settle module");
        fx.settled = nullptr;
        const auto cap_ptx = capacity_module(ptx, wait);
        char log[16384] = {};
        CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* values[] = {log, reinterpret_cast<void*>(sizeof(log))};
        if (cuModuleLoadDataEx(&fx.settled, cap_ptx.c_str(), 2, options, values) != CUDA_SUCCESS) {
            std::fprintf(stderr, "%s\n", log);
            ck(CUDA_ERROR_INVALID_PTX, "load capacity module");
        }
        // Timing range over fixture data (unrelated to the capacity range);
        // zero injected wait: the test checks data and counters, not time.
        fx.configure({1000, 10'000'000'000ULL}, true, settle_live::fs::Mode::Apply, {{0, 16}});

        // The capacity range: reserved addresses, no memory behind them.
        std::size_t granularity = 0;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        ck(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
           "granularity");
        const std::uint64_t logical_bytes = std::uint64_t{kLogicalPages} * kPage;
        const std::uint64_t reserved = (logical_bytes + granularity - 1) / granularity * granularity;
        CUdeviceptr logical{};
        ck(cuMemAddressReserve(&logical, reserved, granularity, 0, 0), "reserve logical");

        // Frames of the HBM cache and the capacity page service.
        CUdeviceptr frames{};
        ck(cuMemAlloc(&frames, std::size_t{kFrames} * kPage), "frames");
        std::vector<std::uint64_t> frame_addresses;
        for (std::uint32_t i = 0; i < kFrames; ++i) frame_addresses.push_back(frames + i * kPage);
        hbfsim::runtime::HbmCache cache(frame_addresses);
        void* bounce = nullptr;
        ck(cuMemHostAlloc(&bounce, kPage, 0), "bounce");
        cudaStream_t stream{};
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            throw std::runtime_error("stream");
        std::uint64_t backing_reads = 0;
        hs::CapacityPageService service(
            hs::CapacityBackingIo{
                .read_page = [&](std::uint64_t page, std::size_t bytes) {
                    ++backing_reads;
                    hs::RoutedPage routed{};
                    if (page >= kLogicalPages || bytes != kPage) return routed;
                    routed.status = hbfsim::RequestStatus::Ready;
                    routed.range_id = 1;
                    routed.bytes = page_image(page);
                    return routed;
                },
                .write_page = [](std::uint64_t, std::size_t, std::span<const std::byte>) {
                    return hbfsim::RequestStatus::Unsupported;
                },
                .flush = [] { return hbfsim::RequestStatus::Ready; },
            },
            cache, kPage,
            hs::CapacityFrameIo{
                .host_to_frame = [&](std::uint64_t frame, std::span<const std::byte> bytes) {
                    std::memcpy(bounce, bytes.data(), bytes.size());
                    return cudaMemcpyAsync(reinterpret_cast<void*>(frame), bounce, bytes.size(),
                                           cudaMemcpyHostToDevice, stream) == cudaSuccess &&
                           cudaStreamSynchronize(stream) == cudaSuccess;
                },
                .frame_to_host = [](std::uint64_t, std::span<std::byte>) { return false; },
            },
            true);
        auto engine = hbfsim::runtime::FastCapacity::create(
            {.cuda_context = reinterpret_cast<std::uintptr_t>(context), .page_bytes = kPage,
             .timeout_ns = 10'000'000'000ULL},
            [&](std::uint64_t page) -> std::optional<std::uint64_t> {
                const auto r = service.resolve(page, 0);
                if (r.status != hbfsim::RequestStatus::Ready) return std::nullopt;
                return r.frame_address;
            });
        if (!engine) throw std::runtime_error("FastCapacity::create");
        cache.set_evictable([&](std::uint64_t page, std::uint64_t frame) {
            return engine->evictable(page, frame);
        });
        const auto area = engine->publish({{logical, logical_bytes, 0, 1}}, fx.area);
        EXPECT(area.has_value() && *area != 0);
        const std::uint64_t word = area ? *area : 0;
        ck(cuMemcpyHtoD(fx.area + fc::kSettleAreaWord, &word, sizeof(word)), "capacity word");

        const auto run = [&](settle_live::RunMode mode, std::uint32_t first, std::uint32_t pages) {
            CUdeviceptr data = mode == settle_live::RunMode::Native ? fx.data : logical;
            std::vector<void*> args{&data, &first, &pages, &fx.out};
            return fx.launch(mode, "cap_read", kBlocks, kThreads, args);
        };
        const auto check = [&](const char* what, std::uint32_t first, std::uint32_t pages) {
            const auto native = run(settle_live::RunMode::Native, first, pages);
            const auto before = engine->stats();
            const auto modeled = run(settle_live::RunMode::Zero, first, pages);
            const auto after = engine->stats();
            const bool equal = native.out == modeled.out;
            EXPECT(equal);
            std::printf("{\"case\":\"%s\",\"pages\":[%u,%u],\"equal\":%s,\"requests\":%llu,"
                        "\"device_misses\":%llu,\"invalidations\":%llu,\"vetoes\":%llu,"
                        "\"failures\":%llu}\n",
                        what, first, first + pages, equal ? "true" : "false",
                        static_cast<unsigned long long>(after.requests - before.requests),
                        static_cast<unsigned long long>(after.device_misses - before.device_misses),
                        static_cast<unsigned long long>(after.invalidations - before.invalidations),
                        static_cast<unsigned long long>(after.vetoes - before.vetoes),
                        static_cast<unsigned long long>(after.failures - before.failures));
            return std::make_pair(before, after);
        };

        // 1. Cold: every page misses once per thread that finds its entry
        // empty; the host answers.
        auto [b1, a1] = check("cold", 0, 8);
        EXPECT(a1.requests > b1.requests);
        // One request per warp and page at most (64 warps, 2 pages each): the
        // lanes that miss the same page send one request.
        EXPECT(a1.requests - b1.requests <= 2ull * (kBlocks * kThreads / 32));
        EXPECT(a1.device_misses > b1.device_misses);
        EXPECT(a1.failures == 0);
        // 2. Warm: the same pages resolve on the GPU, no host request.
        const auto resolves_before = service.stats().service_resolve_calls;
        auto [b2, a2] = check("warm", 0, 8);
        EXPECT(a2.requests == b2.requests);
        EXPECT(a2.device_misses == b2.device_misses);
        EXPECT(service.stats().service_resolve_calls == resolves_before);
        // 3. Fill the rest of the frames, then a launch that needs frames of
        // pages whose last launch finished: reclaimed (entries invalidated).
        (void)check("fill", 8, 8);
        auto [b4, a4] = check("reclaim", 16, 8);
        EXPECT(a4.invalidations >= b4.invalidations + 8);
        EXPECT(a4.failures == 0);
        // 4. The reclaimed pages come back with the right bytes.
        auto [b5, a5] = check("refill", 0, 8);
        EXPECT(a5.requests > b5.requests);
        // 5. Pre-launch fill: no device miss in the launch.
        EXPECT(engine->prefill(logical + 24ull * kPage, 8ull * kPage));
        auto [b6, a6] = check("prefilled", 24, 8);
        EXPECT(a6.device_misses == b6.device_misses);
        EXPECT(a6.requests == b6.requests);

        // 6. Reuse veto: a launch that waits after reading pages 0-15 holds all
        // 16 frames. A fill of other pages while it waits finds every frame
        // vetoed (it fails), and the waiting launch reads the right bytes
        // after the wait. Once the launch finished, the same fill reuses them.
        // Repeat with a second stream that reads and retires the same pages
        // while the first kernel is still holding its translated frames.
        // The last case leaves half the frames available for an unrelated fill.
        for (const auto& [overlap, held_pages] :
             {std::pair{false, kFrames}, std::pair{true, kFrames}, std::pair{true, kFrames / 2}}) {
            const bool spare = held_pages < kFrames;
            const std::uint32_t threads = kBlocks * kThreads;
            void* arrived_host = nullptr;
            void* release_host = nullptr;
            ck(cuMemHostAlloc(&arrived_host, threads * sizeof(unsigned), CU_MEMHOSTALLOC_DEVICEMAP),
               "arrived");
            ck(cuMemHostAlloc(&release_host, sizeof(unsigned), CU_MEMHOSTALLOC_DEVICEMAP), "release");
            CUdeviceptr arrived{}, release{};
            ck(cuMemHostGetDevicePointer(&arrived, arrived_host, 0), "arrived address");
            ck(cuMemHostGetDevicePointer(&release, release_host, 0), "release address");
            auto* arrived_words = static_cast<volatile unsigned*>(arrived_host);
            auto* release_word = static_cast<volatile unsigned*>(release_host);
            std::uint32_t first = 0, pages = held_pages;
            *release_word = 1;
            CUdeviceptr native_data = fx.data;
            std::vector<void*> native_args{&native_data, &first, &pages, &arrived, &release, &fx.out};
            const auto native = fx.launch(settle_live::RunMode::Native, "cap_hold", kBlocks, kThreads,
                                          native_args);
            for (std::uint32_t i = 0; i < threads; ++i) arrived_words[i] = 0;
            *release_word = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            CUfunction hold{};
            ck(cuModuleGetFunction(&hold, fx.settled, "cap_hold"), "cap_hold");
            ck(cuMemsetD32(fx.out, 0, threads), "clear out");
            CUdeviceptr held = logical;
            std::vector<void*> args{&held, &first, &pages, &arrived, &release, &fx.out};
            CUfunction read{};
            ck(cuModuleGetFunction(&read, fx.settled, "cap_read"), "cap_read");
            const auto before = engine->stats();
            ck(cuLaunchKernel(hold, kBlocks, 1, 1, kThreads, 1, 1, 0, nullptr, args.data(), nullptr),
               "launch cap_hold");
            bool all_arrived = false;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (!all_arrived && std::chrono::steady_clock::now() < deadline) {
                all_arrived = true;
                for (std::uint32_t i = 0; i < threads && all_arrived; ++i) {
                    all_arrived = arrived_words[i] != 0;
                }
                if (!all_arrived) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            EXPECT(all_arrived);
            if (overlap && all_arrived) {
                // The copy stream is nonblocking and idle after the held reads.
                // cap_hold writes fx.out only after release.
                void* second[] = {&held, &first, &pages, &fx.out};
                ck(cuLaunchKernel(read, kBlocks, 1, 1, kThreads, 1, 1, 0, stream, second, nullptr),
                   "overlapping reader");
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (cuStreamQuery(stream) == CUDA_ERROR_NOT_READY &&
                       std::chrono::steady_clock::now() < until)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                EXPECT(cuStreamQuery(stream) == CUDA_SUCCESS);
            }
            const bool filled_while_held = spare
                ? engine->prefill(logical + 48ull * kPage, 8ull * kPage)
                : engine->prefill(logical + 32ull * kPage, 16ull * kPage);
            const auto held_stats = engine->stats();
            *release_word = 1;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            ck(cuCtxSynchronize(), "cap_hold");
            std::vector<unsigned> out(threads);
            ck(cuMemcpyDtoH(out.data(), fx.out, threads * sizeof(unsigned)), "read out");
            const bool equal = out == native.out;
            EXPECT(all_arrived && filled_while_held == spare);
            if (!spare) EXPECT(held_stats.vetoes > before.vetoes);
            EXPECT(equal);
            const bool filled_after = engine->prefill(logical + 32ull * kPage, 16ull * kPage);
            const auto after = engine->stats();
            EXPECT(filled_after);
            EXPECT(after.invalidations >= held_stats.invalidations + held_pages);
            std::printf("{\"case\":\"%s\",\"equal\":%s,\"fill_while_held\":%s,\"vetoes\":%llu,"
                        "\"fill_after\":%s,\"invalidations_after\":%llu,\"failures\":%llu}\n",
                        spare ? "spare" : overlap ? "overlap" : "veto",
                        equal ? "true" : "false", filled_while_held ? "true" : "false",
                        static_cast<unsigned long long>(held_stats.vetoes - before.vetoes),
                        filled_after ? "true" : "false",
                        static_cast<unsigned long long>(after.invalidations - held_stats.invalidations),
                        static_cast<unsigned long long>(after.failures - before.failures));
            cuMemFreeHost(arrived_host);
            cuMemFreeHost(release_host);
        }

        // 7. A gap of the capacity hull: memory between two capacity ranges
        // (here a mapped granule between two reserved ones) is read in place;
        // its first touch asks the host once and gets its own address back.
        CUdeviceptr span{};
        const std::size_t span_bytes = 3 * granularity;
        CUmemGenericAllocationHandle middle_handle{};
        {
            ck(cuMemAddressReserve(&span, span_bytes, granularity, 0, 0), "reserve span");
            ck(cuMemCreate(&middle_handle, granularity, &prop, 0), "create middle");
            const CUdeviceptr middle = span + granularity;
            ck(cuMemMap(middle, granularity, 0, middle_handle, 0), "map middle");
            CUmemAccessDesc access{};
            access.location = prop.location;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            ck(cuMemSetAccess(middle, granularity, &access, 1), "access middle");
            ck(cuMemcpyDtoD(middle, fx.data, 16ull * kPage), "fill middle");
            const auto gap_area = engine->publish(
                {{span, 32ull * kPage, 0, 1}, {span + 2 * granularity, 32ull * kPage, 32ull * kPage, 2}},
                fx.area);
            EXPECT(gap_area.has_value() && *gap_area != 0);
            const std::uint64_t gap_word = gap_area ? *gap_area : 0;
            ck(cuMemcpyHtoD(fx.area + fc::kSettleAreaWord, &gap_word, sizeof(gap_word)), "capacity word");
            std::uint32_t first = 0, pages = 8;
            CUdeviceptr native_data = fx.data, gap_data = middle;
            std::vector<void*> native_args{&native_data, &first, &pages, &fx.out};
            std::vector<void*> gap_args{&gap_data, &first, &pages, &fx.out};
            const auto native = fx.launch(settle_live::RunMode::Native, "cap_read", kBlocks, kThreads,
                                          native_args);
            const auto before = engine->stats();
            const auto modeled = fx.launch(settle_live::RunMode::Zero, "cap_read", kBlocks, kThreads,
                                           gap_args);
            const auto after = engine->stats();
            const bool equal = native.out == modeled.out;
            EXPECT(equal);
            EXPECT(after.gap_answers > before.gap_answers);
            EXPECT(after.failures == before.failures);
            std::printf("{\"case\":\"gap\",\"equal\":%s,\"gap_answers\":%llu,\"failures\":%llu}\n",
                        equal ? "true" : "false",
                        static_cast<unsigned long long>(after.gap_answers - before.gap_answers),
                        static_cast<unsigned long long>(after.failures - before.failures));
        }
        std::printf("{\"backing_reads\":%llu}\n", static_cast<unsigned long long>(backing_reads));

        // 8. Last (a trap ends the context): one launch that needs 24 distinct
        // pages with 16 frames. Every frame holds a page the running launch
        // read, so the 17th page gets no frame: the host answers "no frame"
        // and the kernel traps (an error, never another page's bytes).
        {
            std::uint32_t first = 0, pages = 24;
            CUdeviceptr data = span;  // the first range of the hull above: 32 pages
            std::vector<void*> args{&data, &first, &pages, &fx.out};
            const auto before = engine->stats();
            bool trapped = false;
            std::string error;
            try {
                (void)fx.launch(settle_live::RunMode::Zero, "cap_read", kBlocks, kThreads, args);
            } catch (const std::exception& e) {
                trapped = true;
                error = e.what();
            }
            const auto after = engine->stats();
            EXPECT(trapped);
            EXPECT(after.failures > before.failures);
            EXPECT(after.vetoes > before.vetoes);
            std::printf("{\"case\":\"overflow\",\"trapped\":%s,\"error\":\"%s\",\"failures\":%llu,"
                        "\"vetoes\":%llu}\n",
                        trapped ? "true" : "false", error.c_str(),
                        static_cast<unsigned long long>(after.failures - before.failures),
                        static_cast<unsigned long long>(after.vetoes - before.vetoes));
        }

        // After the trap the context is unusable: cleanup only, errors ignored.
        cache.set_evictable({});
        engine.reset();
        cudaStreamDestroy(stream);
        cuMemFreeHost(bounce);
        cuMemFree(frames);
        cuMemUnmap(span + granularity, granularity);
        cuMemRelease(middle_handle);
        cuMemAddressFree(span, span_bytes);
        cuMemAddressFree(logical, reserved);
    }
    std::printf("{\"status\":\"%s\",\"failures\":%d}\n", failures == 0 ? "PASS" : "FAIL", failures);
    cuDevicePrimaryCtxRelease(device);
    return failures == 0 ? 0 : 1;
}