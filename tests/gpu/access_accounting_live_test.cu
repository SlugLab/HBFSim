// Live check that request accounting observes the FAST path without changing
// it. A warp's lanes that read one page are one modeled request whether or not
// accounting is on; per-lane counters count every lane exactly once.
// The device helper is called directly with a hand-built control region
// (same fixture shape as wait_stats_live_test).
//   same_page    all 32 lanes on one page per step (lanes read 4 or 8 bytes)
//   lane_pages   every lane on its own page
//   out_of_range every lane outside the registered range
//   half         lanes 0-15 on one page, lanes 16-31 outside the range
// Each case runs with accounting on and off; request and modeled-time counters
// must agree with the definition (one request per warp page group).
// Build: cmake/packages/perf_dev.cmake. Run:
//   flock <lock> <build>/tests/gpu/access_accounting_live_test [ptx]
#include "../../src/cuda_runtime/device/hbf_device.cuh"
#include "../../src/cuda_runtime/device/control_snapshot.cuh"
#include <hbfsim/control_flags.hpp>
#include <cstddef>
#include <cstdint>

namespace live {
constexpr std::uint32_t kPageBytes = 4096;
constexpr std::uint64_t kGeneration = 13;
constexpr std::uint32_t kSamePage = 0;
constexpr std::uint32_t kLanePages = 1;
constexpr std::uint32_t kOutOfRange = 2;
constexpr std::uint32_t kHalf = 3;
}

#ifdef HBFSIM_LIVE_DEVICE_IMAGE
#include "../../src/cuda_runtime/device/hbf_device.cu"

extern "C" __global__ void access_accounting_live(const std::uint8_t* data,
                                                  const std::uint8_t* outside,
                                                  std::uint32_t layout,
                                                  std::uint32_t k,
                                                  std::uint32_t pages,
                                                  std::uint32_t* sink)
{
    const auto thread = blockIdx.x * blockDim.x + threadIdx.x;
    const auto warp = thread / 32;
    const auto lane = threadIdx.x % 32;
    std::uint32_t sum = 0;
    for (std::uint32_t i = 0; i < k; ++i) {
        std::uint64_t page = 0;
        const std::uint8_t* base = data;
        std::uint32_t bytes = 4;
        if (layout == live::kLanePages) {
            page = (static_cast<std::uint64_t>(thread) * k + i) % pages;
        } else {
            page = (static_cast<std::uint64_t>(warp) * k + i) % pages;
        }
        if (layout == live::kSamePage) {
            bytes = (lane & 1U) != 0 ? 8U : 4U;
        }
        if (layout == live::kOutOfRange || (layout == live::kHalf && lane >= 16)) {
            base = outside;
            page = 0;
        }
        const auto* address = base + page * live::kPageBytes + lane * 8U;
        const auto result = __hbfsim_resolve(
            reinterpret_cast<std::uint64_t>(address), bytes, 0);
        sum += result.status;
        sum += *reinterpret_cast<const volatile std::uint32_t*>(address);
    }
    sink[thread] = sum;
}
#else
#include <cuda.h>

#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using hbfsim::device::AccessAccountingConfig;
using hbfsim::device::AccessAccountingCounters;
using hbfsim::device::DeviceTimingState;
using hbfsim::device::PageEntry;
using hbfsim::device::SharedCompletionSlot;
using hbfsim::device::SharedControlHeader;
using hbfsim::device::SharedRangeRecord;
using hbfsim::device::SharedRequestSlot;

constexpr std::uint32_t kRing = 2;
constexpr std::uint64_t kLatencyNs = 2000;
constexpr std::uint64_t kBandwidth = 1'000'000'000'000ULL;

void ck(CUresult status, const char* what)
{
    if (status == CUDA_SUCCESS) {
        return;
    }
    const char* text = "CUDA error";
    cuGetErrorString(status, &text);
    throw std::runtime_error(std::string(what) + ": " + text);
}

std::size_t control_bytes()
{
    return sizeof(SharedControlHeader) +
           sizeof(SharedRangeRecord) * hbfsim::device::kRangeCapacity +
           sizeof(SharedRequestSlot) * kRing +
           sizeof(SharedCompletionSlot) * kRing + sizeof(PageEntry) * kRing;
}

struct Run {
    DeviceTimingState state;
    AccessAccountingCounters counters;
};

struct Fixture {
    CUmodule module{};
    CUfunction kernel{};
    CUdeviceptr control{}, state{}, data{}, outside{}, sink{};
    std::uint32_t pages;
    std::size_t sink_threads;
    SharedControlHeader last_header{};

    Fixture(const char* ptx_path, std::uint32_t data_pages, std::size_t threads)
        : pages(data_pages), sink_threads(threads)
    {
        std::ifstream input(ptx_path, std::ios::binary);
        if (!input) throw std::runtime_error(std::string("open PTX ") + ptx_path);
        std::string ptx{std::istreambuf_iterator<char>(input), {}};
        ck(cuModuleLoadData(&module, ptx.c_str()), "load PTX");
        ck(cuModuleGetFunction(&kernel, module, "access_accounting_live"), "kernel");
        ck(cuMemAlloc(&control, control_bytes()), "alloc control");
        ck(cuMemAlloc(&state, hbfsim::device::kDeviceStateBytes), "alloc state");
        ck(cuMemAlloc(&data, std::size_t{pages} * live::kPageBytes), "alloc data");
        ck(cuMemsetD8(data, 0, std::size_t{pages} * live::kPageBytes), "clear data");
        ck(cuMemAlloc(&outside, live::kPageBytes), "alloc outside");
        ck(cuMemsetD8(outside, 0, live::kPageBytes), "clear outside");
        ck(cuMemAlloc(&sink, threads * sizeof(std::uint32_t)), "alloc sink");
    }
    ~Fixture()
    {
        if (sink) cuMemFree(sink);
        if (outside) cuMemFree(outside);
        if (data) cuMemFree(data);
        if (state) cuMemFree(state);
        if (control) cuMemFree(control);
        if (module) cuModuleUnload(module);
    }

    template <class T> void put(const char* name, const T& value)
    {
        CUdeviceptr pointer{};
        std::size_t size{};
        ck(cuModuleGetGlobal(&pointer, &size, module, name), name);
        if (size != sizeof(value)) throw std::runtime_error(std::string("size ") + name);
        ck(cuMemcpyHtoD(pointer, &value, sizeof(value)), name);
    }
    template <class T> T get(const char* name)
    {
        CUdeviceptr pointer{};
        std::size_t size{};
        T value{};
        ck(cuModuleGetGlobal(&pointer, &size, module, name), name);
        if (size != sizeof(value)) throw std::runtime_error(std::string("size ") + name);
        ck(cuMemcpyDtoH(&value, pointer, sizeof(value)), name);
        return value;
    }

    // Fresh control region, zeroed timing state and accounting counters.
    void reset(bool accounting) { reset(accounting, kLatencyNs, true); }
    void reset(bool accounting, std::uint64_t latency_ns, bool zero_injected)
    {
        std::vector<std::byte> bytes(control_bytes());
        auto* h = reinterpret_cast<SharedControlHeader*>(bytes.data());
        h->magic = hbfsim::device::kControlMagic;
        h->abi_version = hbfsim::device::kControlAbiVersion;
        h->header_bytes = sizeof(*h);
        h->region_bytes = bytes.size();
        h->ring_capacity = kRing;
        h->range_capacity = hbfsim::device::kRangeCapacity;
        h->page_capacity = kRing;
        h->range_count = 1;
        h->range_offset = sizeof(*h);
        h->request_offset =
            h->range_offset + sizeof(SharedRangeRecord) * hbfsim::device::kRangeCapacity;
        h->completion_offset = h->request_offset + sizeof(SharedRequestSlot) * kRing;
        h->page_offset = h->completion_offset + sizeof(SharedCompletionSlot) * kRing;
        h->heartbeat_ns = 1;
        h->request_timeout_ns = 30'000'000'000ULL;
        h->heartbeat_timeout_ns = 30'000'000'000ULL;
        h->time_scale = 1;
        h->reserved0 = zero_injected ? hbfsim::control_flags::kZeroInjectedWait : 0U;
        h->control_generation = live::kGeneration;
        h->read_latency_ns = latency_ns;
        h->program_latency_ns = latency_ns;
        h->aggregate_bandwidth_bytes_per_s = kBandwidth;
        h->timing_model = 1;  // FAST
        h->device_state_address = state;
        h->device_state_bytes = hbfsim::device::kDeviceStateBytes;
        h->producer_mode = hbfsim::device::kProducerModeGpuExclusive;
        h->device_state_generation = live::kGeneration;
        auto* range = reinterpret_cast<SharedRangeRecord*>(bytes.data() + h->range_offset);
        *range = {};
        range->base = data;
        range->length = std::uint64_t{pages} * live::kPageBytes;
        range->range_id = 1;
        range->mode = 1;
        range->permissions = 1;
        range->page_bytes = live::kPageBytes;
        ck(cuMemcpyHtoD(control, bytes.data(), bytes.size()), "write control");
        last_header = *h;
        std::vector<std::byte> zero(hbfsim::device::kDeviceStateBytes);
        auto* initial = reinterpret_cast<DeviceTimingState*>(zero.data());
        initial->magic = hbfsim::device::kDeviceTimingStateMagic;
        initial->generation = live::kGeneration;
        ck(cuMemcpyHtoD(state, zero.data(), zero.size()), "write state");
        const unsigned long long address = control;
        const unsigned long long generation = live::kGeneration;
        put("__hbfsim_control", address);
        put("__hbfsim_control_generation", generation);
        AccessAccountingConfig config{};
        if (accounting) {
            config.magic = hbfsim::device::kAccessAccountingMagic;
            config.version = hbfsim::device::kAccessAccountingVersion;
            config.struct_bytes = sizeof(config);
            config.enabled = 1;
        }
        put("__hbfsim_access_accounting_config", config);
        put("__hbfsim_access_accounting_counters", AccessAccountingCounters{});
    }

    // Device copy of the range table (control_snapshot.cuh) after the wait
    // track: the given records under the given generation.
    void write_snapshot(const SharedRangeRecord* records, std::uint32_t count,
                        std::uint64_t generation,
                        std::uint64_t copy_latency_ns = 0)
    {
        auto image = std::make_unique<hbfsim::device::ControlSnapshot>();
        auto header_copy = last_header;
        if (copy_latency_ns != 0) {
            header_copy.read_latency_ns = copy_latency_ns;
            header_copy.program_latency_ns = copy_latency_ns;
        }
        hbfsim::device::control_snapshot::build(*image, records, count, control,
                                                generation, 2, &header_copy);
        const auto offset = sizeof(DeviceTimingState) + sizeof(hbfsim::device::DeviceWaitTrack);
        ck(cuMemcpyHtoD(state + offset, image.get(),
                        offsetof(hbfsim::device::ControlSnapshot, ranges) +
                            sizeof(SharedRangeRecord) * count),
           "write snapshot");
    }
    SharedRangeRecord registered_range() const
    {
        SharedRangeRecord range{};
        range.base = data;
        range.length = std::uint64_t{pages} * live::kPageBytes;
        range.range_id = 1;
        range.mode = 1;
        range.permissions = 1;
        range.page_bytes = live::kPageBytes;
        return range;
    }

    // A FAST wait of latency_ns that the host ends by raising shutdown
    // after raise_after_ms; returns the kernel's wall time in ms and the
    // status every lane saw (sink holds status + loaded value, value 0).
    double shutdown_midwait(std::uint32_t raise_after_ms, std::vector<std::uint32_t>& sink_out)
    {
        CUstream kernel_stream{}, copy_stream{};
        ck(cuStreamCreate(&kernel_stream, CU_STREAM_NON_BLOCKING), "stream");
        ck(cuStreamCreate(&copy_stream, CU_STREAM_NON_BLOCKING), "stream");
        void* flag_host = nullptr;
        ck(cuMemHostAlloc(&flag_host, sizeof(std::uint64_t), 0), "host flag");
        *static_cast<std::uint64_t*>(flag_host) = 1;
        std::uint32_t layout = live::kSamePage, k = 1;
        void* args[] = {&data, &outside, &layout, &k, &pages, &sink};
        const auto begin = std::chrono::steady_clock::now();
        ck(cuLaunchKernel(kernel, 1, 1, 1, 32, 1, 1, 0, kernel_stream, args, nullptr),
           "launch");
        std::this_thread::sleep_for(std::chrono::milliseconds(raise_after_ms));
        ck(cuMemcpyHtoDAsync(control + offsetof(SharedControlHeader, shutdown), flag_host,
                             sizeof(std::uint64_t), copy_stream),
           "raise shutdown");
        ck(cuStreamSynchronize(kernel_stream), "kernel");
        const auto end = std::chrono::steady_clock::now();
        ck(cuStreamSynchronize(copy_stream), "copy");
        sink_out.resize(32);
        ck(cuMemcpyDtoH(sink_out.data(), sink, 32 * sizeof(std::uint32_t)), "read sink");
        cuMemFreeHost(flag_host);
        cuStreamDestroy(copy_stream);
        cuStreamDestroy(kernel_stream);
        return std::chrono::duration<double, std::milli>(end - begin).count();
    }

    Run launch(std::uint32_t layout, std::uint32_t blocks, std::uint32_t threads,
               std::uint32_t k)
    {
        if (std::size_t{blocks} * threads > sink_threads)
            throw std::runtime_error("sink too small");
        void* args[] = {&data, &outside, &layout, &k, &pages, &sink};
        ck(cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, nullptr, args, nullptr),
           "launch");
        ck(cuCtxSynchronize(), "synchronize");
        Run run{};
        ck(cuMemcpyDtoH(&run.state, state, sizeof(run.state)), "read state");
        run.counters = get<AccessAccountingCounters>("__hbfsim_access_accounting_counters");
        return run;
    }
};

struct Expect {
    const char* name;
    std::uint32_t layout;
    std::uint64_t in_lanes;       // lanes per warp step inside the range
    std::uint64_t groups;         // page groups per warp step (requests)
    std::uint64_t bytes_per_warp; // bytes over all 32 lanes per warp step
    std::uint64_t in_bytes_per_warp;
};

int failures = 0;

void expect_eq(const char* where, const char* what, unsigned long long got,
               unsigned long long want)
{
    if (got != want) {
        ++failures;
        std::fprintf(stderr, "FAIL %s: %s = %llu, expected %llu\n", where, what, got, want);
    }
}

void receipt(const char* name, bool accounting, const Run& run)
{
    const auto& c = run.counters;
    std::printf(
        "{\"case\":\"%s\",\"accounting\":%d,\"fast_requests\":%llu,"
        "\"fast_modeled_ns\":%llu,\"wait_events\":%llu,\"supported_accesses\":%llu,"
        "\"supported_bytes\":%llu,\"in_range_accesses\":%llu,"
        "\"in_range_intersection_bytes\":%llu,\"native_out_of_range_accesses\":%llu,"
        "\"native_out_of_range_bytes\":%llu,\"modeled_admitted_accesses\":%llu,"
        "\"service_completed_accesses\":%llu,\"service_completed_bytes\":%llu,"
        "\"service_requests\":%llu,\"unclassified_accesses\":%llu,"
        "\"counter_overflow\":%llu}\n",
        name, accounting ? 1 : 0, (unsigned long long)run.state.fast_requests,
        (unsigned long long)run.state.fast_modeled_ns,
        (unsigned long long)run.state.wait_events,
        (unsigned long long)c.supported_accesses, (unsigned long long)c.supported_bytes,
        (unsigned long long)c.in_range_accesses,
        (unsigned long long)c.in_range_intersection_bytes,
        (unsigned long long)c.native_out_of_range_accesses,
        (unsigned long long)c.native_out_of_range_bytes,
        (unsigned long long)c.modeled_admitted_accesses,
        (unsigned long long)c.service_completed_accesses,
        (unsigned long long)c.service_completed_bytes,
        (unsigned long long)c.service_requests,
        (unsigned long long)c.unclassified_accesses,
        (unsigned long long)c.counter_overflow);
}
}  // namespace

int main(int argc, char** argv)
{
    CUcontext context{};
    try {
        const char* ptx = argc > 1 ? argv[1] : HBFSIM_ACCESS_ACCOUNTING_LIVE_PTX;
        ck(cuInit(0), "init");
        CUdevice device{};
        ck(cuDeviceGet(&device, 0), "device");
        ck(cuCtxCreate(&context, nullptr, 0, device), "context");

        // 64 warps (8 blocks of 256 threads), 16 steps each.
        constexpr std::uint32_t blocks = 8, threads = 256, k = 16;
        constexpr std::uint64_t steps = std::uint64_t{blocks} * threads / 32 * k;
        const std::uint64_t per_request = hbfsim::device::fast_service_ns(
            kLatencyNs, live::kPageBytes, kBandwidth);
        Fixture f(ptx, 4096, std::size_t{blocks} * threads);
        const Expect cases[] = {
            {"same_page", live::kSamePage, 32, 1, 16 * 4 + 16 * 8, 16 * 4 + 16 * 8},
            {"lane_pages", live::kLanePages, 32, 32, 32 * 4, 32 * 4},
            {"out_of_range", live::kOutOfRange, 0, 0, 32 * 4, 0},
            {"half", live::kHalf, 16, 1, 32 * 4, 16 * 4},
        };
        for (const auto& e : cases) {
            f.reset(false);
            const auto off = f.launch(e.layout, blocks, threads, k);
            receipt(e.name, false, off);
            f.reset(true);
            const auto on = f.launch(e.layout, blocks, threads, k);
            receipt(e.name, true, on);
            const auto requests = steps * e.groups;
            const std::string off_name = std::string(e.name) + " accounting off";
            const std::string on_name = std::string(e.name) + " accounting on";
            // The model: one request per page group, accounting on or off.
            expect_eq(off_name.c_str(), "fast_requests", off.state.fast_requests, requests);
            expect_eq(off_name.c_str(), "fast_modeled_ns", off.state.fast_modeled_ns,
                      requests * per_request);
            expect_eq(on_name.c_str(), "fast_requests", on.state.fast_requests, requests);
            expect_eq(on_name.c_str(), "fast_modeled_ns", on.state.fast_modeled_ns,
                      requests * per_request);
            expect_eq(on_name.c_str(), "wait_events vs off", on.state.wait_events,
                      off.state.wait_events);
            // Accounting off leaves the counters alone.
            expect_eq(off_name.c_str(), "supported_accesses", off.counters.supported_accesses, 0);
            // Per-lane counters: every lane exactly once.
            const auto& c = on.counters;
            expect_eq(on_name.c_str(), "supported_accesses", c.supported_accesses, steps * 32);
            expect_eq(on_name.c_str(), "supported_bytes", c.supported_bytes,
                      steps * e.bytes_per_warp);
            expect_eq(on_name.c_str(), "in_range_accesses", c.in_range_accesses,
                      steps * e.in_lanes);
            expect_eq(on_name.c_str(), "in_range_intersection_bytes",
                      c.in_range_intersection_bytes, steps * e.in_bytes_per_warp);
            expect_eq(on_name.c_str(), "native_out_of_range_accesses",
                      c.native_out_of_range_accesses, steps * (32 - e.in_lanes));
            expect_eq(on_name.c_str(), "native_out_of_range_bytes",
                      c.native_out_of_range_bytes,
                      steps * (e.bytes_per_warp - e.in_bytes_per_warp));
            expect_eq(on_name.c_str(), "modeled_admitted_accesses",
                      c.modeled_admitted_accesses, steps * e.in_lanes);
            expect_eq(on_name.c_str(), "service_completed_accesses",
                      c.service_completed_accesses, steps * e.in_lanes);
            expect_eq(on_name.c_str(), "service_completed_bytes",
                      c.service_completed_bytes, steps * e.in_bytes_per_warp);
            expect_eq(on_name.c_str(), "service_requests", c.service_requests, requests);
            expect_eq(on_name.c_str(), "unclassified_accesses", c.unclassified_accesses, 0);
            expect_eq(on_name.c_str(), "counter_overflow", c.counter_overflow, 0);
        }
        // Which table the helper reads. The device copy is used when it is
        // current: a copy with no ranges makes every lane out of range even
        // though the host-mapped table has the range. A copy under another
        // generation, or one being rewritten, is ignored.
        {
            const auto range = f.registered_range();
            f.reset(true);
            f.write_snapshot(&range, 0, live::kGeneration);
            const auto empty = f.launch(live::kSamePage, blocks, threads, k);
            receipt("snapshot_without_range", true, empty);
            expect_eq("snapshot_without_range", "native_out_of_range_accesses",
                      empty.counters.native_out_of_range_accesses, steps * 32);
            expect_eq("snapshot_without_range", "fast_requests", empty.state.fast_requests, 0);
            f.reset(true);
            f.write_snapshot(&range, 0, live::kGeneration + 1);
            const auto stale = f.launch(live::kSamePage, blocks, threads, k);
            receipt("snapshot_other_generation", true, stale);
            expect_eq("snapshot_other_generation", "in_range_accesses",
                      stale.counters.in_range_accesses, steps * 32);
            expect_eq("snapshot_other_generation", "fast_requests",
                      stale.state.fast_requests, steps);
            f.reset(true);
            f.write_snapshot(&range, 1, live::kGeneration);
            const auto current = f.launch(live::kHalf, blocks, threads, k);
            receipt("snapshot_with_range", true, current);
            expect_eq("snapshot_with_range", "in_range_accesses",
                      current.counters.in_range_accesses, steps * 16);
            expect_eq("snapshot_with_range", "native_out_of_range_accesses",
                      current.counters.native_out_of_range_accesses, steps * 16);
            expect_eq("snapshot_with_range", "fast_requests", current.state.fast_requests, steps);
            // The fixed header fields come from the copy too: a copy whose
            // read latency differs from the host-mapped header's sets the
            // modeled time.
            f.reset(true);
            f.write_snapshot(&range, 1, live::kGeneration, 7 * kLatencyNs);
            const auto copied = f.launch(live::kSamePage, blocks, threads, k);
            receipt("snapshot_header_copy", true, copied);
            expect_eq("snapshot_header_copy", "fast_modeled_ns", copied.state.fast_modeled_ns,
                      steps * hbfsim::device::fast_service_ns(7 * kLatencyNs, live::kPageBytes,
                                                              kBandwidth));
            // Every lane outside the copy's envelope: the whole call returns
            // without grouping; counters as in the host-table run.
            for (const bool accounting : {false, true}) {
                f.reset(accounting);
                f.write_snapshot(&range, 1, live::kGeneration);
                const auto outside = f.launch(live::kOutOfRange, blocks, threads, k);
                receipt("snapshot_out_of_range", accounting, outside);
                expect_eq("snapshot_out_of_range", "fast_requests", outside.state.fast_requests, 0);
                expect_eq("snapshot_out_of_range", "native_out_of_range_accesses",
                          outside.counters.native_out_of_range_accesses,
                          accounting ? steps * 32 : 0);
                expect_eq("snapshot_out_of_range", "supported_accesses",
                          outside.counters.supported_accesses, accounting ? steps * 32 : 0);
            }
        }
        // A larger scattered case (every lane its own page, 4,096 warps x 16
        // steps = 2,097,152 requests, zero-injected wait): request count
        // exact; wall time printed for comparison across helpers.
        {
            Fixture big(ptx, 4096, std::size_t{512} * 256);
            big.reset(false);
            const auto begin = std::chrono::steady_clock::now();
            const auto run = big.launch(live::kLanePages, 512, 256, 16);
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - begin).count();
            std::printf("{\"case\":\"lane_pages_large\",\"fast_requests\":%llu,\"wall_ms\":%.3f}\n",
                        (unsigned long long)run.state.fast_requests, ms);
            expect_eq("lane_pages_large", "fast_requests", run.state.fast_requests,
                      std::uint64_t{512} * 256 * 16);
        }
        // The FAST wait reads only the GPU clock and polls the host liveness
        // flags once per 100 us: a 2 s modeled wait still ends with
        // DaemonLost soon after the host raises shutdown 20 ms in.
        {
            f.reset(false, 2'000'000'000ULL, false);
            std::vector<std::uint32_t> lanes;
            const double wall_ms = f.shutdown_midwait(20, lanes);
            std::printf("{\"case\":\"shutdown_midwait\",\"wall_ms\":%.3f,\"lane0_status\":%u}\n",
                        wall_ms, lanes.empty() ? 0U : lanes[0]);
            bool all_lost = lanes.size() == 32;
            for (auto value : lanes)
                all_lost = all_lost &&
                           value == static_cast<std::uint32_t>(hbfsim::device::RequestStatus::DaemonLost);
            expect_eq("shutdown_midwait", "every lane DaemonLost", all_lost ? 1 : 0, 1);
            expect_eq("shutdown_midwait", "ended within 200 ms", wall_ms < 200.0 ? 1 : 0, 1);
        }
        cuCtxDestroy(context);
        if (failures != 0) {
            std::printf("{\"status\":\"FAIL\",\"failures\":%d}\n", failures);
            return 1;
        }
        std::puts("{\"status\":\"PASS\"}");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        if (context) {
            cuCtxDestroy(context);
        }
        return 1;
    }
}
#endif