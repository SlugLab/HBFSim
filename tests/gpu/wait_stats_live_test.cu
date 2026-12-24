// Synthetic wait-accounting truth kernels (WAITACC-design section 8.1 case
// table) plus the original live check of the FAST-path wait counters.
//
// Every case runs a synthetic kernel on a hand-built control region with the
// analytic single-channel FAST model (or one HBF pool with the per-launch page
// filter for the -a3 cases), time_scale 1, and compares what the device
// reports with an analytic value:
//   chain shape: every warp does k serially dependent reads; all 32 lanes read
//   one page per read, so one modeled access per warp and step;
//   split shape (T5b): half the warps do k reads, the other half read,
//   spin for 16 ms, then read;
//   spin-read shape (T7): the first n warps of each block read once, then
//   every warp spins.
// The v1 JSON field "exposed_ns" reports critical_wait_ns for compatibility:
// the largest cumulative charge of one warp per launch. Multiple waves and
// other warps' independent work change wall time separately. Keep native
// and zero-injected controls distinct from this counter.
//
// Usage:
//   wait_stats_live_test [PTX] [--ptx PTX] [--cases all|ID,ID,...] [--json FILE]
//                        [--list]
// Exit: 0 every selected case passed, 1 a case failed, 2 usage error,
//       77 no CUDA device (ctest skip).
// Build: the PTX half with -DHBFSIM_LIVE_DEVICE_IMAGE=1, the host half as a
// normal executable (cmake/packages/time.cmake). Run every GPU invocation
// under the machine's GPU lock.
#include "../../src/cuda_runtime/device/hbf_device.cuh"
#include <hbfsim/arch_pool.hpp>
#include <hbfsim/control_flags.hpp>
#include <cstddef>
#include <cstdint>

namespace live {
constexpr std::uint32_t kPageBytes = 4096;
constexpr std::uint64_t kGeneration = 11;

enum Shape : std::uint32_t { kChain = 0, kSplit = 1, kSpinRead = 2 };

// Kernel parameters, passed by value.
struct SynthParams {
    std::uint32_t shape;
    std::uint32_t instrumented;  // 0: native, no helper call
    std::uint32_t k_even;        // chain: reads of even warps (global index)
    std::uint32_t k_odd;         // chain: reads of odd warps
    std::uint32_t split_block;   // split: blocks >= split_block read-spin-read
    std::uint32_t readers;       // spin-read: warps of a block that read once
    std::uint32_t pages;         // page = (warp * stride + i) % pages
    std::uint32_t stride;
    std::uint64_t spin_iters;
};
// T1/T4 only: one helper call per warp per step, 64 warps x 16 steps.
struct Observation {
    std::uint64_t arrival, transfer, begin, end;
};
struct Trace {
    std::uint32_t steps[64];
    Observation events[64][16];
};
}  // namespace live

#ifdef HBFSIM_LIVE_DEVICE_IMAGE
extern "C" __device__ live::Trace* wait_trace = nullptr;
__device__ void trace_wait(std::uint64_t arrival, std::uint64_t transfer,
                           std::uint64_t begin, std::uint64_t end)
{
    if (!wait_trace) return;
    const auto warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= 64) return;
    const auto step = wait_trace->steps[warp]++;
    if (step < 16)
        wait_trace->events[warp][step] = {arrival, transfer, begin, end};
}
#define HBFSIM_TEST_TRACE_FAST_WAIT trace_wait
#include "../../src/cuda_runtime/device/hbf_device.cu"

namespace {
__device__ std::uint32_t synth_read(const std::uint32_t* data, std::uint64_t page,
                                    std::uint32_t lane, std::uint32_t value,
                                    bool instrumented)
{
    const auto* address = data + page * (live::kPageBytes / 4) + lane + value;
    if (instrumented) {
        (void)__hbfsim_resolve(reinterpret_cast<std::uint64_t>(address), 4, 0);
    }
    return *reinterpret_cast<const volatile std::uint32_t*>(address);
}

// A fixed number of dependent integer steps with no memory access.
__device__ std::uint32_t synth_spin(std::uint64_t iterations, std::uint32_t seed)
{
    std::uint32_t x = seed;
    for (std::uint64_t i = 0; i < iterations; ++i) {
        x = x * 1664525U + 1013904223U;
    }
    return x;
}

__device__ void synth_body(const std::uint32_t* data, live::SynthParams p,
                           std::uint32_t* sink)
{
    const auto warps_per_block = (blockDim.x + 31) / 32;
    const auto warp_in_block = threadIdx.x / 32;
    const auto warp = static_cast<std::uint64_t>(blockIdx.x) * warps_per_block +
                      warp_in_block;
    const auto lane = threadIdx.x % 32;
    const bool instrumented = p.instrumented != 0;
    std::uint32_t value = 0;
    std::uint32_t sum = 0;
    const auto first_page = warp * p.stride;
    if (p.shape == live::kChain) {
        const auto k = (warp & 1) != 0 ? p.k_odd : p.k_even;
        for (std::uint32_t i = 0; i < k; ++i) {
            // The next address depends on the value just read (always 0), so
            // a warp's reads are serially dependent.
            value = synth_read(data, (first_page + i) % p.pages, lane, value,
                               instrumented);
            sum += value;
        }
    } else if (p.shape == live::kSplit) {
        if (blockIdx.x < p.split_block) {
            for (std::uint32_t i = 0; i < p.k_even; ++i) {
                value = synth_read(data, (first_page + i) % p.pages, lane, value,
                                   instrumented);
                sum += value;
            }
        } else {
            value = synth_read(data, first_page % p.pages, lane, value,
                               instrumented);
            // Fixed iteration counts drift when the SM clock changes.
            // Hold the work duration constant on the GPU clock instead.
            auto x = value;
            const auto start = gpu_time_ns();
            do {
                x = x * 1664525U + 1013904223U;
            } while (gpu_time_ns() - start < 16'000'000);
            // Make the second read depend on the spin, so it cannot be issued
            // before the spin ends (x is never all ones in practice; if it
            // were, the read would move one word inside the same page).
            const std::uint32_t dependent = x == 0xffffffffU ? 1U : 0U;
            value = synth_read(data, (first_page + 1) % p.pages, lane,
                               value + dependent, instrumented);
            sum += value + x;
        }
    } else {
        if (warp_in_block < p.readers) {
            value = synth_read(data, first_page % p.pages, lane, value,
                               instrumented);
        }
        sum += synth_spin(p.spin_iters, value);
    }
    sink[static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x] = sum;
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256)
    wait_synth(const std::uint32_t* data, live::SynthParams p, std::uint32_t* sink)
{
    extern __shared__ std::uint32_t occupancy_only[];  // sized by the launch
    (void)occupancy_only;
    synth_body(data, p, sink);
}

extern "C" __global__ void __launch_bounds__(1024)
    wait_synth_wide(const std::uint32_t* data, live::SynthParams p,
                    std::uint32_t* sink)
{
    synth_body(data, p, sink);
}

// The original live kernel (case "legacy").
extern "C" __global__ void wait_stats_live(const std::uint32_t* data,
                                           std::uint32_t k,
                                           std::uint32_t pages,
                                           std::uint32_t* sink)
{
    const auto thread = blockIdx.x * blockDim.x + threadIdx.x;
    const auto warp = thread / 32;
    const auto lane = threadIdx.x % 32;
    std::uint32_t value = 0;
    std::uint32_t sum = 0;
    for (std::uint32_t i = 0; i < k; ++i) {
        const auto page = (static_cast<std::uint64_t>(warp) * k + i) % pages;
        const auto* address =
            data + page * (live::kPageBytes / 4) + lane + value;
        (void)__hbfsim_resolve(reinterpret_cast<std::uint64_t>(address), 4, 0);
        value = *reinterpret_cast<const volatile std::uint32_t*>(address);
        sum += value;
    }
    sink[thread] = sum;
}
#else
#include <cuda.h>
#include "../../src/cuda_runtime/device/control_snapshot.cuh"
#include <memory>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using hbfsim::device::DeviceTimingState;
using hbfsim::device::DeviceWaitTrack;
using hbfsim::device::PageEntry;
using hbfsim::device::SharedCompletionSlot;
using hbfsim::device::SharedControlHeader;
using hbfsim::device::SharedRangeRecord;
using hbfsim::device::SharedRequestSlot;
using u64 = std::uint64_t;

constexpr std::uint32_t kRing = 2;
constexpr std::uint32_t kDataPages = 65'536;          // 256 MiB
constexpr std::size_t kSinkThreads = 2'000'000;
constexpr int kNoDevice = 77;

void ck(CUresult status, const char* what)
{
    if (status == CUDA_SUCCESS) {
        return;
    }
    const char* text = "CUDA error";
    cuGetErrorString(status, &text);
    throw std::runtime_error(std::string(what) + ": " + text);
}

void require(bool value, const std::string& what)
{
    if (!value) {
        throw std::runtime_error(what);
    }
}

std::size_t control_bytes()
{
    return sizeof(SharedControlHeader) +
           sizeof(SharedRangeRecord) * hbfsim::device::kRangeCapacity +
           sizeof(SharedRequestSlot) * kRing +
           sizeof(SharedCompletionSlot) * kRing + sizeof(PageEntry) * kRing;
}

// The model a case runs under.
struct Model {
    u64 latency_ns = 500'000;
    u64 bandwidth_bytes_per_s = 1'024'000'000'000ULL;  // 4 ns per 4 KiB page
    bool zero_injected = false;
    bool pool = false;  // one HBF pool (a3 parameters) with the page filter
    u64 pool_bandwidth_bytes_per_s = 1'536'000'000'000ULL;
};

// What the device reports for one case, under the names of WAITACC 5.7.
// read_counters() is the only place that knows the device layout; the v2
// fields stay empty until the device provides them.
struct Counters {
    u64 wait_events{};
    u64 charged_wait_ns{};
    u64 realized_wait_ns{};
    u64 exposed_wait_ns{};  // v1 JSON alias for critical_wait_ns
    u64 fast_requests{};
    u64 fast_modeled_ns{};
    std::vector<u64> launch_exposed_ns;  // per launch, from the wait track
    std::optional<u64> launches, warps, wait_steps, queue_bound_events,
        floor_wait_ns, step_wait_ns, exposed_hi_ns, max_wait_ns, real_span_ns,
        single_wave_launches, absorbed_ns, overlap_steps, slot_key_errors,
        slot_conflicts, entry_conflicts, resident_milli, wait_mode;
};
constexpr const char* kExposedSource = "critical_wait_ns";

struct Fixture {
    CUmodule module{};
    CUfunction synth{}, synth_wide{}, legacy{};
    CUdeviceptr control{}, state{}, data{}, sink{}, pool{}, trace{};
    u64 pool_bytes{};
    hbfsim::arch::ArchPoolLayout pool_layout{};
    CUevent begin{}, end{};
    int sms{};

    explicit Fixture(const char* ptx_path)
    {
        std::ifstream input(ptx_path, std::ios::binary);
        require(bool(input), std::string("open PTX ") + ptx_path);
        std::string ptx{std::istreambuf_iterator<char>(input), {}};
        ck(cuModuleLoadData(&module, ptx.c_str()), "load PTX");
        ck(cuModuleGetFunction(&synth, module, "wait_synth"), "wait_synth");
        ck(cuModuleGetFunction(&synth_wide, module, "wait_synth_wide"),
           "wait_synth_wide");
        ck(cuModuleGetFunction(&legacy, module, "wait_stats_live"), "wait_stats_live");
        ck(cuMemAlloc(&control, control_bytes()), "alloc control");
        ck(cuMemAlloc(&trace, sizeof(live::Trace)), "alloc trace");
        ck(cuMemAlloc(&state, hbfsim::device::kDeviceStateBytes), "alloc state");
        ck(cuMemAlloc(&data, std::size_t{kDataPages} * live::kPageBytes), "alloc data");
        ck(cuMemsetD8(data, 0, std::size_t{kDataPages} * live::kPageBytes), "clear data");
        ck(cuMemAlloc(&sink, kSinkThreads * sizeof(std::uint32_t)), "alloc sink");
        pool_layout = hbfsim::arch::arch_pool_layout(
            0, 0, hbfsim::arch::kDefaultFilterSlots / hbfsim::arch::kFilterWays,
            hbfsim::arch::kFilterWays);
        pool_bytes = pool_layout.total_bytes;
        ck(cuMemAlloc(&pool, pool_bytes), "alloc pool table");
        ck(cuEventCreate(&begin, CU_EVENT_DEFAULT), "event");
        ck(cuEventCreate(&end, CU_EVENT_DEFAULT), "event");
        CUdevice device{};
        ck(cuCtxGetDevice(&device), "device");
        ck(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device),
           "SM count");
        // 48 KiB of dynamic shared memory is the default limit; allow it
        // explicitly anyway so T3 does not depend on the default.
        ck(cuFuncSetAttribute(synth, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                              48 * 1024),
           "dynamic shared memory");
    }
    ~Fixture()
    {
        if (end) cuEventDestroy(end);
        if (begin) cuEventDestroy(begin);
        if (pool) cuMemFree(pool);
        if (sink) cuMemFree(sink);
        if (data) cuMemFree(data);
        if (trace) cuMemFree(trace);
        if (state) cuMemFree(state);
        if (control) cuMemFree(control);
        if (module) cuModuleUnload(module);
    }

    // Fresh control region, fresh pool table and zeroed counters.
    void reset(const Model& model, std::uint32_t pages)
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
        h->reserved0 = model.zero_injected ? hbfsim::control_flags::kZeroInjectedWait : 0U;
        h->control_generation = live::kGeneration;
        h->read_latency_ns = model.latency_ns;
        h->program_latency_ns = model.latency_ns;
        h->aggregate_bandwidth_bytes_per_s = model.bandwidth_bytes_per_s;
        h->timing_model = 1;  // FAST
        h->device_state_address = state;
        h->device_state_bytes = hbfsim::device::kDeviceStateBytes;
        h->producer_mode = hbfsim::device::kProducerModeGpuExclusive;
        h->device_state_generation = live::kGeneration;
        if (model.pool) {
            write_pool_table(model);
            h->reserved_device_state[hbfsim::arch::kHeaderTableAddressSlot] = pool;
            h->reserved_device_state[hbfsim::arch::kHeaderTableBytesSlot] =
                sizeof(hbfsim::arch::ArchPoolTable);
        }
        auto* range = reinterpret_cast<SharedRangeRecord*>(bytes.data() + h->range_offset);
        *range = {};
        range->base = data;
        range->length = u64{pages} * live::kPageBytes;
        range->file_offset = 0;
        range->range_id = 1;
        range->mode = 1;
        range->permissions = 1;
        range->page_bytes = live::kPageBytes;
        ck(cuMemcpyHtoD(control, bytes.data(), bytes.size()), "write control");
        std::vector<std::byte> zero(hbfsim::device::kDeviceStateBytes);
        auto* initial = reinterpret_cast<DeviceTimingState*>(zero.data());
        initial->magic = hbfsim::device::kDeviceTimingStateMagic;
        initial->generation = live::kGeneration;
        ck(cuMemcpyHtoD(state, zero.data(), zero.size()), "write state");
        // Publish the same range snapshot as the GPU-exclusive runtime.
        auto image = std::make_unique<hbfsim::device::ControlSnapshot>();
        hbfsim::device::control_snapshot::build(*image, range, 1, control,
                                                live::kGeneration, 2, h);
        ck(cuMemcpyHtoD(state + sizeof(DeviceTimingState) + sizeof(DeviceWaitTrack),
                        image.get(), offsetof(hbfsim::device::ControlSnapshot, ranges) +
                            sizeof(SharedRangeRecord)), "write snapshot");
        const unsigned long long address = control;
        const unsigned long long generation = live::kGeneration;
        put("__hbfsim_control", address);
        put("__hbfsim_control_generation", generation);
    }

    // One pool with the parameters of configs/profiles/arch/a3.json (HBF,
    // one stack, 4 KiB pages, 20 us read latency unless overridden, no link,
    // no HBM cache) and the per-launch page filter with the default slots,
    // laid out as profile.cpp make_arch_pool_image does.
    void write_pool_table(const Model& model)
    {
        ck(cuMemsetD8(pool, 0, pool_bytes), "clear pool table");
        hbfsim::arch::ArchPoolTable table{};
        table.magic = hbfsim::arch::kTableMagic;
        table.version = hbfsim::arch::kTableVersion;
        table.table_bytes = sizeof(table);
        table.generation = live::kGeneration;
        table.pool_count = 1;
        table.default_pool = 0;
        auto& p = table.pools[0];
        p.read_latency_ns = model.latency_ns;
        p.program_latency_ns = 100'000;
        p.bandwidth_bytes_per_s = model.pool_bandwidth_bytes_per_s;
        p.stacks = 1;
        p.page_bytes = live::kPageBytes;
        p.kind = static_cast<std::uint32_t>(hbfsim::arch::PoolKind::Hbf);
        p.flags = hbfsim::arch::kPoolPresent;
        p.id = 0;
        table.flags = hbfsim::arch::kTableFilterEnabled;
        table.filter.ways = hbfsim::arch::kFilterWays;
        table.filter.sets = hbfsim::arch::kDefaultFilterSlots / hbfsim::arch::kFilterWays;
        table.filter.policy =
            static_cast<std::uint32_t>(hbfsim::arch::ReplacementPolicy::Clock);
        table.filter.page_bytes = live::kPageBytes;
        table.filter.sets_address = pool + pool_layout.filter_sets_offset;
        table.filter.entries_address = pool + pool_layout.filter_entries_offset;
        table.allocation_bytes = pool_bytes;
        ck(cuMemcpyHtoD(pool, &table, sizeof(table)), "write pool table");
    }

    template <class T> void put(const char* name, const T& value)
    {
        CUdeviceptr pointer{};
        std::size_t size{};
        ck(cuModuleGetGlobal(&pointer, &size, module, name), name);
        require(size == sizeof(value), std::string("symbol size ") + name);
        ck(cuMemcpyHtoD(pointer, &value, sizeof(value)), name);
    }

    CUfunction kernel_for(std::uint32_t threads) const
    {
        return threads > 256 ? synth_wide : synth;
    }

    // Launches one synthetic kernel and returns its duration (CUDA events).
    double launch(std::uint32_t blocks, std::uint32_t threads, std::uint32_t shared,
                  live::SynthParams p)
    {
        require(std::size_t{blocks} * threads <= kSinkThreads, "sink too small");
        void* args[] = {&data, &p, &sink};
        ck(cuEventRecord(begin, nullptr), "record");
        ck(cuLaunchKernel(kernel_for(threads), blocks, 1, 1, threads, 1, 1, shared,
                          nullptr, args, nullptr),
           "launch");
        ck(cuEventRecord(end, nullptr), "record");
        ck(cuEventSynchronize(end), "synchronize");
        float ms = 0;
        ck(cuEventElapsedTime(&ms, begin, end), "elapsed");
        return ms;
    }

    int resident_blocks(std::uint32_t threads, std::uint32_t shared) const
    {
        int per_sm = 0;
        ck(cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel_for(threads),
                                                       static_cast<int>(threads),
                                                       shared),
           "occupancy");
        return per_sm * sms;
    }

    Counters read_counters()
    {
        ck(cuCtxSynchronize(), "synchronize");
        DeviceTimingState s{};
        ck(cuMemcpyDtoH(&s, state, sizeof(s)), "read state");
        require(s.poisoned == 0, "state poisoned");
        std::vector<u64> launch_max(hbfsim::device::kWaitTrackLaunchSlots);
        ck(cuMemcpyDtoH(launch_max.data(), state + sizeof(DeviceTimingState),
                        launch_max.size() * sizeof(u64)),
           "read wait track");
        Counters c{};
        c.wait_events = s.wait_events;
        c.charged_wait_ns = s.charged_wait_ns;
        c.realized_wait_ns = s.realized_wait_ns;
        c.exposed_wait_ns = s.critical_wait_ns;
        c.fast_requests = s.fast_requests;
        c.fast_modeled_ns = s.fast_modeled_ns;
        constexpr u64 mask =
            (u64{1} << hbfsim::device::kWaitTrackValueBits) - 1;
        for (const auto entry : launch_max) {
            if (entry != 0) {
                c.launch_exposed_ns.push_back(entry & mask);
            }
        }
        return c;
    }
};

double median(std::vector<double> values)
{
    require(!values.empty(), "median of nothing");
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

// ---------------------------------------------------------------- checks

struct Check {
    std::string name;
    std::string rule;
    bool available{true};
    double measured{0};
    double lo{0}, hi{0};
    bool pass{false};
};

struct CaseResult {
    std::string id;
    std::string kernel;
    std::string model;
    double truth_ns{-1};  // -1: no analytic truth
    std::string tolerance;
    double exposed_ns{0};
    double native_ms{-1}, nominal_ms{-1}, zero_ms{-1};
    std::vector<Check> checks;
    std::vector<std::pair<std::string, std::string>> info;
    bool recorded_only{false};  // no pass/fail (T7)
    std::string error;

    void range(const std::string& name, double measured, double lo, double hi,
               const std::string& rule)
    {
        checks.push_back({name, rule, true, measured, lo, hi,
                          measured >= lo && measured <= hi});
    }
    void exact(const std::string& name, double measured, double expected)
    {
        range(name, measured, expected, expected, "exact");
    }
    void within(const std::string& name, double measured, double expected,
                double fraction)
    {
        std::ostringstream rule;
        rule << "+-" << fraction * 100 << "%";
        range(name, measured, expected * (1 - fraction), expected * (1 + fraction),
              rule.str());
    }
    // A check on a counter the device does not report yet.
    void counter(const std::string& name, const std::optional<u64>& value,
                 double lo, double hi, const std::string& rule)
    {
        if (!value) {
            checks.push_back({name, rule, false, 0, lo, hi, false});
            return;
        }
        range(name, double(*value), lo, hi, rule);
    }
    void note(const std::string& key, const std::string& value)
    {
        info.emplace_back(key, value);
    }
    void note(const std::string& key, double value)
    {
        std::ostringstream text;
        text.precision(17);
        text << value;
        info.emplace_back(key, text.str());
    }
    bool pass() const
    {
        if (!error.empty()) {
            return false;
        }
        return std::all_of(checks.begin(), checks.end(), [](const Check& c) {
            return !c.available || c.pass;
        });
    }
    std::vector<std::string> unavailable() const
    {
        std::vector<std::string> names;
        for (const auto& c : checks) {
            if (!c.available) names.push_back(c.name);
        }
        return names;
    }
};

std::string model_text(const Model& m)
{
    std::ostringstream t;
    if (m.pool) {
        t << "pool a3: read " << m.latency_ns << " ns, bandwidth "
          << m.pool_bandwidth_bytes_per_s << " B/s, 1 stack, per_launch_page filter";
    } else {
        t << "single channel: read " << m.latency_ns << " ns, transfer "
          << hbfsim::device::fast_transfer_ns(live::kPageBytes, m.bandwidth_bytes_per_s)
          << " ns per 4 KiB request";
    }
    t << (m.zero_injected ? ", zero_injected" : ", nominal");
    return t.str();
}

// The v2 checks of a chain case that the device cannot answer yet; listed
// so that the JSON shows what the case will check once they exist.
void v2_anomalies(CaseResult& r, const Counters& c)
{
    r.counter("slot_conflicts", c.slot_conflicts, 0, 0, "exact");
    r.counter("entry_conflicts", c.entry_conflicts, 0, 0, "exact");
    r.counter("slot_key_errors", c.slot_key_errors, 0, 0, "exact");
}

// ---------------------------------------------------------------- runner

struct Shape {
    std::uint32_t blocks, threads, shared;
    live::SynthParams p;
};

live::SynthParams chain(std::uint32_t k_even, std::uint32_t k_odd,
                        std::uint32_t pages = kDataPages)
{
    live::SynthParams p{};
    p.shape = live::kChain;
    p.instrumented = 1;
    p.k_even = k_even;
    p.k_odd = k_odd;
    p.pages = pages;
    p.stride = std::max(k_even, k_odd);
    return p;
}

struct Runner {
    Fixture& f;
    std::map<std::string, Counters> nominal_of;  // for T9

    double native_wall(const Shape& s, int repeats = 3)
    {
        auto p = s.p;
        p.instrumented = 0;
        (void)f.launch(s.blocks, s.threads, s.shared, p);  // warm-up
        std::vector<double> ms;
        for (int i = 0; i < repeats; ++i) {
            ms.push_back(f.launch(s.blocks, s.threads, s.shared, p));
        }
        return median(ms);
    }

    // Native, then nominal (counters after the first nominal launch; wall =
    // median over nominal_repeats launches), then one zero-injected launch.
    Counters run_three(CaseResult& r, const Shape& s, Model model,
                       int nominal_repeats = 1)
    {
        r.model = model_text(model);
        r.native_ms = native_wall(s);
        model.zero_injected = false;
        f.reset(model, s.p.pages);
        const bool trace = r.id == "T1" || r.id == "T4";
        if (trace) {
            ck(cuMemsetD8(f.trace, 0, sizeof(live::Trace)), "clear trace");
            f.put("wait_trace", f.trace);
        }
        std::vector<double> ms{f.launch(s.blocks, s.threads, s.shared, s.p)};
        const auto counters = f.read_counters();
        if (trace) {
            f.put("wait_trace", CUdeviceptr{});
            check_trace(r, counters, model.latency_ns, r.id == "T4" ? 4096 : 4);
        }
        for (int i = 1; i < nominal_repeats; ++i) {
            ms.push_back(f.launch(s.blocks, s.threads, s.shared, s.p));
        }
        r.nominal_ms = median(ms);
        if (nominal_repeats > 1) {
            r.note("nominal_repeats", nominal_repeats);
            r.note("nominal_min_ms", *std::min_element(ms.begin(), ms.end()));
            r.note("nominal_max_ms", *std::max_element(ms.begin(), ms.end()));
        }
        model.zero_injected = true;
        f.reset(model, s.p.pages);
        r.zero_ms = f.launch(s.blocks, s.threads, s.shared, s.p);
        if (trace) {
            const auto zero = f.read_counters();
            r.exact("zero.wait_events", double(zero.wait_events), 1024);
            r.exact("zero.realized_wait_ns", double(zero.realized_wait_ns), 0);
        }
        r.exposed_ns = double(counters.exposed_wait_ns);
        record_counters(r, counters);
        return counters;
    }

    static void record_counters(CaseResult& r, const Counters& c)
    {
        r.note("wait_events", double(c.wait_events));
        r.note("charged_wait_ns", double(c.charged_wait_ns));
        r.note("realized_wait_ns", double(c.realized_wait_ns));
        r.note("exposed_wait_ns(" + std::string(kExposedSource) + ")",
               double(c.exposed_wait_ns));
        r.note("fast_requests", double(c.fast_requests));
        r.note("fast_modeled_ns", double(c.fast_modeled_ns));
        std::ostringstream per_launch;
        for (std::size_t i = 0; i < c.launch_exposed_ns.size(); ++i) {
            per_launch << (i ? "," : "") << c.launch_exposed_ns[i];
        }
        r.note("per_launch_exposed_ns(wait track)", per_launch.str());
    }

    // Spin iterations that make the native kernel take about target_ms.
    std::uint64_t calibrate(Shape s, double target_ms)
    {
        s.p.instrumented = 0;
        s.p.spin_iters = 1 << 16;
        double ms = 0;
        for (int i = 0; i < 12; ++i) {
            ms = f.launch(s.blocks, s.threads, s.shared, s.p);
            if (ms >= 0.25 * target_ms) break;
            s.p.spin_iters *= 4;
        }
        require(ms > 0, "spin calibration");
        // Kernels of full 1,024-thread blocks vary by several percent from
        // launch to launch; scale from the median of three.
        ms = median({ms, f.launch(s.blocks, s.threads, s.shared, s.p),
                     f.launch(s.blocks, s.threads, s.shared, s.p)});
        return static_cast<std::uint64_t>(double(s.p.spin_iters) * target_ms / ms);
    }

    // T2b is a single-residency check. With 170 SMs and three 256-thread
    // blocks per SM the last two blocks would start a second wave. Repack
    // the same 4,096 warps without changing the page stream or latency.
    CaseResult resident_chain(const std::string& id, Model model)
    {
        for (unsigned threads : {256u, 1024u, 512u, 128u}) {
            const auto blocks = 4096u * 32 / threads;
            if (f.resident_blocks(threads, 0) >= static_cast<int>(blocks))
                return chain_case(id, blocks, threads, 0, 16, 16, model);
        }
        throw std::runtime_error(id + ": device cannot host 4,096 resident warps");
    }

    // Reconstruct the charges from reservation timestamps independently of
    // fast_ready and the hardware warp-slot reduction. The helper enters
    // the wait loop after it reserves the channel, not on arrival.
    void check_trace(CaseResult& r, const Counters& c, u64 latency, u64 transfer)
    {
        live::Trace trace{};
        ck(cuMemcpyDtoH(&trace, f.trace, sizeof(trace)), "read trace");
        u64 charged = 0, spin = 0, longest = 0;
        std::vector<u64> transfers;
        for (unsigned warp = 0; warp < 64; ++warp) {
            require(trace.steps[warp] == 16, "missing or duplicate warp step");
            u64 sum = 0, previous = 0;
            for (const auto& e : trace.events[warp]) {
                const auto ready = std::max(e.arrival + latency, e.transfer);
                require(e.arrival >= previous && e.transfer >= e.arrival + transfer &&
                        e.begin >= e.arrival && e.end >= e.begin && e.end >= ready,
                        "invalid reservation or early completion");
                previous = e.end;
                transfers.push_back(e.transfer);
                sum += ready - e.arrival;
                spin += e.end - e.begin;
            }
            charged += sum;
            longest = std::max(longest, sum);
        }
        r.note("traced_spin_ns", double(spin));
        r.exact("realized_wait_ns", double(c.realized_wait_ns), double(spin));
        r.exact("charged_wait_ns(trace)", double(c.charged_wait_ns), double(charged));
        r.exact("critical_wait_ns(trace)", double(c.exposed_wait_ns), double(longest));
        if (r.id == "T4") {
            // Once the 64 readers saturate the channel, successive transfers
            // must be contiguous even though each warp spends time reissuing.
            std::sort(transfers.begin(), transfers.end());
            for (std::size_t i = 1; i < transfers.size(); ++i)
                require(transfers[i] - transfers[i - 1] == transfer, "channel gap or collision");
            r.truth_ns = double(longest);
            r.exact("channel_span_ns", double(transfers.back() - transfers.front() + transfer),
                    double(transfers.size() * transfer));
        }
    }

    // Chain cases T1, T2, T2b, T3, T3b, T3c, T4, T5a and the pool variants.
    // groups = number of successive groups of resident blocks.
    CaseResult chain_case(const std::string& id, std::uint32_t blocks,
                          std::uint32_t threads, std::uint32_t shared,
                          std::uint32_t k_even, std::uint32_t k_odd, Model model)
    {
        CaseResult r;
        r.id = id;
        Shape s{blocks, threads, shared, chain(k_even, k_odd)};
        const auto resident = f.resident_blocks(threads, shared);
        require(resident > 0, "kernel does not fit on an SM");
        const auto groups = (blocks + resident - 1) / resident;
        const double warps = double(blocks) * threads / 32.0;
        std::ostringstream k;
        k << blocks << " x " << threads << " threads, " << shared
          << " B dynamic shared, k " << k_even;
        if (k_odd != k_even) k << " (odd warps " << k_odd << ")";
        k << ", " << resident << " blocks resident, " << groups << " group(s)";
        r.kernel = k.str();
        r.note("warps", warps);
        r.note("resident_blocks", double(resident));
        r.note("groups", double(groups));
        const auto counters = run_three(r, s, model, id == "T2" ? 5 : 1);
        nominal_of[id] = counters;
        const double kmax = std::max(k_even, k_odd);
        const double steps = warps / 2 * k_even + warps / 2 * k_odd;
        const double d = double(model.latency_ns);
        r.exact("wait_events", double(counters.wait_events), steps);
        r.counter("warps", counters.warps, warps, warps, "exact");
        r.counter("wait_steps", counters.wait_steps, steps, steps, "exact");
        // Latency-bound cases: every charge is the latency exactly.
        const double latency_bound_charge = steps * d;
        if (id == "T4") {
            r.tolerance = "exact per-warp charges and serialized transfer span";
            r.range("nominal_kernel_ms", r.nominal_ms, steps * 4096.0 / 1e6, 1e9,
                    "at least the full channel span");
            r.counter("floor_wait_ns", counters.floor_wait_ns, latency_bound_charge,
                      latency_bound_charge, "exact");
            r.counter("queue_bound_events", counters.queue_bound_events, 1000 - 24,
                      1000 + 24, "1,000 +-24");
            r.counter("real_span_ns", counters.real_span_ns, steps * 4096,
                      1.01 * steps * 4096, "[1.00, 1.01] x truth");
            r.counter("absorbed_ns", counters.absorbed_ns, 0, 1000.0 * 3000,
                      "<= 1,000 x 3,000");
        } else {
            r.truth_ns = kmax * d;
            if (model.pool) {
                // Every request also pays its place on the pool's queue, at
                // most behind one request of each other warp.
                r.range("charged_wait_ns", double(counters.charged_wait_ns), latency_bound_charge,
                        latency_bound_charge +
                            steps * warps * double(hbfsim::arch::stack_transfer_ns(
                                                live::kPageBytes, 1, model.pool_bandwidth_bytes_per_s)),
                        "[latency, latency + queue]");
            } else {
                r.exact("charged_wait_ns", double(counters.charged_wait_ns),
                        latency_bound_charge);
            }
            r.counter("floor_wait_ns", counters.floor_wait_ns, latency_bound_charge,
                      latency_bound_charge, "exact");
            r.counter("queue_bound_events", counters.queue_bound_events, 0, 0,
                      "exact");
            if (model.pool) {
                // Each warp touches k distinct pages; the filter charges each
                // page once. Bracket: lower = k x floor (idle channel), upper
                // = k x (floor + warps x per-page transfer) (every request of
                // a round queued behind all the others).
                const double x = double(hbfsim::arch::stack_transfer_ns(
                    live::kPageBytes, 1, model.pool_bandwidth_bytes_per_s));
                const double upper = kmax * (d + warps * x);
                r.tolerance = "exposed in [k x floor, k x (floor + warps x transfer)]";
                r.range("exposed_wait_ns", r.exposed_ns, r.truth_ns, upper,
                        "[k x floor, k x (floor + warps x transfer)]");
                r.exact("charged_pages(fast_requests)", double(counters.fast_requests),
                        steps);
                r.note("per_page_transfer_ns", x);
            } else if (groups == 1 && k_odd == k_even) {
                r.tolerance = "exact";
                r.exact("exposed_wait_ns", r.exposed_ns, r.truth_ns);
            } else if (k_odd != k_even) {  // T5a
                r.tolerance = "+0.1% / -0";
                r.range("exposed_wait_ns", r.exposed_ns, r.truth_ns, 1.001 * r.truth_ns,
                        "+0.1% / -0");
                r.counter("max_wait_ns", counters.max_wait_ns, r.truth_ns, r.truth_ns,
                          "exact");
            } else {
                // More blocks than resident slots force successive waves.
                // Only wall time has this lower bound. Slots must reset their
                // cumulative charge when a new logical warp reuses them.
                r.tolerance = "exact warp maximum and occupancy lower bound";
                r.exact("critical_wait_ns", r.exposed_ns, r.truth_ns);
                r.range("nominal_kernel_ms", r.nominal_ms,
                        groups * r.truth_ns / 1e6, 1e9, "at least groups x k x latency");
                r.counter("single_wave_launches", counters.single_wave_launches, 0, 0,
                          "exact");
                if (id == "T3") {
                    r.counter("max_wait_ns", counters.max_wait_ns, kmax * d, kmax * d,
                              "exact");
                    r.counter("resident_milli", counters.resident_milli, 370'000,
                              380'000, "[370,000, 380,000]");
                }
            }
            if (groups == 1) {
                r.counter("exposed_hi_ns", counters.exposed_hi_ns, r.truth_ns,
                          r.truth_ns, "exact");
                r.counter("single_wave_launches", counters.single_wave_launches, 1, 1,
                          "exact");
            }
            if (id == "T1") {
                r.range("nominal_kernel_ms", r.nominal_ms, kmax * d / 1e6, 1e9,
                        "at least k x latency");
            }
            if (id == "T2") {
                // WAITACC 8.1 cost bound on the median of five CUDA event timings.
                r.range("nominal_kernel_ms", r.nominal_ms, 0, 0.5, "<= 0.5 ms");
                r.counter("real_span_ns", counters.real_span_ns, 0, 400'000,
                          "<= 400,000");
            }
            if (id == "T2b") {
                r.counter("real_span_ns", counters.real_span_ns, 0, 420'000,
                          "<= 420,000");
            }
        }
        v2_anomalies(r, counters);
        return r;
    }

    CaseResult t1r()
    {
        CaseResult r;
        r.id = "T1r";
        r.kernel = "T1 launched twice on the same counters";
        Model m{};
        r.model = model_text(m);
        Shape s{8, 256, 0, chain(16, 16)};
        f.reset(m, s.p.pages);
        r.nominal_ms = f.launch(s.blocks, s.threads, s.shared, s.p);
        (void)f.launch(s.blocks, s.threads, s.shared, s.p);
        const auto c = f.read_counters();
        record_counters(r, c);
        r.truth_ns = 2 * 8'000'000.0;
        r.tolerance = "exact";
        r.exposed_ns = double(c.exposed_wait_ns);
        r.exact("exposed_wait_ns", r.exposed_ns, r.truth_ns);
        r.exact("charged_wait_ns", double(c.charged_wait_ns), 1'024'000'000.0);
        r.counter("launches", c.launches, 2, 2, "exact");
        return r;
    }

    CaseResult t5b()
    {
        CaseResult r;
        r.id = "T5b";
        Model m{};
        live::SynthParams p{};
        p.shape = live::kSplit;
        p.instrumented = 1;
        p.k_even = 4;
        p.split_block = 32;
        p.pages = kDataPages;
        p.stride = 4;
        Shape s{64, 32, 0, p};
        r.kernel = "64 one-warp blocks; blocks 0-31: 4 reads; blocks 32-63: read, "
                   "spin for 16 ms, read";
        const auto c = run_three(r, s, m, 3);
        // Four reads have the largest cumulative charge. The slower
        // read-spin-read warps determine wall time and add only two waits.
        r.truth_ns = 2'000'000;
        r.tolerance = "exact critical wait, wall(nominal) - wall(native) +-3%";
        r.exact("critical_wait_ns", r.exposed_ns, r.truth_ns);
        r.exact("charged_wait_ns", double(c.charged_wait_ns), 96'000'000.0);
        r.exact("wait_events", double(c.wait_events), 192);
        r.range("native_kernel_ms", r.native_ms, 15.0, 1e9, ">= 15 ms");
        r.within("wall_nominal_minus_native_ms", r.nominal_ms - r.native_ms, 1.0, 0.03);
        r.counter("max_wait_ns", c.max_wait_ns, 2'000'000, 2'000'000, "exact");
        r.counter("exposed_hi_ns", c.exposed_hi_ns, 2'000'000, 2'000'000, "exact");
        r.counter("wait_steps", c.wait_steps, 192, 192, "exact");
        v2_anomalies(r, c);
        return r;
    }

    CaseResult t6()
    {
        CaseResult r;
        r.id = "T6";
        r.kernel = "two streams, each 376 x 32 threads, k 16, launched back to back";
        Model m{};
        r.model = model_text(m);
        Shape s{376, 32, 0, chain(16, 16)};
        CUstream a{}, b{};
        ck(cuStreamCreate(&a, CU_STREAM_NON_BLOCKING), "stream");
        ck(cuStreamCreate(&b, CU_STREAM_NON_BLOCKING), "stream");
        f.reset(m, s.p.pages);
        auto p = s.p;
        void* args[] = {&f.data, &p, &f.sink};
        void* args2[] = {&f.data, &p, &f.sink};
        const auto begin = std::chrono::steady_clock::now();
        ck(cuLaunchKernel(f.synth, s.blocks, 1, 1, s.threads, 1, 1, 0, a, args, nullptr),
           "launch a");
        ck(cuLaunchKernel(f.synth, s.blocks, 1, 1, s.threads, 1, 1, 0, b, args2, nullptr),
           "launch b");
        ck(cuCtxSynchronize(), "synchronize");
        const auto end = std::chrono::steady_clock::now();
        const double wall_ms =
            std::chrono::duration<double, std::milli>(end - begin).count();
        cuStreamDestroy(a);
        cuStreamDestroy(b);
        const auto c = f.read_counters();
        record_counters(r, c);
        r.nominal_ms = wall_ms;
        r.truth_ns = 8'000'000;
        r.tolerance = "each launch exact; totals exact; host wall of the pair <= 9 ms";
        r.exposed_ns = double(c.exposed_wait_ns);
        r.exact("per_launch_records", double(c.launch_exposed_ns.size()), 2);
        for (std::size_t i = 0; i < c.launch_exposed_ns.size(); ++i) {
            r.exact("launch_" + std::to_string(i) + "_exposed_ns",
                    double(c.launch_exposed_ns[i]), r.truth_ns);
        }
        r.exact("exposed_wait_ns(total)", r.exposed_ns, 2 * r.truth_ns);
        r.range("host_wall_pair_ms", wall_ms, 0, 9.0, "<= 9 ms");
        r.counter("launches", c.launches, 2, 2, "exact");
        r.counter("overlap_steps", c.overlap_steps, 1, 1e18, "> 0");
        v2_anomalies(r, c);
        return r;
    }

    CaseResult t7(std::uint32_t readers)
    {
        CaseResult r;
        r.id = "T7n" + std::to_string(readers);
        r.recorded_only = true;
        Model m{};
        m.latency_ns = 200'000;
        live::SynthParams p{};
        p.shape = live::kSpinRead;
        p.instrumented = 1;
        p.readers = readers;
        p.pages = kDataPages;
        p.stride = 1;
        const auto blocks = static_cast<std::uint32_t>(f.sms);
        Shape s{blocks, 1024, 0, p};
        s.p.spin_iters = calibrate(s, 2.0);
        r.kernel = std::to_string(blocks) + " x 1024 threads; the first " +
                   std::to_string(readers) +
                   " warps of each block read once (200 us), then every warp spins " +
                   std::to_string(s.p.spin_iters) + " iterations";
        // Five native and five nominal launches; the spread gives V5's margin.
        std::vector<double> native, nominal;
        auto q = s.p;
        q.instrumented = 0;
        (void)f.launch(s.blocks, s.threads, s.shared, q);
        for (int i = 0; i < 5; ++i) native.push_back(f.launch(s.blocks, s.threads, s.shared, q));
        f.reset(m, s.p.pages);
        nominal.push_back(f.launch(s.blocks, s.threads, s.shared, s.p));
        const auto c = f.read_counters();
        for (int i = 0; i < 4; ++i) nominal.push_back(f.launch(s.blocks, s.threads, s.shared, s.p));
        r.model = model_text(m);
        record_counters(r, c);
        r.native_ms = median(native);
        r.nominal_ms = median(nominal);
        r.exposed_ns = double(c.exposed_wait_ns);
        r.truth_ns = -1;
        const double physical_ns = (r.nominal_ms - r.native_ms) * 1e6;
        auto spread = [](const std::vector<double>& v) {
            return (*std::max_element(v.begin(), v.end()) -
                    *std::min_element(v.begin(), v.end())) * 1e6;
        };
        const double margin_ns = std::max(10'000.0, spread(native) + spread(nominal));
        r.tolerance = "recorded only (no analytic truth); V5 margin = max(10 us, "
                      "native spread + nominal spread)";
        r.note("physical_ns(wall nominal - wall native)", physical_ns);
        r.note("physical_over_exposed", r.exposed_ns > 0 ? physical_ns / r.exposed_ns : 0.0);
        r.note("v5_margin_ns", margin_ns);
        r.note("native_ms_min", *std::min_element(native.begin(), native.end()));
        r.note("native_ms_max", *std::max_element(native.begin(), native.end()));
        r.note("nominal_ms_min", *std::min_element(nominal.begin(), nominal.end()));
        r.note("nominal_ms_max", *std::max_element(nominal.begin(), nominal.end()));
        r.note("spin_iters", double(s.p.spin_iters));
        r.note("v5_would_invalidate", r.exposed_ns > physical_ns + margin_ns ? "true" : "false");
        r.note("scheme_expected_exposed_ns", 200'000.0);
        return r;
    }

    CaseResult t8()
    {
        CaseResult r;
        r.id = "T8";
        r.kernel = "70 launches of 8 x 256 threads, k 2";
        Model m{};
        r.model = model_text(m);
        Shape s{8, 256, 0, chain(2, 2)};
        f.reset(m, s.p.pages);
        std::vector<double> ms;
        for (int i = 0; i < 70; ++i) ms.push_back(f.launch(s.blocks, s.threads, s.shared, s.p));
        const auto c = f.read_counters();
        record_counters(r, c);
        r.nominal_ms = median(ms);
        r.truth_ns = 70 * 1'000'000.0;
        r.tolerance = "exact";
        r.exposed_ns = double(c.exposed_wait_ns);
        r.exact("exposed_wait_ns", r.exposed_ns, r.truth_ns);
        r.exact("wait_events", double(c.wait_events), 70 * 64 * 2);
        r.exact("charged_wait_ns", double(c.charged_wait_ns), 70 * 64 * 2 * 500'000.0);
        r.counter("launches", c.launches, 70, 70, "exact");
        r.counter("entry_conflicts", c.entry_conflicts, 0, 0, "exact");
        return r;
    }

    CaseResult t9()
    {
        CaseResult r;
        r.id = "T9";
        r.kernel = "T2 shape (1,504 x 32 threads, k 16) under zero-injected wait";
        Model m{};
        m.latency_ns = 20'000;
        m.zero_injected = true;
        r.model = model_text(m);
        Shape s{1504, 32, 0, chain(16, 16)};
        f.reset(m, s.p.pages);
        r.zero_ms = f.launch(s.blocks, s.threads, s.shared, s.p);
        const auto c = f.read_counters();
        record_counters(r, c);
        r.exposed_ns = double(c.exposed_wait_ns);
        r.tolerance = "realized 0; wait_mode 1; the harness rejects the cell (V1)";
        r.exact("realized_wait_ns", double(c.realized_wait_ns), 0);
        r.exact("wait_events", double(c.wait_events), 1504 * 16);
        r.counter("wait_mode", c.wait_mode, 1, 1, "exact");
        r.checks.push_back({"collect.py rejects the cell (V1)", "harness test, not this binary",
                            false, 0, 0, 0, false});
        if (const auto it = nominal_of.find("T2"); it != nominal_of.end() &&
                                                    it->second.charged_wait_ns != 0) {
            r.note("charged_over_T2_nominal",
                   double(c.charged_wait_ns) / double(it->second.charged_wait_ns));
        }

        // Two warps, two five-second charges each. A single step exceeds
        // 32 bits. Zero injection checks the reduction without a long spin.
        m.latency_ns = 5'000'000'000ULL;
        f.reset(m, s.p.pages);
        (void)f.launch(1, 64, 0, chain(2, 2));
        const auto wide = f.read_counters();
        r.exact("wide.charged_wait_ns", double(wide.charged_wait_ns), 4 * m.latency_ns);
        r.exact("wide.critical_wait_ns", double(wide.exposed_wait_ns), 2 * m.latency_ns);
        r.exact("wide.realized_wait_ns", double(wide.realized_wait_ns), 0);
        return r;
    }

    // The original live check, unchanged in what it asserts.
    CaseResult legacy()
    {
        CaseResult r;
        r.id = "legacy";
        r.kernel = "original wait_stats_live kernel: 8 x 256 threads, k 16, then "
                   "1024 x 256 threads, k 128 zero-injected";
        constexpr std::uint32_t blocks = 8, threads = 256, k = 16;
        constexpr u64 d = 500'000;
        constexpr double warps = blocks * threads / 32.0;
        const double critical = double(k) * d;
        const double charged = critical * warps;
        constexpr std::uint32_t big_blocks = 1024, big_k = 128, pages = 4096;
        auto run = [&](std::uint32_t b, std::uint32_t kk) {
            std::uint32_t pg = pages;
            void* args[] = {&f.data, &kk, &pg, &f.sink};
            const auto begin = std::chrono::steady_clock::now();
            ck(cuLaunchKernel(f.legacy, b, 1, 1, threads, 1, 1, 0, nullptr, args, nullptr),
               "launch");
            ck(cuCtxSynchronize(), "synchronize");
            const auto end = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::nano>(end - begin).count();
        };
        Model m{};
        m.bandwidth_bytes_per_s = 1'000'000'000'000ULL;
        r.model = model_text(m);
        f.reset(m, pages);
        const auto nominal_wall = run(blocks, k);
        const auto nominal = f.read_counters();
        r.exact("nominal wait_events == W*k", double(nominal.wait_events), warps * k);
        r.within("nominal critical within 5% of k*d", double(nominal.exposed_wait_ns),
                 critical, 0.05);
        r.within("nominal charged within 5% of k*d*W", double(nominal.charged_wait_ns),
                 charged, 0.05);
        r.range("nominal realized in (charge/2, 2*charge)",
                double(nominal.realized_wait_ns), nominal.charged_wait_ns / 2 + 1,
                2 * nominal.charged_wait_ns - 1, "(charged/2, 2 x charged)");
        r.range("nominal kernel >= k*d", nominal_wall, critical, 1e18, ">= k*d");
        (void)run(blocks, k);
        const auto second = f.read_counters();
        r.within("critical summed over two launches", double(second.exposed_wait_ns),
                 2 * critical, 0.05);
        m.zero_injected = true;
        f.reset(m, pages);
        const auto zero_wall = run(blocks, k);
        const auto zero = f.read_counters();
        r.exact("zero_injected realized", double(zero.realized_wait_ns), 0);
        r.exact("zero_injected wait_events == W*k", double(zero.wait_events), warps * k);
        r.within("zero_injected charged within 5% of k*d*W", double(zero.charged_wait_ns),
                 charged, 0.05);
        r.range("zero_injected wall < 10% of nominal", zero_wall, 0,
                0.10 * nominal_wall, "< 0.10 x nominal");
        f.reset(m, pages);
        (void)run(big_blocks, big_k);
        const auto big = f.read_counters();
        const double big_accesses = double(big_blocks) * threads / 32.0 * big_k;
        r.exact("large zero_injected run: every access counted", double(big.wait_events),
                big_accesses);
        r.range("large run > 1,000,000 accesses", double(big.wait_events), 1'000'001, 1e18,
                "> 1,000,000");
        r.exact("large run realized", double(big.realized_wait_ns), 0);
        r.truth_ns = critical;
        r.exposed_ns = double(nominal.exposed_wait_ns);
        r.tolerance = "as in the original test";
        r.nominal_ms = nominal_wall / 1e6;
        r.zero_ms = zero_wall / 1e6;
        return r;
    }
};

// ---------------------------------------------------------------- cases

struct CaseDef {
    std::string id;
    std::string what;
    std::function<CaseResult(Runner&)> run;
};

std::vector<CaseDef> case_table()
{
    auto single = [](u64 latency, u64 bandwidth) {
        Model m{};
        m.latency_ns = latency;
        m.bandwidth_bytes_per_s = bandwidth;
        return m;
    };
    auto pool = [](u64 latency) {
        Model m{};
        m.latency_ns = latency;
        m.pool = true;
        return m;
    };
    constexpr u64 x4 = 1'024'000'000'000ULL;    // 4 ns per 4 KiB request
    constexpr u64 x4096 = 1'000'000'000ULL;     // 4,096 ns per 4 KiB request
    return {
        {"legacy", "original live check", [](Runner& r) { return r.legacy(); }},
        {"T1", "64 warps resident, k 16, d 500 us",
         [=](Runner& r) { return r.chain_case("T1", 8, 256, 0, 16, 16, single(500'000, x4)); }},
        {"T1r", "T1 twice", [](Runner& r) { return r.t1r(); }},
        {"T2", "1,504 warps resident, k 16, d 20 us",
         [=](Runner& r) { return r.chain_case("T2", 1504, 32, 0, 16, 16, single(20'000, x4)); }},
        {"T2b", "4,096 warps resident, k 16, d 20 us",
         [=](Runner& r) { return r.resident_chain("T2b", single(20'000, x4)); }},
        {"T2-a3", "T2 on the a3 pool path",
         [=](Runner& r) { return r.chain_case("T2-a3", 1504, 32, 0, 16, 16, pool(20'000)); }},
        {"T2b-a3", "T2b on the a3 pool path",
         [=](Runner& r) { return r.resident_chain("T2b-a3", pool(20'000)); }},
        {"T3", "3,008 one-warp blocks, 48 KiB shared, 8 groups, k 16, d 500 us",
         [=](Runner& r) {
             return r.chain_case("T3", 3008, 32, 48 * 1024, 16, 16, single(500'000, x4));
         }},
        {"T3b", "48,000 one-warp blocks, 11 groups, k 4, d 20 us",
         [=](Runner& r) { return r.chain_case("T3b", 48000, 32, 0, 4, 4, single(20'000, x4)); }},
        {"T3c", "6,016 one-warp blocks, 2 groups, k 16, d 20 us",
         [=](Runner& r) { return r.chain_case("T3c", 6016, 32, 0, 16, 16, single(20'000, x4)); }},
        {"T4", "64 warps, k 16, d 100 us, 4,096 ns per request (channel binds)",
         [=](Runner& r) { return r.chain_case("T4", 8, 256, 0, 16, 16, single(100'000, x4096)); }},
        {"T5a", "64 warps, even k 16, odd k 4, d 500 us",
         [=](Runner& r) { return r.chain_case("T5a", 8, 256, 0, 16, 4, single(500'000, x4)); }},
        {"T5b", "waits hidden behind other warps' compute", [](Runner& r) { return r.t5b(); }},
        {"T6", "two streams", [](Runner& r) { return r.t6(); }},
        {"T7n1", "SM time-sharing, 1 reader per block", [](Runner& r) { return r.t7(1); }},
        {"T7n8", "SM time-sharing, 8 readers per block", [](Runner& r) { return r.t7(8); }},
        {"T7n32", "SM time-sharing, 32 readers per block", [](Runner& r) { return r.t7(32); }},
        {"T8", "70 launches, entry reuse", [](Runner& r) { return r.t8(); }},
        {"T9", "T2 under zero-injected wait", [](Runner& r) { return r.t9(); }},
    };
}

// ---------------------------------------------------------------- output

std::string json_string(const std::string& text)
{
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char buffer[8];
            std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
            out += buffer;
        } else {
            out += c;
        }
    }
    return out + "\"";
}

std::string json_number(double value)
{
    if (!std::isfinite(value)) {
        return "null";
    }
    char buffer[64];
    if (value == std::floor(value) && std::fabs(value) < 9e15) {
        std::snprintf(buffer, sizeof(buffer), "%.0f", value);
    } else {
        std::snprintf(buffer, sizeof(buffer), "%.6g", value);
    }
    return buffer;
}

std::string case_json(const CaseResult& r)
{
    std::ostringstream o;
    o << "{\"id\":" << json_string(r.id) << ",\"kernel\":" << json_string(r.kernel)
      << ",\"model\":" << json_string(r.model)
      << ",\"truth_ns\":" << (r.truth_ns < 0 ? "null" : json_number(r.truth_ns))
      << ",\"exposed_ns\":" << json_number(r.exposed_ns)
      << ",\"exposed_source\":" << json_string(kExposedSource)
      << ",\"tolerance\":" << json_string(r.tolerance)
      << ",\"native_ms\":" << (r.native_ms < 0 ? "null" : json_number(r.native_ms))
      << ",\"nominal_ms\":" << (r.nominal_ms < 0 ? "null" : json_number(r.nominal_ms))
      << ",\"zero_injected_ms\":" << (r.zero_ms < 0 ? "null" : json_number(r.zero_ms))
      << ",\"recorded_only\":" << (r.recorded_only ? "true" : "false")
      << ",\"pass\":" << (r.recorded_only ? "null" : (r.pass() ? "true" : "false"));
    if (!r.error.empty()) {
        o << ",\"error\":" << json_string(r.error);
    }
    o << ",\"checks\":[";
    for (std::size_t i = 0; i < r.checks.size(); ++i) {
        const auto& c = r.checks[i];
        o << (i ? "," : "") << "{\"name\":" << json_string(c.name)
          << ",\"rule\":" << json_string(c.rule)
          << ",\"available\":" << (c.available ? "true" : "false");
        if (c.available) {
            o << ",\"measured\":" << json_number(c.measured)
              << ",\"lo\":" << json_number(c.lo) << ",\"hi\":" << json_number(c.hi)
              << ",\"pass\":" << (c.pass ? "true" : "false");
        }
        o << "}";
    }
    o << "],\"unavailable\":[";
    const auto missing = r.unavailable();
    for (std::size_t i = 0; i < missing.size(); ++i) {
        o << (i ? "," : "") << json_string(missing[i]);
    }
    o << "],\"info\":{";
    for (std::size_t i = 0; i < r.info.size(); ++i) {
        o << (i ? "," : "") << json_string(r.info[i].first) << ":"
          << json_string(r.info[i].second);
    }
    o << "}}";
    return o.str();
}

struct Options {
    std::string ptx = HBFSIM_WAIT_STATS_LIVE_PTX;
    std::string cases = "all";
    std::string json;
    bool list = false;
};

Options parse(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
            return argv[++i];
        };
        if (a == "--ptx") {
            o.ptx = value();
        } else if (a == "--cases") {
            o.cases = value();
        } else if (a == "--json") {
            o.json = value();
        } else if (a == "--list") {
            o.list = true;
        } else if (!a.empty() && a[0] != '-' && i == 1) {
            o.ptx = a;  // the original positional PTX argument
        } else {
            throw std::invalid_argument("unknown argument " + a);
        }
    }
    return o;
}
}  // namespace

int main(int argc, char** argv)
{
    Options options;
    try {
        options = parse(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "usage error: %s\n", error.what());
        return 2;
    }
    const auto table = case_table();
    if (options.list) {
        for (const auto& c : table) std::printf("%s\t%s\n", c.id.c_str(), c.what.c_str());
        return 0;
    }
    std::vector<const CaseDef*> selected;
    if (options.cases == "all") {
        for (const auto& c : table) selected.push_back(&c);
    } else {
        std::stringstream list(options.cases);
        std::string id;
        while (std::getline(list, id, ',')) {
            const auto it = std::find_if(table.begin(), table.end(),
                                         [&](const CaseDef& c) { return c.id == id; });
            if (it == table.end()) {
                std::fprintf(stderr, "usage error: unknown case %s (see --list)\n", id.c_str());
                return 2;
            }
            selected.push_back(&*it);
        }
    }

    CUcontext context{};
    int device_count = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&device_count) != CUDA_SUCCESS ||
        device_count == 0) {
        std::fprintf(stderr, "SKIP: no CUDA device\n");
        return kNoDevice;
    }
    std::vector<CaseResult> results;
    int failed = 0;
    const auto started = std::chrono::steady_clock::now();
    try {
        CUdevice device{};
        ck(cuDeviceGet(&device, 0), "device");
        ck(cuCtxCreate(&context, nullptr, 0, device), "context");
        Fixture fixture(options.ptx.c_str());
        Runner runner{fixture, {}};
        for (const auto* c : selected) {
            CaseResult r;
            try {
                r = c->run(runner);
            } catch (const std::exception& error) {
                r.id = c->id;
                r.error = error.what();
            }
            std::printf("%s\n", case_json(r).c_str());
            std::fflush(stdout);
            if (!r.recorded_only && !r.pass()) ++failed;
            results.push_back(std::move(r));
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        if (context) cuCtxDestroy(context);
        return 1;
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::vector<std::string> red, incomplete;
    for (const auto& r : results) {
        if (!r.recorded_only && !r.pass()) red.push_back(r.id);
        if (!r.unavailable().empty()) incomplete.push_back(r.id);
    }
    std::ostringstream summary;
    summary << "{\"schema\":\"hbfsim.wait_synth.v1\",\"exposed_source\":"
            << json_string(kExposedSource) << ",\"seconds\":" << json_number(seconds)
            << ",\"red\":[";
    for (std::size_t i = 0; i < red.size(); ++i) summary << (i ? "," : "") << json_string(red[i]);
    summary << "],\"with_unavailable_checks\":[";
    for (std::size_t i = 0; i < incomplete.size(); ++i)
        summary << (i ? "," : "") << json_string(incomplete[i]);
    summary << "],\"status\":" << json_string(failed == 0 ? "PASS" : "FAIL");
    std::printf("%s}\n", summary.str().c_str());
    if (!options.json.empty()) {
        std::ofstream out(options.json);
        out << summary.str() << ",\"cases\":[\n";
        for (std::size_t i = 0; i < results.size(); ++i) {
            out << (i ? ",\n" : "") << case_json(results[i]);
        }
        out << "\n]}\n";
        if (!out) {
            std::fprintf(stderr, "FAIL: could not write %s\n", options.json.c_str());
            failed += 1;
        }
    }
    cuCtxDestroy(context);
    return failed == 0 ? 0 : 1;
}
#endif
