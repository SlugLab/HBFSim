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
#include <hbfsim/fast_settle.hpp>

#include <cuda.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using hbfsim::device::DeviceTimingState;
using hbfsim::device::PageEntry;
using hbfsim::device::SharedCompletionSlot;
using hbfsim::device::SharedControlHeader;
using hbfsim::device::SharedRangeRecord;
using hbfsim::device::SharedRequestSlot;
namespace fs = hbfsim::fast_settle;

constexpr std::uint32_t kRing = 2;
constexpr std::uint64_t kGeneration = 21;
constexpr std::uint32_t kPage = 4096;
constexpr std::uint32_t kDataPages = 4096;  // pages the cases register by default
constexpr std::uint32_t kAllocatedPages = 16384;  // 64 MiB

void ck(CUresult status, const char* what)
{
    if (status == CUDA_SUCCESS) return;
    const char* text = "CUDA error";
    cuGetErrorString(status, &text);
    throw std::runtime_error(std::string(what) + ": " + text);
}

std::string read_file(const char* path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error(std::string("open ") + path);
    return {std::istreambuf_iterator<char>(input), {}};
}

std::size_t control_bytes()
{
    return sizeof(SharedControlHeader) +
           sizeof(SharedRangeRecord) * hbfsim::device::kRangeCapacity +
           sizeof(SharedRequestSlot) * kRing +
           sizeof(SharedCompletionSlot) * kRing + sizeof(PageEntry) * kRing;
}

struct Pool {
    std::uint64_t latency_ns;
    std::uint64_t bandwidth;
};

enum class RunMode { Native, Zero, Apply, Accumulate };
const char* name_of(RunMode m)
{
    switch (m) {
    case RunMode::Native: return "native";
    case RunMode::Zero: return "zero_injected";
    case RunMode::Apply: return "apply";
    case RunMode::Accumulate: return "accumulate";
    }
    return "?";
}

struct Launch {
    double gpu_ms{0};
    std::vector<unsigned> out;
    fs::LaunchRecord record{};
    DeviceTimingState state{};
    // Request accounting of the settled module over this launch.
    hbfsim::device::AccessAccountingCounters accounting{};
};

struct Fixture {
    CUmodule native{}, settled{};
    CUdeviceptr control{}, state{}, table{}, area{}, states{}, data{}, out{};
    std::size_t out_threads{1u << 20};
    std::uint64_t states_capacity{0};

    Fixture(const std::string& ptx)
    {
        ck(cuModuleLoadData(&native, ptx.c_str()), "load native PTX");
        hbfsim::ptx::TransformRequest request{};
        request.full_ptx = ptx;
        request.fast_settle = true;
#if defined(HBFSIM_SETTLE_LIVE_PTXAS)
        request.ptxas = HBFSIM_SETTLE_LIVE_PTXAS;
#endif
        const auto result = hbfsim::ptx::transform_ptx(request);
        if (!result.modified) throw std::runtime_error("pass did not modify the module");
        char log[16384] = {};
        CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* values[] = {log, reinterpret_cast<void*>(sizeof(log))};
        const auto status = cuModuleLoadDataEx(&settled, result.output_ptx.c_str(), 2, options, values);
        if (status != CUDA_SUCCESS) {
            std::fprintf(stderr, "%s\n", log);
            ck(status, "load settle PTX");
        }
        ck(cuMemAlloc(&control, control_bytes()), "alloc control");
        ck(cuMemAlloc(&state, hbfsim::device::kDeviceStateBytes), "alloc state");
        ck(cuMemAlloc(&table, sizeof(hbfsim::arch::ArchPoolTable)), "alloc table");
        ck(cuMemAlloc(&area, sizeof(fs::Area)), "alloc area");
        ck(cuMemAlloc(&data, std::size_t{kAllocatedPages} * kPage), "alloc data");
        ck(cuMemAlloc(&out, out_threads * sizeof(unsigned)), "alloc out");
        std::vector<std::uint32_t> pattern(std::size_t{kAllocatedPages} * kPage / 4);
        for (std::size_t i = 0; i < pattern.size(); ++i)
            pattern[i] = static_cast<std::uint32_t>(i * 2654435761u + 12345u);
        ck(cuMemcpyHtoD(data, pattern.data(), pattern.size() * 4), "fill data");
    }
    ~Fixture()
    {
        for (auto p : {out, data, states, area, table, state, control})
            if (p) cuMemFree(p);
        if (settled) cuModuleUnload(settled);
        if (native) cuModuleUnload(native);
    }

    // ranges: (first page, pages) of data registered as FAST ranges.
    fs::Descriptor configure(const Pool& pool, bool zero, fs::Mode mode,
                             const std::vector<std::pair<std::uint32_t, std::uint32_t>>& ranges)
    {
        hbfsim::arch::ArchPoolTable t{};
        t.magic = hbfsim::arch::kTableMagic;
        t.version = hbfsim::arch::kTableVersion;
        t.table_bytes = sizeof(t);
        t.generation = kGeneration;
        t.pool_count = 1;
        t.flags = hbfsim::arch::kTableFilterEnabled;
        t.pools[0].read_latency_ns = pool.latency_ns;
        t.pools[0].program_latency_ns = pool.latency_ns;
        t.pools[0].bandwidth_bytes_per_s = pool.bandwidth;
        t.pools[0].stacks = 1;
        t.pools[0].page_bytes = kPage;
        t.pools[0].kind = static_cast<std::uint32_t>(hbfsim::arch::PoolKind::Hbf);
        t.pools[0].flags = hbfsim::arch::kPoolPresent;
        ck(cuMemcpyHtoD(table, &t, sizeof(t)), "write table");

        std::vector<std::byte> bytes(control_bytes());
        auto* h = reinterpret_cast<SharedControlHeader*>(bytes.data());
        h->magic = hbfsim::device::kControlMagic;
        h->abi_version = hbfsim::device::kControlAbiVersion;
        h->header_bytes = sizeof(*h);
        h->region_bytes = bytes.size();
        h->ring_capacity = kRing;
        h->range_capacity = hbfsim::device::kRangeCapacity;
        h->page_capacity = kRing;
        h->range_count = static_cast<std::uint32_t>(ranges.size());
        h->range_offset = sizeof(*h);
        h->request_offset = h->range_offset + sizeof(SharedRangeRecord) * hbfsim::device::kRangeCapacity;
        h->completion_offset = h->request_offset + sizeof(SharedRequestSlot) * kRing;
        h->page_offset = h->completion_offset + sizeof(SharedCompletionSlot) * kRing;
        h->heartbeat_ns = 1;
        h->request_timeout_ns = 30'000'000'000ULL;
        h->heartbeat_timeout_ns = 30'000'000'000ULL;
        h->time_scale = 1;
        h->reserved0 = zero ? hbfsim::control_flags::kZeroInjectedWait : 0U;
        h->control_generation = kGeneration;
        h->read_latency_ns = pool.latency_ns;
        h->program_latency_ns = pool.latency_ns;
        h->aggregate_bandwidth_bytes_per_s = pool.bandwidth;
        h->timing_model = 1;
        h->device_state_address = state;
        h->device_state_bytes = hbfsim::device::kDeviceStateBytes;
        h->producer_mode = hbfsim::device::kProducerModeGpuExclusive;
        h->device_state_generation = kGeneration;
        h->reserved_device_state[hbfsim::arch::kHeaderTableAddressSlot] = table;
        h->reserved_device_state[hbfsim::arch::kHeaderTableBytesSlot] = sizeof(t);
        auto* records = reinterpret_cast<SharedRangeRecord*>(bytes.data() + h->range_offset);
        std::vector<fs::RangeSpan> spans;
        for (std::size_t i = 0; i < ranges.size(); ++i) {
            auto& r = records[i];
            r = {};
            r.base = data + std::uint64_t{ranges[i].first} * kPage;
            r.length = std::uint64_t{ranges[i].second} * kPage;
            r.file_offset = std::uint64_t{ranges[i].first} * kPage;
            r.range_id = static_cast<std::uint32_t>(i + 1);
            r.mode = 1;
            r.permissions = 1;
            r.page_bytes = kPage;
            spans.push_back({r.base, r.length, r.mode, r.page_bytes, r.reserved1});
        }
        ck(cuMemcpyHtoD(control, bytes.data(), bytes.size()), "write control");

        const auto plan = fs::plan_page_states(spans.data(), spans.size(), t, fs::kMaxStatePages);
        if (!plan.ok) throw std::runtime_error(std::string("plan: ") + plan.reason);
        if (plan.pages > states_capacity) {
            if (states) cuMemFree(states);
            ck(cuMemAlloc(&states, plan.pages * 4), "alloc states");
            states_capacity = plan.pages;
        }
        std::vector<std::uint32_t> image(plan.pages, fs::kNever);
        for (const auto& [first, n] : plan.registered)
            for (std::uint64_t p = first; p < first + n; ++p) image[p] = 0;
        ck(cuMemcpyHtoD(states, image.data(), image.size() * 4), "write states");
        fs::Descriptor d{};
        CUdevice device{};
        int sms = 0, sm_threads = 0, sm_blocks = 0, sm_smem = 0, block_reserved = 0, sm_regs = 0;
        ck(cuCtxGetDevice(&device), "device");
        ck(cuDeviceGetAttribute(&sm_smem, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, device), "smem");
        ck(cuDeviceGetAttribute(&block_reserved, CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK, device), "reserved smem");
        ck(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "sms");
        ck(cuDeviceGetAttribute(&sm_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, device), "threads");
        ck(cuDeviceGetAttribute(&sm_blocks, CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, device), "blocks");
        ck(cuDeviceGetAttribute(&sm_regs, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, device), "regs");
        fs::DeviceLimits limits{static_cast<std::uint32_t>(sms),
                                static_cast<std::uint32_t>(sm_threads),
                                static_cast<std::uint32_t>(sm_blocks),
                                static_cast<std::uint32_t>(sm_smem),
                                static_cast<std::uint32_t>(block_reserved)};
        limits.max_regs_per_sm = static_cast<std::uint32_t>(sm_regs);
        if (!fs::describe(d, plan, t, 1, h->request_timeout_ns, mode, kGeneration, states, limits))
            throw std::runtime_error("describe");
        std::vector<std::byte> area_image(sizeof(fs::Area));
        std::memcpy(area_image.data(), &d, sizeof(d));
        ck(cuMemcpyHtoD(area, area_image.data(), area_image.size()), "write area");

        // Device timing state with the snapshot (range copy, header copy,
        // settle area in head.fast_area_address).
        std::vector<std::byte> s(hbfsim::device::kDeviceStateBytes);
        auto* initial = reinterpret_cast<DeviceTimingState*>(s.data());
        initial->magic = hbfsim::device::kDeviceTimingStateMagic;
        initial->generation = kGeneration;
        auto* snapshot = reinterpret_cast<hbfsim::device::ControlSnapshot*>(
            s.data() + sizeof(DeviceTimingState) + sizeof(hbfsim::device::DeviceWaitTrack));
        hbfsim::device::ControlSnapshotHead head{};
        snapshot->header = *h;
        for (std::size_t i = 0; i < ranges.size(); ++i) snapshot->ranges[i] = records[i];
        head.magic = hbfsim::device::kControlSnapshotMagic;
        head.sequence = 2;
        head.control_address = control;
        head.generation = kGeneration;
        head.range_count = static_cast<std::uint32_t>(ranges.size());
        head.envelope_begin = records[0].base;
        head.envelope_end = records[ranges.size() - 1].base + records[ranges.size() - 1].length;
        head.fast_area_address = area;
        snapshot->head = head;
        ck(cuMemcpyHtoD(state, s.data(), s.size()), "write state");
        put(settled, "__hbfsim_control", static_cast<unsigned long long>(control));
        put(settled, "__hbfsim_control_generation", static_cast<unsigned long long>(kGeneration));
        // Request accounting on (as the vLLM driver's --request-accounting).
        hbfsim::device::AccessAccountingConfig accounting{};
        accounting.magic = hbfsim::device::kAccessAccountingMagic;
        accounting.version = hbfsim::device::kAccessAccountingVersion;
        accounting.struct_bytes = sizeof(accounting);
        accounting.enabled = 1;
        accounting.request_epoch = 1;
        put(settled, "__hbfsim_access_accounting_config", accounting);
        // Drop the helper's cached timing-state pointer.
        const unsigned long long cache[3] = {0, 0, 0};
        put(settled, "__hbfsim_device_state_cache", cache);
        return d;
    }

    template <class T> void put(CUmodule module, const char* name, const T& value)
    {
        CUdeviceptr pointer{};
        std::size_t size{};
        ck(cuModuleGetGlobal(&pointer, &size, module, name), name);
        if (size != sizeof(value)) throw std::runtime_error(std::string("size ") + name);
        ck(cuMemcpyHtoD(pointer, &value, sizeof(value)), name);
    }

    Launch launch(RunMode mode, const char* kernel_name, std::uint32_t blocks,
                  std::uint32_t threads, std::vector<void*> args, std::uint32_t smem = 0)
    {
        CUfunction kernel{};
        ck(cuModuleGetFunction(&kernel, mode == RunMode::Native ? native : settled, kernel_name), kernel_name);
        ck(cuMemsetD32(out, 0, out_threads), "clear out");
        hbfsim::device::AccessAccountingCounters counters_before{};
        if (mode != RunMode::Native) counters_before = counters();
        CUevent begin{}, end{};
        ck(cuEventCreate(&begin, CU_EVENT_DEFAULT), "event");
        ck(cuEventCreate(&end, CU_EVENT_DEFAULT), "event");
        ck(cuEventRecord(begin, nullptr), "record");
        ck(cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, smem, nullptr, args.data(), nullptr), "launch");
        ck(cuEventRecord(end, nullptr), "record");
        ck(cuCtxSynchronize(), "synchronize");
        Launch result{};
        float ms = 0;
        ck(cuEventElapsedTime(&ms, begin, end), "elapsed");
        result.gpu_ms = ms;
        cuEventDestroy(begin);
        cuEventDestroy(end);
        result.out.resize(std::size_t{blocks} * threads);
        ck(cuMemcpyDtoH(result.out.data(), out, result.out.size() * sizeof(unsigned)), "read out");
        if (mode != RunMode::Native) {
            fs::Totals totals{};
            ck(cuMemcpyDtoH(&totals, area + offsetof(fs::Area, totals), sizeof(totals)), "read totals");
            if (totals.launches == 0) throw std::runtime_error("no launch settled");
            const auto index = (totals.launches - 1) % fs::kRecordSlots;
            ck(cuMemcpyDtoH(&result.record,
                            area + offsetof(fs::Area, records) + index * sizeof(fs::LaunchRecord),
                            sizeof(fs::LaunchRecord)), "read record");
            ck(cuMemcpyDtoH(&result.state, state, sizeof(result.state)), "read state");
            const auto after = counters();
            const auto* a = reinterpret_cast<const std::uint64_t*>(&after);
            const auto* b = reinterpret_cast<const std::uint64_t*>(&counters_before);
            auto* d = reinterpret_cast<std::uint64_t*>(&result.accounting);
            for (std::size_t i = 0; i < sizeof(after) / 8; ++i) d[i] = a[i] - b[i];
        }
        return result;
    }

    hbfsim::device::AccessAccountingCounters counters()
    {
        hbfsim::device::AccessAccountingCounters value{};
        CUdeviceptr pointer{};
        std::size_t size{};
        ck(cuModuleGetGlobal(&pointer, &size, settled, "__hbfsim_access_accounting_counters"),
           "accounting counters");
        ck(cuMemcpyDtoH(&value, pointer, sizeof(value)), "read accounting");
        return value;
    }
};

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
};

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
        const auto d = f.configure(c.pool, mode == RunMode::Zero,
                                   mode == RunMode::Accumulate ? fs::Mode::Accumulate : fs::Mode::Apply,
                                   c.ranges);
        expect(fs::settle_delay_ns(d, c.pages, c.chain) == c.delay_ns,
               std::string(c.name) + ": analytic delay of the descriptor");
        DeviceTimingState before{};
        Launch last{};
        for (int repeat = 0; repeat < 3; ++repeat) {
            ck(cuMemcpyDtoH(&before, f.state, sizeof(before)), "read state");
            last = f.launch(mode, c.kernel, c.blocks, c.threads, args, c.smem);
            const auto tag = std::string(c.name) + "/" + name_of(mode) + "/" + std::to_string(repeat);
            expect(last.out == native.out, tag + ": output equals native");
            expect(last.record.pages == c.pages,
                   tag + ": pages " + std::to_string(last.record.pages) + " != " + std::to_string(c.pages));
            const auto chain_max = c.chain_max != 0 ? c.chain_max : c.chain;
            expect(last.record.chain >= c.chain && last.record.chain <= chain_max,
                   tag + ": chain " + std::to_string(last.record.chain) + " (waves " +
                       std::to_string(last.record.waves) + ") not in [" +
                       std::to_string(c.chain) + ", " + std::to_string(chain_max) + "]");
            const auto delay = fs::settle_delay_ns(d, c.pages, last.record.chain);
            expect(last.record.delay_ns == delay && (c.chain_max != 0 || delay == c.delay_ns),
                   tag + ": delay " + std::to_string(last.record.delay_ns) + " != " + std::to_string(delay));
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
        }
        gpu[static_cast<int>(mode)] = last.gpu_ms;
        applied_delay_ns = last.record.delay_ns;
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
            // Latency-bound: 512 warps, 4 first touches each.
            run_case(f, {"chain4", slow, {{0, kDataPages}}, "settle_chain", 64, 256, 4,
                         2048, 4, 800'000});
            // Bandwidth-bound: 1,024 pages at 4,096 ns each.
            run_case(f, {"bandwidth", narrow, {{0, kDataPages}}, "settle_chain", 128, 256, 1,
                         1024, 1, 1024ULL * 4096});
            // 32 warps share each page: each page counted once.
            run_case(f, {"shared", slow, {{0, kDataPages}}, "settle_shared", 512, 256, 0,
                         128, 1, 200'000});
            // The access-cost K1 shape: 4,096 warps, one first touch each.
            run_case(f, {"wide", slow, {{0, kDataPages}}, "settle_chain", 512, 256, 1,
                         4096, 1, 200'000});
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
                const std::uint64_t blocks = 512;
                const std::uint64_t resident = static_cast<std::uint64_t>(per_sm) * sms;
                const std::uint64_t waves_n = (blocks + resident - 1) / resident;
                std::printf("waves: %d blocks per SM, %d SMs, %llu waves\n", per_sm, sms,
                            static_cast<unsigned long long>(waves_n));
                Case c{"waves", slow, {{0, kAllocatedPages}}, "settle_waves", 512, 1024, 0,
                       16384, waves_n, waves_n * 200'000};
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
                       16384, waves_n, waves_n * 200'000, 0, smem};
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
                       16384, waves_n, waves_n * 200'000};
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
                       static_cast<std::uint32_t>(active), active * 32, waves_n, waves_n * 200'000};
                run_case(f, c);
            }
            // Pages in the hull that belong to no range are not counted.
            run_case(f, {"gap", slow, {{0, 1024}, {2048, 1024}}, "settle_chain", 64, 256, 4,
                         1024, 4, 800'000});
            run_overlap(f);
            json << "]";
        }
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