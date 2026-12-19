// Shared fixture of the FAST settle GPU tests (settle_live_test.cpp,
// consume_live_test.cpp): a hand-built control region, device timing state,
// range-table snapshot, architecture pool table and settle area, a native
// and an instrumented copy of one PTX module, and timed launches.
#pragma once
#include "transform.hpp"
#include "../../src/cuda_runtime/device/hbf_device.cuh"
#include <hbfsim/arch_pool.hpp>
#include <hbfsim/control_flags.hpp>
#include <hbfsim/fast_latency.hpp>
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

namespace settle_live {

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
    // A link behind the pool (0 bandwidth: none) and whether it shares the
    // GPU's native memory I/O (daisy chain).
    std::uint64_t link_rtt_ns{0};
    std::uint64_t link_bandwidth{0};
    bool link_shared{false};
    std::uint32_t interleaved_stacks{0};
};
namespace fl = hbfsim::fast_latency;

// Read-latency table of a case (include/hbfsim/fast_latency.hpp): empty
// read_latency_ns = the fixed provider (the pool's latency for every page);
// otherwise the model provider with one read latency per class.
struct LatencyTable {
    std::uint32_t class_shift{0};
    std::vector<std::uint64_t> read_latency_ns;
};

// Writes the latency tables of the settle area on the device.
struct AreaTableWriter final : fl::TableWriter {
    CUdeviceptr tables{};
    bool write(std::size_t offset, const void* data, std::size_t bytes) override
    {
        return cuMemcpyHtoD(tables + offset, data, bytes) == CUDA_SUCCESS;
    }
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
    hbfsim::arch::PoolParams pool_params{};
    // The run's request timeout (control header and descriptor) and the
    // settle wait's safety cap (0 = none) that configure() writes.
    std::uint64_t request_timeout_ns{30'000'000'000ULL};
    std::uint64_t wait_cap_ns{0};
    fl::Publisher publisher;
    AreaTableWriter writer;

    // Publishes a new latency table while the configuration stays (as the
    // runtime's updater does between launches).
    void publish(const LatencyTable& latency)
    {
        const auto entries = latency.read_latency_ns.empty()
                                 ? fl::fixed_entries(pool_params, 1)
                                 : fl::service_entries(pool_params, 1, latency.read_latency_ns);
        if (!publisher.publish(writer, entries, latency.class_shift))
            throw std::runtime_error("publish latency table");
    }

    // consume: build the instrumented module with the consume-point wait
    // (TransformRequest::fast_consume) instead of plain settle.
    // slack (with consume): the computed-stall variant (fast_consume_slack).
    // l2_priority: TransformRequest::l2_priority (empty: unchanged).
    // refetch: TransformRequest::fast_refetch (multi-block page detection);
    // configure() then allocates the page-owner array and writes
    // refetch_entries into the area's re-fetch table.
    bool refetch{false};
    struct RefetchSpec {
        std::string kernel;
        std::uint32_t grid_x, grid_y, grid_z;
        std::uint64_t dram_read_bytes, non_weight_bytes;
    };
    std::vector<RefetchSpec> refetch_entries;
    CUdeviceptr owners{};
    std::uint32_t file_page_stride{1};
    // request_bytes: TransformRequest::request_bytes (measure the request
    // size of each claim); configure() writes request_table into the area.
    fs::RequestBandwidth request_table{};
    // HBM cache in front of the pool (include/hbfsim/fast_settle_cache.hpp):
    // cache_sets x cache_ways pages; 0 sets = no cache. configure() clears
    // the tag array; launches after it keep the cache state.
    std::uint32_t cache_sets{0}, cache_ways{0};
    CUdeviceptr cache_tags{};
    std::uint64_t cache_tags_bytes{0};
    // cache_module: build the settle module with the cache claim
    // (TransformRequest::fast_cache).
    explicit Fixture(const std::string& ptx, bool consume = false, bool slack = false,
                     const std::string& l2_priority = {}, bool with_refetch = false,
                     bool request_bytes = false, bool cache_module = false,
                     bool interleaved = false)
        : refetch(with_refetch)
    {
        ck(cuModuleLoadData(&native, ptx.c_str()), "load native PTX");
        hbfsim::ptx::TransformRequest request{};
        request.full_ptx = ptx;
        request.fast_settle = true;
        request.fast_consume = consume;
        request.fast_consume_slack = slack;
        request.l2_priority = l2_priority;
        request.fast_refetch = with_refetch;
        request.request_bytes = request_bytes;
        request.fast_cache = cache_module;
        request.fast_interleaved = interleaved;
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
        for (auto p : {out, data, states, area, table, state, control, owners, cache_tags})
            if (p) cuMemFree(p);
        if (settled) cuModuleUnload(settled);
        if (native) cuModuleUnload(native);
    }

    // ranges: (first page, pages) of data registered as FAST ranges.
    fs::Descriptor configure(const Pool& pool, bool zero, fs::Mode mode,
                             const std::vector<std::pair<std::uint32_t, std::uint32_t>>& ranges,
                             const LatencyTable& latency = {})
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
        if (pool.interleaved_stacks) {
            t.pools[0].flags |= hbfsim::arch::kPoolInterleaved;
            t.pools[0].stacks = pool.interleaved_stacks;
        }
        if (pool.link_bandwidth != 0) {
            t.pools[0].flags |= hbfsim::arch::kPoolHasLink |
                                (pool.link_shared ? hbfsim::arch::kPoolSharedWithNative : 0U);
            t.pools[0].link_rtt_ns = pool.link_rtt_ns;
            t.pools[0].link_bandwidth_bytes_per_s = pool.link_bandwidth;
        }
        if (cache_sets != 0) {
            const std::uint64_t bytes = std::uint64_t{cache_sets} * sizeof(hbfsim::arch::TagSet) +
                                        std::uint64_t{cache_sets} * cache_ways * sizeof(hbfsim::arch::TagEntry);
            if (bytes > cache_tags_bytes) {
                if (cache_tags) cuMemFree(cache_tags);
                ck(cuMemAlloc(&cache_tags, bytes), "alloc cache tags");
                cache_tags_bytes = bytes;
            }
            ck(cuMemsetD8(cache_tags, 0, bytes), "clear cache tags");
            t.flags |= hbfsim::arch::kTableCacheEnabled;
            t.pools[0].flags |= hbfsim::arch::kPoolHbmCached;
            t.cache.sets_address = cache_tags;
            t.cache.entries_address = cache_tags + std::uint64_t{cache_sets} * sizeof(hbfsim::arch::TagSet);
            t.cache.sets = cache_sets;
            t.cache.ways = cache_ways;
            t.cache.policy = static_cast<std::uint32_t>(hbfsim::arch::ReplacementPolicy::Clock);
            t.cache.page_bytes = kPage;
        }
        ck(cuMemcpyHtoD(table, &t, sizeof(t)), "write table");
        pool_params = t.pools[0];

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
        h->request_timeout_ns = request_timeout_ns;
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
            r.file_offset = std::uint64_t{ranges[i].first} * kPage * file_page_stride;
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
        d.wait_cap_ns = wait_cap_ns;
        d.arch_table = table;
        fs::RefetchTable refetch_table{};
        if (refetch) {
            if (owners) cuMemFree(owners);
            ck(cuMemAlloc(&owners, plan.pages * 4), "alloc owners");
            ck(cuMemsetD32(owners, 0, plan.pages), "clear owners");
            d.refetch_owners = owners;
            refetch_table.enabled = 1;
            for (const auto& e : refetch_entries)
                if (!fs::refetch_insert(refetch_table, fs::refetch_kernel_hash(e.kernel.c_str()), e.grid_x,
                                        e.grid_y, e.grid_z, e.dram_read_bytes, e.non_weight_bytes))
                    throw std::runtime_error("refetch table full");
        }
        std::vector<std::byte> area_image(sizeof(fs::Area));
        std::memcpy(area_image.data(), &d, sizeof(d));
        std::memcpy(area_image.data() + offsetof(fs::Area, refetch), &refetch_table, sizeof(refetch_table));
        std::memcpy(area_image.data() + offsetof(fs::Area, request_bandwidth), &request_table,
                    sizeof(request_table));
        ck(cuMemcpyHtoD(area, area_image.data(), area_image.size()), "write area");
        // The area was rewritten (selector 0): publish the case's table anew.
        publisher = fl::Publisher{};
        writer.tables = area + offsetof(fs::Area, latency);
        publish(latency);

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
        // Kernels of more threads than out_threads write only a prefix of out.
        result.out.resize(std::min(std::size_t{blocks} * threads, out_threads));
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

    // The pool table's counters (cache hits, misses, requests, ...).
    hbfsim::arch::PoolCounters pool_counters()
    {
        hbfsim::arch::ArchPoolTable t{};
        ck(cuMemcpyDtoH(&t, table, sizeof(t)), "read table");
        return t.counters[0];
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


}  // namespace settle_live