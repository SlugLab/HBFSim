// Shared fixture of the FAST settle GPU tests (settle_live_test.cpp,
// consume_live_test.cpp): a hand-built control region, device timing state,
// range-table snapshot, architecture pool table and settle area, a native
// and an instrumented copy of one PTX module, and timed launches.
#pragma once
#include "transform.hpp"
#include "../../src/cuda_runtime/device/hbf_device.cuh"
#include <hbfsim/arch_pool.hpp>
#include <hbfsim/control_flags.hpp>
#include <hbfsim/device_cc.hpp>
#include <hbfsim/fast_latency.hpp>
#include <hbfsim/fast_settle.hpp>
#include <cuda.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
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
    bool latency_table{false};  // the last configure() gave per-class latencies
    fl::Publisher publisher;
    AreaTableWriter writer;

    // Flash effects (hbfsim/fast_flash.hpp) of the configuration configure()
    // wrote last; page_latency and trace are device arrays or 0.
    hbfsim::fast_flash::State set_flash(const hbfsim::fast_flash::Config& c, CUdeviceptr page_latency,
                                        CUdeviceptr trace)
    {
        namespace ff = hbfsim::fast_flash;
        if (!ff::valid(c)) throw std::runtime_error("flash configuration");
        auto image = std::make_unique<ff::State>();
        fs::Descriptor d{};
        ck(cuMemcpyDtoH(&d, area, sizeof(d)), "read descriptor");
        ff::fill(*image, c, page_latency, trace, d.stack_transfer_ps);
        ck(cuMemcpyHtoD(area + offsetof(fs::Area, flash), image.get(), sizeof(*image)), "write flash");
        return *image;
    }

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
    CUdeviceptr directory{};
    std::vector<std::uint64_t> directory_image;  // its words before any fill
    // Extra reverse mappings for eviction targets outside the active layer.
    std::uint64_t directory_capacity{0};
    // cache_module: build the settle module with the cache claim
    // (TransformRequest::fast_cache).
    explicit Fixture(const std::string& ptx, bool consume = false, bool slack = false,
                     const std::string& l2_priority = {}, bool with_refetch = false,
                     bool request_bytes = false, bool cache_module = false,
                     bool interleaved = false, bool every_read = false, bool flash = false)
        : Fixture(build_request(ptx, consume, slack, l2_priority, with_refetch, request_bytes,
                                cache_module, interleaved, every_read, flash))
    {
    }
    static hbfsim::ptx::TransformRequest build_request(
        const std::string& ptx, bool consume, bool slack, const std::string& l2_priority = {},
        bool with_refetch = false, bool request_bytes = false, bool cache_module = false,
        bool interleaved = false, bool every_read = false, bool flash = false)
    {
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
        request.fast_every_read = every_read;
        request.fast_flash = flash;
        request.fast_block_frequency = hbfsim::fast_impl::block_frequency_from_environment();
#if defined(HBFSIM_SETTLE_LIVE_PTXAS)
        request.ptxas = HBFSIM_SETTLE_LIVE_PTXAS;
#endif
        return request;
    }
    // A caller-made request. own_data: allocate and fill the data array.
    std::string transformed;
    bool borrowed{false};  // data belongs to the caller
    bool waits{false};     // the module has the in-kernel wait (fast_wait)
    std::string refusal;   // why it has not the mode that was asked for
    // The in-kernel wait. cache, stacks: as the pool needs; uncached: every load
    // is a request (pool key l2_cached false; configure() with request_table).
    struct WaitOptions {
        bool cache{false};
        bool stacks{false};
        bool uncached{false};
        bool flash{false};
        bool banks{false};
        bool native{false};
    };
    static hbfsim::ptx::TransformRequest wait_request(const std::string& ptx, const WaitOptions& options)
    {
        auto request = build_request(ptx, false, false, {}, false, false, options.cache, options.stacks, false,
                                     options.flash);
        request.fast_wait = true;
        request.fast_access_count = true;
        request.fast_uncached = options.uncached;
        request.fast_banks = options.banks;
        request.fast_wait_each_load = hbfsim::fast_impl::each_load_from_environment();
        request.fast_wait_exposed_copies = hbfsim::fast_impl::exposed_copies_from_environment();
        request.fast_native = options.native;
        return request;
    }
    static hbfsim::ptx::TransformRequest wait_request(const std::string& ptx) { return wait_request(ptx, {}); }
    explicit Fixture(const hbfsim::ptx::TransformRequest& request, bool own_data = true,
                     unsigned register_cap = 0)
        : refetch(request.fast_refetch), borrowed(!own_data)
    {
        ck(cuModuleLoadData(&native, request.full_ptx.c_str()), "load native PTX");
        const auto result = hbfsim::ptx::transform_ptx(request);
        if (!result.modified) throw std::runtime_error("pass did not modify the module");
        transformed = result.output_ptx;
        // Optional single-kernel control. Keep the transformed instructions
        // identical while changing the register bound passed to the driver.
        if (register_cap) {
            const std::string marker = ".maxnreg ";
            auto at = transformed.find(marker);
            if (at == std::string::npos || transformed.find(marker, at + 1) != std::string::npos)
                throw std::runtime_error("expected one PTX register bound");
            at += marker.size();
            const auto end = transformed.find_first_not_of("0123456789", at);
            if (end == at || end == std::string::npos) throw std::runtime_error("invalid PTX register bound");
            transformed.replace(at, end - at, std::to_string(register_cap));
        }
        waits = result.wait_mode == "wait";
        refusal = result.consume_refusal;
        char log[16384] = {};
        CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* values[] = {log, reinterpret_cast<void*>(sizeof(log))};
        const auto status = cuModuleLoadDataEx(&settled, transformed.c_str(), 2, options, values);
        if (status != CUDA_SUCCESS) {
            std::fprintf(stderr, "%s\n", log);
            ck(status, "load settle PTX");
        }
        ck(cuMemAlloc(&control, control_bytes()), "alloc control");
        ck(cuMemAlloc(&state, hbfsim::device::kDeviceStateBytes), "alloc state");
        ck(cuMemAlloc(&table, sizeof(hbfsim::arch::ArchPoolTable)), "alloc table");
        ck(cuMemAlloc(&area, sizeof(fs::Area)), "alloc area");
        if (!own_data) return;
        ck(cuMemAlloc(&data, std::size_t{kAllocatedPages} * kPage), "alloc data");
        ck(cuMemAlloc(&out, out_threads * sizeof(unsigned)), "alloc out");
        std::vector<std::uint32_t> pattern(std::size_t{kAllocatedPages} * kPage / 4);
        for (std::size_t i = 0; i < pattern.size(); ++i)
            pattern[i] = static_cast<std::uint32_t>(i * 2654435761u + 12345u);
        ck(cuMemcpyHtoD(data, pattern.data(), pattern.size() * 4), "fill data");
    }
    ~Fixture()
    {
        for (auto p : {out, borrowed ? CUdeviceptr{0} : data, states, area, table, state, control, owners, cache_tags, directory})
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
            const bool in_hbm = std::find(native_pages.begin(), native_pages.end(), ranges[i].first) != native_pages.end();
            spans.push_back({r.base, r.length, r.mode, r.page_bytes, r.reserved1, r.file_offset, in_hbm});
        }
        ck(cuMemcpyHtoD(control, bytes.data(), bytes.size()), "write control");

        const auto plan = fs::plan_page_states(spans.data(), spans.size(), t, fs::kMaxStatePages);
        if (!plan.ok) throw std::runtime_error(std::string("plan: ") + plan.reason);
        if (plan.pages > states_capacity) {
            if (states) cuMemFree(states);
            ck(cuMemAlloc(&states, plan.pages * sizeof(fs::PageState)), "alloc states");
            states_capacity = plan.pages;
        }
        std::vector<fs::PageState> image(plan.pages, fs::PageState{fs::kNever, fs::kNever});
        for (const auto& [first, n] : plan.registered)
            for (std::uint64_t p = first; p < first + n; ++p) image[p] = {};
        ck(cuMemcpyHtoD(states, image.data(), image.size() * sizeof(image[0])), "write states");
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
        // Page directory, as the runtime builds it (context.cpp).
        directory_image.clear();
        if (plan.cache || plan.striped) {
            directory_image.assign(std::max(fs::directory_entries(plan), directory_capacity), 0);
            for (const auto& span : fs::directory_spans(plan, spans.data(), spans.size())) {
                const auto words = fs::directory_image(span, t.pools[0].stacks);
                std::copy(words.begin(), words.end(), directory_image.begin() + span.first);
            }
            if (directory) cuMemFree(directory);
            ck(cuMemAlloc(&directory, directory_image.size() * 8), "alloc directory");
            ck(cuMemcpyHtoD(directory, directory_image.data(), directory_image.size() * 8), "write directory");
            t.directory = {directory, plan.begin, plan.pages, plan.shift, 0};
            ck(cuMemcpyHtoD(table, &t, sizeof(t)), "write table directory");
            d.directory = directory;
        }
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
        latency_table = !latency.read_latency_ns.empty();
        last_table = t;
        last_plan = plan;
        last_descriptor = d;
        hbm_pages = false;
        publish_view(zero);
        // Drop the helper's cached timing-state pointer.
        const unsigned long long cache[3] = {0, 0, 0};
        put(settled, "__hbfsim_device_state_cache", cache);
        return d;
    }

    // What the last configure() wrote.
    hbfsim::arch::ArchPoolTable last_table{};
    fs::Plan last_plan{};
    fs::Descriptor last_descriptor{};
    bool queued{true};  // false: the transfers moved earlier (fast_flash.hpp, lead_ns)
    bool banks{false};  // pages of one bank wait for each other (request.fast_banks)
    std::uint32_t bank_count{0};  // banks (a power of two) instead of the pool's own number; 0: the pool's
    bool shared{false};  // the pool's link has other clients (request.fast_shared_link)
    // First pages of the ranges that the next configure() registers as pages in
    // HBM (request.fast_native), and WaitRun's fields for them.
    std::vector<std::uint32_t> native_pages;
    std::uint64_t native_ps{0};
    bool native_shared{false};
    bool hbm_pages{false};  // place_in_hbm() since the last configure()
    bool zero_view{false};  // the published view's

    void publish_view(bool zero)
    {
        zero_view = zero;
        auto view =
            fs::wait_view(last_descriptor, {.area = area,
                                            .timing = state,
                                            .zero_injected = zero,
                                            .latency_table = latency_table,
                                            .cache = &last_table.cache,
                                            .requests = &request_table,
                                            .queued = queued,
                                            .banks = banks,
                                            .shared = shared,
                                            .hbm_pages = hbm_pages || last_plan.native,
                                            .native = last_plan.native,
                                            .native_ps = native_ps,
                                            .native_shared = native_shared});
        if (bank_count != 0 && view.bank_mask != 0) view.bank_mask = bank_count - 1;
        put(settled, fs::kWaitViewSymbol, view);
    }

    // Changes latency, bandwidth (also of the link, if the pool has one) and
    // the wait flag of a configured fixture. The HBM cache keeps its pages.
    void retune(fs::Descriptor& d, const Pool& pool, bool zero)
    {
        auto& t = last_table;
        auto& params = t.pools[0];
        params.read_latency_ns = pool.latency_ns;
        params.bandwidth_bytes_per_s = pool.bandwidth;
        if (pool.link_bandwidth != 0) {
            params.link_rtt_ns = pool.link_rtt_ns;
            params.link_bandwidth_bytes_per_s = pool.link_bandwidth;
        }
        ck(cuMemcpyHtoD(table + offsetof(hbfsim::arch::ArchPoolTable, pools), &params, sizeof(params)), "write pool");
        const auto& plan = last_plan;
        const fs::DeviceLimits limits{d.sm_count, d.max_threads_per_sm, d.max_blocks_per_sm,
                                      d.max_smem_per_sm, d.reserved_smem_per_block, d.max_regs_per_sm};
        fs::Descriptor next{};
        if (!fs::describe(next, plan, t, 1, d.request_timeout_ns, static_cast<fs::Mode>(d.mode),
                          d.generation, d.page_states, limits))
            throw std::runtime_error("describe");
        next.arch_table = d.arch_table;
        next.directory = d.directory;
        pool_params = params;
        ck(cuMemcpyHtoD(area, &next, sizeof(next)), "write descriptor");
        d = last_descriptor = next;
        publish({});
        latency_table = false;
        set_zero(zero);
    }

    // Whether launches from now on wait.
    void set_zero(bool zero)
    {
        const std::uint32_t flags = zero ? hbfsim::control_flags::kZeroInjectedWait : 0U;
        ck(cuMemcpyHtoD(control + offsetof(SharedControlHeader, reserved0), &flags, sizeof(flags)), "flags");
        ck(cuMemcpyHtoD(state + sizeof(DeviceTimingState) + sizeof(hbfsim::device::DeviceWaitTrack) +
                            offsetof(hbfsim::device::ControlSnapshot, header) +
                            offsetof(SharedControlHeader, reserved0),
                        &flags, sizeof(flags)), "snapshot flags");
        publish_view(zero);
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
        const auto waited_before = mode != RunMode::Native && waits ? waited() : fs::LaunchRecord{};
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
            if (waits) {
                // No launch record: the pages and the critical wait add up.
                result.record = waited();
                result.record.pages -= waited_before.pages;
                result.record.delay_ns -= waited_before.delay_ns;
                result.record.realized_ns -= waited_before.realized_ns;
            }
            const auto after = counters();
            const auto* a = reinterpret_cast<const std::uint64_t*>(&after);
            const auto* b = reinterpret_cast<const std::uint64_t*>(&counters_before);
            auto* d = reinterpret_cast<std::uint64_t*>(&result.accounting);
            for (std::size_t i = 0; i < sizeof(after) / 8; ++i) d[i] = a[i] - b[i];
        }
        return result;
    }

    // Pages that the modeled system keeps in HBM: their reads are not charged,
    // as for pages outside the registered ranges.
    template <class Pages>
    void place_in_hbm(const Pages& pages)
    {
        std::vector<fs::PageState> image(last_plan.pages);
        ck(cuMemcpyDtoH(image.data(), states, image.size() * sizeof(image[0])), "read states");
        for (const auto page : pages) image.at(page) = {fs::kNever, fs::kNever};
        ck(cuMemcpyHtoD(states, image.data(), image.size() * sizeof(image[0])), "write states");
        hbm_pages = true;
        if (waits) publish_view(zero_view);
    }

    // The area's totals, with the pages that kernels with the in-kernel wait read.
    fs::Totals totals()
    {
        fs::Totals t{};
        ck(cuMemcpyDtoH(&t, area + offsetof(fs::Area, totals), sizeof(t)), "read totals");
        t.pages += wait_counts()[fs::kWaitCountPages];
        return t;
    }

    // Sums of the in-kernel wait so far: pages claimed, critical wait.
    std::array<std::uint64_t, fs::kWaitCounts> wait_counts()
    {
        std::uint64_t pages[fs::kWaitSms][fs::kWaitCounts];
        ck(cuMemcpyDtoH(pages, area + offsetof(fs::Area, wait_pages), sizeof(pages)), "read pages");
        std::array<std::uint64_t, fs::kWaitCounts> sum{};
        for (const auto& sm : pages)
            for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += sm[i];
        return sum;
    }
    fs::LaunchRecord waited()
    {
        fs::Totals totals{};
        ck(cuMemcpyDtoH(&totals, area + offsetof(fs::Area, totals), sizeof(totals)), "read totals");
        fs::LaunchRecord sum{};
        sum.pages = wait_counts()[fs::kWaitCountPages];
        sum.delay_ns = totals.delay_ns;
        sum.realized_ns = totals.realized_ns;
        return sum;
    }

    // The HBM cache's tags and directory words.
    struct CacheState {
        std::vector<hbfsim::arch::TagSet> sets;
        std::vector<hbfsim::arch::TagEntry> entries;
        std::vector<std::uint64_t> words;
    };
    CacheState cache_state()
    {
        CacheState s;
        s.sets.resize(cache_sets);
        ck(cuMemcpyDtoH(s.sets.data(), cache_tags, s.sets.size() * sizeof(hbfsim::arch::TagSet)), "read sets");
        s.entries.resize(std::size_t{cache_sets} * cache_ways);
        s.words.resize(directory_image.size());
        ck(cuMemcpyDtoH(s.entries.data(), cache_tags + std::uint64_t{cache_sets} * sizeof(hbfsim::arch::TagSet),
                        s.entries.size() * sizeof(hbfsim::arch::TagEntry)), "read tags");
        ck(cuMemcpyDtoH(s.words.data(), directory, s.words.size() * 8), "read directory");
        return s;
    }
    // The cache as configure() leaves it.
    void empty_cache()
    {
        const auto bytes = std::uint64_t{cache_sets} * sizeof(hbfsim::arch::TagSet) +
                           std::uint64_t{cache_sets} * cache_ways * sizeof(hbfsim::arch::TagEntry);
        ck(cuMemsetD8(cache_tags, 0, bytes), "clear cache tags");
        ck(cuMemcpyHtoD(directory, directory_image.data(), directory_image.size() * 8), "write directory");
    }
    void put_cache_state(const CacheState& s)
    {
        ck(cuMemcpyHtoD(cache_tags, s.sets.data(), s.sets.size() * sizeof(hbfsim::arch::TagSet)), "write sets");
        ck(cuMemcpyHtoD(cache_tags + std::uint64_t{cache_sets} * sizeof(hbfsim::arch::TagSet), s.entries.data(),
                        s.entries.size() * sizeof(hbfsim::arch::TagEntry)), "write tags");
        ck(cuMemcpyHtoD(directory, s.words.data(), s.words.size() * 8), "write directory");
    }

    // The pool table's counters (cache hits, misses, requests, ...).
    hbfsim::arch::PoolCounters pool_counters()
    {
        hbfsim::arch::ArchPoolTable t{};
        ck(cuMemcpyDtoH(&t, table, sizeof(t)), "read table");
        if (waits && cache_sets != 0) {
            // Kernels with the in-kernel wait count in the settle area.
            struct {
                void add64(std::uint64_t* p, std::uint64_t v) const { *p += v; }
            } plain;
            const auto counts = wait_counts();
            fs::account_cache_misses(plain, t, 0, counts[fs::kWaitCountPages]);
            t.counters[0].cache_hits += counts[fs::kWaitCountHits];
            t.counters[0].cache_inflight_hits += counts[fs::kWaitCountInflight];
            t.counters[0].cache_evictions += counts[fs::kWaitCountEvictions];
        }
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
        std::vector<fs::AccessBySm> by_sm(fs::kWaitSms);
        ck(cuModuleGetGlobal(&pointer, &size, settled, fs::kAccessBySmSymbol), "accesses by SM");
        ck(cuMemcpyDtoH(by_sm.data(), pointer, by_sm.size() * sizeof(fs::AccessBySm)), "read accesses by SM");
        for (const auto& sm : by_sm) fs::add_accesses(value, sm);
        return value;
    }
};


}  // namespace settle_live