// One-warp kernel behind the host entry hbfsim_prefetch_async
// (include/hbfsim/prefetch.h). The launch gate compiles this file to PTX at
// build time, embeds it, loads it once per CUDA context and binds the module's
// __hbfsim_control / __hbfsim_control_generation like any instrumented module.
// This module instantiates the cooperative span walker. Device callers of
// __hbfsim_arch_prefetch_v1 keep the scalar entry point.
#include "hbf_device.cu"

extern "C" __global__ void __hbfsim_prefetch_kernel_v1(std::uint64_t address,
                                                       std::uint64_t bytes)
{
    if (blockIdx.x == 0) {
        (void)prefetch_span<true>(address, bytes);
    }
}

// Stream-ordered origin for opt-in serial memory service. Use the same
// generation-checked binding as the other internal kernels.
extern "C" __global__ void __hbfsim_serial_clock_v1()
{
    const auto start = gpu_time_ns();
    const auto control = module_constant(&__hbfsim_control);
    const auto generation = module_constant(&__hbfsim_control_generation);
    if (!control || !generation) return;
    auto* state = settle_timing_state(control, generation);
    auto* area = state ? settle_area_of(state, generation) : nullptr;
    if (!area) return;
    area->totals.serial_start_ns = start;
    area->totals.serial_grid = grid_epoch();
}

namespace {
struct RoutedSpan {
    hbfsim::arch::ArchPoolTable* table;
    std::uint64_t page, pages;
    unsigned pool, bytes, scale;
};

__device__ RoutedSpan routed_span(std::uint64_t base, std::uint64_t stride, unsigned row)
{
    const auto control = module_constant(&__hbfsim_control);
    const auto generation = module_constant(&__hbfsim_control_generation);
    if (!control || !generation) return {};
    const auto* header = reinterpret_cast<const SharedControlHeader*>(control);
    auto* state = settle_timing_state(control, generation);
    const SharedRangeRecord* range = nullptr;
    if (state) {
        const auto view = open_control_snapshot(control_snapshot_of(state), control, generation);
        if (view.usable) {
            range = find_range(view.ranges, view.count, base);
            if (!range) return {};
            header = view.header;
        }
    }
    if (!range) {
        if (!control_header_valid(header, generation)) return {};
        const auto n = system_acquire(&header->range_count);
        if (n > hbfsim::device::kRangeCapacity) return {};
        range = find_range(reinterpret_cast<const SharedRangeRecord*>(
            reinterpret_cast<const std::byte*>(header) + header->range_offset), n, base);
    }
    if (!range || range->mode != 1 || !range->page_bytes || !stride ||
        base < range->base || base - range->base >= range->length ||
        (range->length - (base - range->base)) / stride <= row) return {};
    const auto pools = arch_pool_lookup(header);
    if (!pools.table) return {};
    const auto pool = hbfsim::arch::select_pool(*pools.table, range->reserved1);
    if (!pool.valid) return {};
    const auto offset = base + row * stride - range->base;
    const auto first = offset / range->page_bytes;
    const auto last = (offset + stride - 1) / range->page_bytes;
    const auto media = hbfsim::device::media_descriptor(
        *range, range->base + first * range->page_bytes, 1, 0);
    if (!media.valid || !media.bytes) return {};
    return {pools.table, media.logical_address / media.bytes, last - first + 1,
            pool.index, media.bytes, header->time_scale};
}

// Coalesce increments to the same counter or queue tail. Every lane gets its
// own disjoint subinterval in lane order, after its own earliest start.
struct RoutedOps : hbfsim::arch::DeviceArchOps {
    __host__ __device__ std::uint64_t fetch_add64(std::uint64_t* addr, std::uint64_t value) const
    {
#if defined(__CUDA_ARCH__)
        const unsigned group = __match_any_sync(__activemask(), reinterpret_cast<unsigned long long>(addr));
        const unsigned members = __match_any_sync(group, static_cast<unsigned long long>(value));
        const unsigned lane = threadIdx.x % 32;
        const auto first = __ffs(members) - 1;
        unsigned long long start = 0;
        if (lane == first) start = DeviceArchOps::fetch_add64(addr, value * __popc(members));
        start = __shfl_sync(members, start, first);
        return start + __popc(members & ((1U << lane) - 1)) * value;
#else
        return DeviceArchOps::fetch_add64(addr, value);
#endif
    }
    __host__ __device__ void add64(std::uint64_t* p, std::uint64_t v) const
    {
        (void)fetch_add64(p, v);
    }
};

__device__ void routed_page(const RoutedSpan& span, std::uint64_t page)
{
    namespace arch = hbfsim::arch;
    namespace fast = hbfsim::fast_settle;
    RoutedOps ops;
    auto& table = *span.table;
    auto& counters = table.counters[span.pool];
    const auto now = gpu_time_ns();
    arch::PoolSchedule schedule{};
    const arch::PoolFill<RoutedOps> fill{&ops, &table, span.pool, page, span.bytes,
                                         now, span.scale, false, &schedule};
    const auto result = fast::cache_tag_access(ops, table.cache, page + 1, now, fill);
    if (result.outcome == arch::TagOutcome::Hit)
        ops.add64(&counters.prefetch_already_present, 1);
    if (result.evicted) ops.add64(&counters.cache_evictions, 1);
}
} // namespace

// Routed rows are independent requests. Select on the device so a routing
// decision can start service without a round trip through the host.
extern "C" __global__ void __hbfsim_prefetch_routed_v1(
    std::uint64_t base, std::uint64_t stride, const int* ids, unsigned count, unsigned rows)
{
    // Decode typically has fewer indices than experts. Assign one task per
    // index, keeping only its first occurrence. Dense inputs use one per row.
    const bool sparse = count < rows;
    const unsigned task = blockIdx.y;
    const unsigned row = sparse ? static_cast<unsigned>(ids[task]) : task;
    if (row >= rows) return;
    bool found = false;
    const auto end = sparse ? task : count;
    for (std::uint64_t i = threadIdx.x; i < end; i += blockDim.x) {
        if (ids[i] == static_cast<int>(row)) {
            found = true;
            break;
        }
    }
    if (__syncthreads_or(found) == sparse) return;
    __shared__ RoutedSpan span;
    if (!threadIdx.x) span = routed_span(base, stride, row);
    __syncthreads();
    if (!span.table || !(span.table->flags & hbfsim::arch::kTableCacheEnabled) ||
        !(span.table->pools[span.pool].flags & hbfsim::arch::kPoolHbmCached)) return;
    for (auto i = static_cast<std::uint64_t>(threadIdx.x + blockIdx.x * blockDim.x);
         i < span.pages; i += gridDim.x * blockDim.x)
        routed_page(span, span.page + i);
}
