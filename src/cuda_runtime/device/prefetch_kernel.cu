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

// The first node of a CUDA graph with rewritten kernels: gives each node of the
// graph the number of this replay (hbfsim/graph_launches.hpp). One block. The
// graph's other nodes depend on it, and CUDA does not start a replay before the
// previous one of the same graph has ended.
extern "C" __global__ void __hbfsim_graph_number_v1(hbfsim::graph_launches::Table* table, unsigned graph)
{
    namespace gl = hbfsim::graph_launches;
    namespace fs = hbfsim::fast_settle;
    __shared__ unsigned long long first, area;
    const auto nodes = table->graphs[graph];
    if (threadIdx.x == 0) {
        auto* word = reinterpret_cast<unsigned long long*>(&table->sequence);
        unsigned long long seen = *reinterpret_cast<volatile unsigned long long*>(word);
        gl::Turn turn;
        for (;;) {
            turn = gl::take_turn(seen, nodes.count);
            const auto old = atomicCAS(word, seen, static_cast<unsigned long long>(turn.sequence));
            if (old == seen) break;
            seen = old;
        }
        first = turn.first;
        area = turn.restarted ? wait_view_field<std::uint64_t>(offsetof(fs::WaitView, area)) : 0;
        atomicAdd(reinterpret_cast<unsigned long long*>(&table->replays), 1ULL);
        if (turn.restarted) atomicAdd(reinterpret_cast<unsigned long long*>(&table->restarts), 1ULL);
    }
    __syncthreads();
    for (std::uint32_t i = threadIdx.x; i < nodes.count; i += blockDim.x) {
        table->entries[gl::index_of(nodes.first + i)] = gl::entry_of(nodes.first + i, first + i);
    }
    // The numbers start again. The waits are kept under the largest epoch that
    // their slot has seen (fast_settle::wait_slot): forget those of the old ones.
    if (area != 0) {
        auto& a = *reinterpret_cast<fs::Area*>(area);
        constexpr std::uint32_t half = fs::kWaitLaunches / 2;
        for (std::uint32_t i = threadIdx.x; i < half * fs::kWaitWarps; i += blockDim.x) {
            a.wait_chain[half + i / fs::kWaitWarps][i % fs::kWaitWarps] = 0;
        }
        for (std::uint32_t i = threadIdx.x; i < half; i += blockDim.x) a.wait_launch[half + i] = 0;
    }
}

// This launch's %gridid, for the host.
extern "C" __global__ void __hbfsim_launch_id_v1(unsigned long long* out)
{
    unsigned long long id;
    asm volatile("mov.u64 %0, %%gridid;" : "=l"(id));
    *out = id;
}

namespace {
// One matrix of rows (experts) inside one registered range.
struct RowMatrix {
    std::uint64_t base, stride;
    std::uint64_t range_base, file_page;  // logical page of an address
    std::uint32_t pages;                  // pages a row touches at most
    std::uint32_t pool;
};
struct RowSet {
    hbfsim::arch::ArchPoolTable* table;
    // Page directory of the settle area, 0 = none: it needs no range lookup.
    std::uint64_t words, hull;
    RowMatrix matrix[2];
    std::uint32_t page_shift, scale;
    std::uint32_t row_pages;  // of both matrices; 0 = nothing to prefetch
    // The queues that the demand of settle modules uses; area null: the pool
    // table's.
    hbfsim::fast_settle::SettleQueue queue;
};

__device__ std::uint32_t row_pages(std::uint64_t offset, std::uint64_t stride, std::uint64_t page)
{
    const bool aligned = offset % page == 0 && stride % page == 0;
    return static_cast<std::uint32_t>(aligned ? stride / page : (stride + page - 2) / page + 1);
}

__device__ bool row_matrix(RowSet& set, RowMatrix& m, std::uint64_t base, std::uint64_t stride,
                           unsigned rows, std::uint64_t control, std::uint64_t generation,
                           hbfsim::device::DeviceTimingState* state)
{
    if (!stride) return false;
    if (set.words) {
        // The host entry checked that the matrix is registered.
        const std::uint64_t page = 1ULL << set.page_shift;
        m = {base, stride, set.hull, 0, row_pages(base - set.hull, stride, page), m.pool};
        return base >= set.hull;
    }
    const auto* header = reinterpret_cast<const SharedControlHeader*>(control);
    const SharedRangeRecord* range = nullptr;
    if (state) {
        const auto view = open_control_snapshot(control_snapshot_of(state), control, generation);
        if (view.usable) {
            range = find_range(view.ranges, view.count, base);
            if (!range) return false;
            header = view.header;
        }
    }
    if (!range) {
        if (!control_header_valid(header, generation)) return false;
        const auto n = system_acquire(&header->range_count);
        if (n > hbfsim::device::kRangeCapacity) return false;
        range = find_range(reinterpret_cast<const SharedRangeRecord*>(
            reinterpret_cast<const std::byte*>(header) + header->range_offset), n, base);
    }
    if (!range || range->mode != 1 || !range->page_bytes ||
        (range->page_bytes & (range->page_bytes - 1)) || base < range->base ||
        base - range->base >= range->length ||
        (range->length - (base - range->base)) / stride < rows) return false;
    const auto pools = arch_pool_lookup(header);
    if (!pools.table || !(pools.table->flags & hbfsim::arch::kTableCacheEnabled)) return false;
    const auto pool = hbfsim::arch::select_pool(*pools.table, range->reserved1);
    if (!pool.valid || !(pools.table->pools[pool.index].flags & hbfsim::arch::kPoolHbmCached))
        return false;
    const auto page = range->page_bytes;
    m = {base, stride, range->base, range->file_offset / page,
         row_pages(base - range->base, stride, page), pool.index};
    set.table = pools.table;
    set.page_shift = static_cast<std::uint32_t>(__ffsll(page) - 1);
    set.scale = header->time_scale;
    return true;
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


// The fill of a prefetched page: a place in the pool's queues from the
// launch's start on. The kernel adds the counters once per warp.
struct RowFill {
    RoutedOps* ops;
    hbfsim::arch::ArchPoolTable* table;
    std::uint32_t pool;
    std::uint64_t page;
    std::uint32_t bytes;
    std::uint64_t arrival;
    std::uint32_t scale;
    hbfsim::fast_settle::SettleQueue queue;
    __device__ hbfsim::arch::FillResult operator()() const
    {
        const auto s = queue.area != nullptr
                           ? queue.reserve(*ops, *table, pool, page, bytes, arrival, scale)
                           : hbfsim::arch::reserve_pool(*ops, *table, pool, page, bytes, 0, arrival, scale);
        return {s.ready_ns, s.valid};
    }
};

constexpr unsigned kRowWords = 2048;  // 65,536 rows

// The k-th chosen row.
__device__ unsigned chosen_row(const unsigned* chosen, unsigned k)
{
    for (unsigned w = 0; w < kRowWords; ++w) {
        auto bits = chosen[w];
        const unsigned n = __popc(bits);
        if (k < n) {
            while (k--) bits &= bits - 1;
            return w * 32 + __ffs(bits) - 1;
        }
        k -= n;
    }
    return ~0U;
}

// The settle area's cache view, or a null table. The loads that do not need
// each other's results are issued together: three round trips to memory.
__device__ void directory_view(RowSet& set, std::uint64_t control, std::uint64_t generation)
{
    namespace settle = hbfsim::fast_settle;
    const auto* cached = reinterpret_cast<const volatile unsigned long long*>(__hbfsim_device_state_cache);
    const auto for_control = cached[0], for_generation = cached[1], pointer = cached[2];
    if (!control || !generation) return;
    auto* state = reinterpret_cast<hbfsim::device::DeviceTimingState*>(static_cast<std::uintptr_t>(pointer));
    if (for_control != control || for_generation != generation || !pointer) {
        state = settle_timing_state(control, generation);
        if (!state) return;
    }
    const auto* fields = reinterpret_cast<const volatile std::uint64_t*>(state);
    const auto magic = fields[0], version = fields[1];
    const auto poisoned = *reinterpret_cast<const volatile std::uint64_t*>(&state->poisoned);
    const auto address = *reinterpret_cast<const volatile std::uint64_t*>(
        &control_snapshot_of(state)->head.fast_area_address);
    if (magic != hbfsim::device::kDeviceTimingStateMagic || version != generation || poisoned || !address)
        return;
    const auto& d = reinterpret_cast<const volatile settle::Area*>(static_cast<std::uintptr_t>(address))->descriptor;
    const auto* head = reinterpret_cast<const volatile std::uint64_t*>(&d);
    const auto area_magic = head[0], area_version = head[1];
    const std::uint64_t directory = d.directory, table = d.arch_table, hull = d.hull_begin, cache = d.cache;
    const std::uint32_t shift = d.page_shift;
    const auto scale = static_cast<std::uint32_t>(d.time_scale);
    if (area_magic != settle::kDescriptorMagic || area_version != generation || !directory ||
        !(cache & settle::kDescriptorCacheOn)) return;
    set.table = reinterpret_cast<hbfsim::arch::ArchPoolTable*>(table);
    set.words = directory;
    set.hull = hull;
    set.page_shift = shift;
    set.scale = scale;
    set.matrix[0].pool = set.matrix[1].pool = settle::descriptor_cache_pool(cache);
}

__device__ void choose(unsigned* chosen, unsigned* distinct, unsigned row)
{
    const unsigned bit = 1U << (row % 32);
    if (!(chosen[row / 32] & bit) && !(atomicOr(&chosen[row / 32], bit) & bit)) atomicAdd(distinct, 1U);
}

constexpr unsigned kStagedScores = 4096;

// Chooses, for every token, the 'best' rows with the largest scores (BF16,
// tokens x rows; ties go to the lower row), as torch.topk would. One thread
// per row and token ranks its score; the scores of a few tokens are staged
// in shared memory first.
__device__ void choose_best(unsigned* chosen, unsigned* distinct, unsigned short* staged,
                            const unsigned short* scores, unsigned tokens, unsigned rows, unsigned best)
{
    const auto total = static_cast<std::uint64_t>(tokens) * rows;
    const auto rank = [&](const unsigned short* from, std::uint64_t i) {
        const auto value = [&](std::uint64_t at) { return __uint_as_float(static_cast<unsigned>(from[at]) << 16); };
        const auto row = static_cast<unsigned>(i % rows);
        const auto token = i - row;
        const auto own = value(i);
        unsigned ahead = 0;
        for (unsigned other = 0; other < rows; ++other) {
            const auto v = value(token + other);
            ahead += v > own || (v == own && other < row);
        }
        if (ahead < best) choose(chosen, distinct, row);
    };
    if (total <= kStagedScores) {
        for (std::uint64_t i = threadIdx.x; i < total; i += blockDim.x) staged[i] = scores[i];
        __syncthreads();
        for (std::uint64_t i = threadIdx.x; i < total; i += blockDim.x) rank(staged, i);
    } else {
        for (std::uint64_t i = threadIdx.x; i < total; i += blockDim.x) rank(scores, i);
    }
}
} // namespace

// Prefetches the rows a device array of indices names (count indices, one row
// per distinct value in [0, rows)) in one or two matrices, for example both
// weight matrices of the experts a router chose. best != 0: ids holds BF16
// scores of count tokens x rows instead, and each token names its best rows.
// The routing decision starts service without a round trip through the host.
// Every thread checks a few pages: a resident page costs one read of its
// directory word, so experts that are already in the cache cost no walk of
// the tag array. Every page that misses is requested at the time the launch
// started: the hardware the kernel stands for issues them together.
extern "C" __global__ void __hbfsim_prefetch_routed_v1(
    std::uint64_t base, std::uint64_t stride, const int* ids, unsigned count, unsigned rows,
    std::uint64_t second_base, std::uint64_t second_stride, unsigned best)
{
    namespace arch = hbfsim::arch;
    const auto arrival = gpu_time_ns();
    __shared__ unsigned chosen[kRowWords];
    __shared__ unsigned short staged[kStagedScores];
    __shared__ RowSet set;
    __shared__ unsigned distinct;
    const unsigned words = (rows + 31) / 32;
    if (words > kRowWords) return;
    for (unsigned w = threadIdx.x; w < words; w += blockDim.x) chosen[w] = 0;
    // The last thread has the fewest rows to choose: it finds the cache
    // while the others choose.
    const bool finder = threadIdx.x == blockDim.x - 1;
    if (threadIdx.x == 0) distinct = 0;
    if (finder) {
        set.row_pages = 0;
        set.words = 0;
        set.matrix[1].pages = 0;
        set.queue = {};
    }
    __syncthreads();
    if (finder) {
        const auto control = module_constant(&__hbfsim_control);
        const auto generation = module_constant(&__hbfsim_control_generation);
        directory_view(set, control, generation);
        set.queue = settle_queue(generation);
        auto* state = control && generation && !set.words ? settle_timing_state(control, generation) : nullptr;
        bool valid = control && generation &&
                     row_matrix(set, set.matrix[0], base, stride, rows, control, generation, state);
        if (valid && second_stride)
            valid = row_matrix(set, set.matrix[1], second_base, second_stride, rows, control, generation, state);
        if (valid) set.row_pages = set.matrix[0].pages + set.matrix[1].pages;
    }
    if (best) {
        choose_best(chosen, &distinct, staged, reinterpret_cast<const unsigned short*>(ids), count, rows, best);
    } else {
        for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
            const auto row = static_cast<unsigned>(ids[i]);
            if (row < rows) choose(chosen, &distinct, row);
        }
    }
    __syncthreads();
    if (set.row_pages == 0) return;

    auto& table = *set.table;
    RoutedOps ops;
    unsigned present = 0, issued[2] = {}, evicted = 0;
    const unsigned page_bytes = 1U << set.page_shift;
    const arch::TagArrayDesc cache = table.cache;
    auto queue = set.queue;
    const auto total = static_cast<std::uint64_t>(distinct) * set.row_pages;
    for (std::uint64_t g = threadIdx.x + static_cast<std::uint64_t>(blockIdx.x) * blockDim.x; g < total;
         g += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
        const auto row = chosen_row(chosen, static_cast<unsigned>(g / set.row_pages));
        auto page = static_cast<unsigned>(g % set.row_pages);
        const unsigned which = page >= set.matrix[0].pages;
        const auto& m = set.matrix[which];
        if (which) page -= set.matrix[0].pages;
        const auto begin = m.base + row * m.stride - m.range_base;
        const auto first = (begin >> set.page_shift) + page;
        if (first > (begin + m.stride - 1) >> set.page_shift) continue;
        arch::TagResult result{};
        queue.sequence = static_cast<std::uint32_t>(g);
        if (set.words) {
            auto* words = reinterpret_cast<std::uint64_t*>(set.words);
            const auto seen = ops.load64(words + first);
            const RowFill fill{&ops, &table, m.pool, arch::directory_page(seen), page_bytes, arrival, set.scale,
                               queue};
            result = arch::directory_access(ops, cache, words, first, seen, arrival, false, fill);
        } else {
            const auto logical = m.file_page + first;
            const RowFill fill{&ops, &table, m.pool, logical, page_bytes, arrival, set.scale, queue};
            result = arch::tag_access(ops, table.cache, logical + 1, 0, arrival, fill);
        }
        if (result.outcome == arch::TagOutcome::Hit) ++present;
        if (result.outcome == arch::TagOutcome::Miss) {
            ++issued[which];
            evicted += result.evicted;
        }
    }
    const auto mask = __activemask();
    const bool leader = static_cast<int>(threadIdx.x % 32) == __ffs(mask) - 1;
    present = __reduce_add_sync(mask, present);
    evicted = __reduce_add_sync(mask, evicted);
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned n = __reduce_add_sync(mask, issued[i]);
        if (!leader || !n) continue;
        const auto& params = table.pools[set.matrix[i].pool];
        auto& c = table.counters[set.matrix[i].pool];
        const std::uint64_t bytes = static_cast<std::uint64_t>(n) * page_bytes;
        arch::DeviceArchOps one;
        one.add64(&c.requests, n);
        one.add64(&c.prefetch_requests, n);
        one.add64(&c.bytes, bytes);
        one.add64(&c.service_ns, n * arch::pool_service(params, page_bytes, 0).service_ns);
        if (params.flags & arch::kPoolHasLink) one.add64(&c.link_bytes, bytes);
        if (params.flags & arch::kPoolSharedWithNative) one.add64(&c.shared_native_bytes, bytes);
    }
    if (leader && present)
        arch::DeviceArchOps{}.add64(&table.counters[set.matrix[0].pool].prefetch_already_present, present);
    if (leader && evicted)
        arch::DeviceArchOps{}.add64(&table.counters[set.matrix[0].pool].cache_evictions, evicted);
}
