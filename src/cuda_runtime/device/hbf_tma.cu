// TMA-aware variant of the regular helper. Non-TMA modules use hbf_device.cu.
#include "hbf_device.cu"
#include "hbf_tma_common.cuh"

namespace {
using Slot = hbfsim::device::SharedTensorMapSlot;
using u64 = std::uint64_t;
struct alignas(64) Maps {
    unsigned capacity, count;
    u64 generation;
    Slot slots[hbfsim::device::kTensorMapCapacity];
};
static_assert(offsetof(Maps, slots) == 64);
}
extern "C" __device__ Maps __hbfsim_tma_maps = {};
// Issued, HBM/HBF/OOB bytes, first HBF address, last HBF end, generation,
// service target, successful polls. Addresses describe a single-issue probe.
extern "C" __device__ unsigned long long __hbfsim_tma_stats[9] = {};

namespace {
__device__ const Slot* lookup_map(u64 address)
{
    const auto n = __hbfsim_tma_maps.count;
    if (!address || n > hbfsim::device::kTensorMapCapacity) return nullptr;
    for (unsigned i = n; i; --i) {
        const auto& s = __hbfsim_tma_maps.slots[i-1];
        if (!s.fenced || !s.publication_generation) continue;
        const auto* expected = reinterpret_cast<const u64*>(s.descriptor);
        const auto* actual = reinterpret_cast<const u64*>(address);
        unsigned k = 0;
        for (; k != 16 && expected[k] == actual[k]; ++k) {}
        if (k == 16) return &s;
    }
    return nullptr;
}
} // namespace

extern "C" __device__ u64 __hbfsim_tma_issue(
    u64 descriptor, u64, unsigned scope, unsigned group, unsigned,
    unsigned direction, unsigned mode, unsigned, u64, unsigned mask,
    int x, int y, int z, int w, int v, int, int, int)
{
    namespace d = hbfsim::device;
    const auto control = module_constant(&__hbfsim_control);
    const auto generation = module_constant(&__hbfsim_control_generation);
    if (!control) return 1;  // Unbound native execution.
    auto* h = reinterpret_cast<SharedControlHeader*>(control);
    if (!generation || scope || group != 1 || direction || mode || mask) return 0;
    const auto* s = lookup_map(descriptor);
    if (!s || !s->rank || s->rank > 5 || s->mode || s->interleave ||
        s->element_type >= 13 || s->element_stride[0] != 1) return 0;
    const auto width = d::tma_global_unit_bytes(s->element_type);
    const int coords[] = {x,y,z,w,v};
    const auto* cfg = h;
    const SharedRangeRecord* ranges = nullptr;
    unsigned count = 0;
    auto* state = settle_timing_state(control, generation);
    if (state) {
        const auto view = open_control_snapshot(control_snapshot_of(state), control, generation);
        if (view.usable) {
            cfg = view.header;
            ranges = view.ranges;
            count = view.count;
        }
    }
    if (!ranges) {
        if (!control_header_valid(h, generation)) return 0;
        count = system_acquire(&h->range_count);
        ranges = reinterpret_cast<const SharedRangeRecord*>(
            reinterpret_cast<const std::byte*>(h) + h->range_offset);
    }
    if (count > d::kRangeCapacity || cfg->timing_model != 1 || cfg->empirical_flags) return 0;
    const auto pools = arch_pool_lookup(cfg);
    if (pools.state == hbfsim::arch::TableState::Invalid) return 0;
    // Rows are contiguous in dimension zero. Split at every registered
    // boundary, including a boundary inside an element.
    u64 rows = 1;
    unsigned extent[5]{};
    for (unsigned j = 1; j < s->rank; ++j) {
        const auto stride = s->element_stride[j];
        if (!stride || !s->box_dim[j]) return 0;
        extent[j] = (s->box_dim[j] + stride - 1) / stride;
        rows *= extent[j];
    }
    const u64 row_bytes = u64(s->box_dim[0]) * width;
    if (!rows || !row_bytes || rows > 262144 / row_bytes) return 0;
    u64 hbm = 0, hbf = 0, oob = 0, first = 0, end = 0, ready = 1;
    u64 prev_page = UINT64_MAX;
    unsigned prev_range = UINT32_MAX;
    for (u64 row = 0; row < rows; ++row) {
        u64 addr = s->base_address, index = row;
        bool outside = false;
        for (unsigned j = 1; j < s->rank; ++j) {
            const u64 pos = static_cast<u64>(coords[j]) +
                            index % extent[j] * s->element_stride[j];
            index /= extent[j];
            if (pos >= s->global_dim[j]) { outside = true; break; }
            addr += pos * s->global_stride[j];
        }
        const long long lo = x > 0 ? x : 0;
        long long hi = static_cast<long long>(x) + s->box_dim[0];
        if (hi > static_cast<long long>(s->global_dim[0])) hi = s->global_dim[0];
        if (outside || hi <= lo) { oob += row_bytes; continue; }
        u64 left = (hi - lo) * width;
        oob += row_bytes - left;
        addr += lo * width;
        if (addr > UINT64_MAX - left) return 0;
        while (left) {
            const auto span = find_in_table(ranges, count, addr, left);
            u64 part = left;
            if (!span.inside) {
                if (span.overlap) part = span.next.base - addr;
                hbm += part;
            } else {
                const auto& r = span.record;
                if (r.mode != 1 || !(r.permissions & 1U) || !r.page_bytes) return 0;
                const u64 offset = addr - r.base;
                part = min(part, r.length - offset);
                if (!hbf) first = addr;
                if (pools.table) {
                    part = min(part, r.page_bytes - offset % r.page_bytes);
                    auto md = d::media_descriptor(r, addr, 1, 0);
                    auto pool = hbfsim::arch::select_pool(*pools.table, r.reserved1);
                    if (!md.valid || !md.bytes || !pool.valid) return 0;
                    const auto page = md.logical_address / md.bytes;
                    if (prev_range != r.range_id || prev_page != page) {
                        hbfsim::arch::DeviceArchOps ops{};
                        auto result = hbfsim::arch::arch_access(ops, *pools.table,
                            pool.index, page, md.bytes, 0, gpu_time_ns(), grid_epoch(), cfg->time_scale, addr);
                        if (!result.valid) return 0;
                        ready = max(ready, result.ready_ns);
                        prev_page = page;
                        prev_range = r.range_id;
                    }
                }
                hbf += part;
                end = addr + part;
            }
            if (!part) return 0;
            addr += part;
            left -= part;
        }
    }
    const u64 now = gpu_time_ns();
    if (hbf && !pools.table) {
        const u64 transfer = d::fast_transfer_ns(hbf, cfg->aggregate_bandwidth_bytes_per_s);
        if (!transfer || !cfg->time_scale || !cfg->read_latency_ns) return 0;
        const auto tail = reserve_fast_channel(h, state, now,
            d::saturating_multiply(transfer, cfg->time_scale)).end;
        ready = max(tail, d::saturating_add(now, d::saturating_multiply(
            cfg->read_latency_ns, cfg->time_scale)));
    }
    if (ready > d::saturating_add(now, cfg->request_timeout_ns)) return 0;
    if (hbf) {
        if (state) {
            device_fetch_add(&state->fast_requests, 1);
            device_fetch_add(&state->fast_modeled_ns, ready > now ? ready - now : 0);
        } else {
            system_fetch_add(&h->fast_requests, 1);
            system_fetch_add(&h->fast_modeled_ns, ready > now ? ready - now : 0);
        }
    }
    auto* stats = __hbfsim_tma_stats;
    atomicAdd(stats, 1ULL);
    atomicAdd(stats+1, hbm);
    atomicAdd(stats+2, hbf);
    atomicAdd(stats+3, oob);
    atomicExch(stats+4, first);
    atomicExch(stats+5, end);
    atomicExch(stats+6, s->descriptor_generation);
    atomicExch(stats+7, ready);
    return cfg->reserved0 & hbfsim::control_flags::kZeroInjectedWait ? 1 : ready;
}

extern "C" __device__ unsigned __hbfsim_tma_barrier_poll(u64 deadline, u64)
{
    if (deadline > gpu_time_ns()) return 0;
    atomicAdd(__hbfsim_tma_stats + 8, 1ULL);
    return 1;
}
