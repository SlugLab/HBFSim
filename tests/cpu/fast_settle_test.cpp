// CPU tests of the FAST settle model (include/hbfsim/fast_settle.hpp): the
// per-launch delay rule, the launch epoch, and the page-state plan the host
// builds from the range table and the architecture pool table.
#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_settle.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,    \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace {

using hbfsim::arch::ArchPoolTable;
namespace fs = hbfsim::fast_settle;

// The a3 profile: one HBF pool, 4 KiB pages, 20 us read latency,
// 1.536 TB/s, one stack, per-launch page filter on, no HBM cache.
ArchPoolTable a3_table()
{
    ArchPoolTable table{};
    table.magic = hbfsim::arch::kTableMagic;
    table.version = hbfsim::arch::kTableVersion;
    table.table_bytes = sizeof(ArchPoolTable);
    table.pool_count = 1;
    table.default_pool = 0;
    table.flags = hbfsim::arch::kTableFilterEnabled;
    auto& pool = table.pools[0];
    pool.read_latency_ns = 20'000;
    pool.program_latency_ns = 100'000;
    pool.bandwidth_bytes_per_s = 1'536'000'000'000ULL;
    pool.stacks = 1;
    pool.page_bytes = 4096;
    pool.kind = static_cast<std::uint32_t>(hbfsim::arch::PoolKind::Hbf);
    pool.flags = hbfsim::arch::kPoolPresent;
    return table;
}

fs::Descriptor described(const ArchPoolTable& table, std::uint32_t time_scale,
                         const std::vector<fs::RangeSpan>& ranges)
{
    const auto plan = fs::plan_page_states(ranges.data(), ranges.size(), table,
                                           fs::kMaxStatePages);
    CHECK(plan.ok);
    fs::Descriptor descriptor{};
    CHECK(fs::describe(descriptor, plan, table, time_scale, 1'000'000'000ULL,
                       fs::Mode::Apply, 7, 0x1000));
    return descriptor;
}

constexpr std::uint64_t kBase = 0x7f0000000000ULL;  // 2 MiB aligned

void epoch_is_never_zero_or_never()
{
    const std::uint64_t grids[] = {0, 1, 2, 0xfffffffdULL, 0xfffffffeULL,
                                   0xffffffffULL, 0x100000000ULL,
                                   0x1fffffffdULL, UINT64_MAX};
    for (const auto grid : grids) {
        const auto epoch = fs::epoch_of(grid);
        CHECK(epoch != 0);
        CHECK(epoch != fs::kNever);
    }
    CHECK(fs::epoch_of(5) != fs::epoch_of(6));
}

void latency_bound_delay_is_chain_times_latency()
{
    const auto d = described(a3_table(), 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    // Four first touches in sequence by one warp, four pages in all: each
    // pays its sense and its own transfer (3 ns).
    CHECK(fs::settle_delay_ns(d, 4, 4) == 80'012);
    // One page.
    CHECK(fs::settle_delay_ns(d, 1, 1) == 20'003);
    CHECK(fs::settle_delay_ns(d, 0, 0) == 0);
}

void bandwidth_bound_delay_is_one_sense_and_the_stream()
{
    const auto d = described(a3_table(), 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    // The transfer is kept in picoseconds: ceil(4096 B * 1e12 / 1.536e12
    // B/s) = 2,667 ps per page (2.667 ns; rounding to whole ns per page
    // would charge 3 ns, 12.5 % more). 16,384 pages: the sense of the first
    // and ceil(43,696,128 ps).
    CHECK(d.stack_transfer_ps == 2'667 && d.sense_ns == 20'000);
    CHECK(fs::settle_delay_ns(d, 16'384, 1) == 20'000 + 43'697);
    CHECK(fs::settle_delay_ns(d, 16'384, 4) == 80'012);
}

void stacks_split_the_pages()
{
    auto table = a3_table();
    table.pools[0].stacks = 4;
    const auto d = described(table, 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    // Per stack: ceil(4096 * 4 * 1e12 / 1.536e12) = 10,667 ps; 16,385 pages
    // over 4 stacks: the fullest stack holds 4,097.
    CHECK(d.stack_transfer_ps == 10'667);
    CHECK(fs::settle_delay_ns(d, 16'385, 1) == 20'000 + (4'097ULL * 10'667 + 999) / 1000);
    // Claims of a pool of several stacks count pages per stack, whether or
    // not the stacks carry native traffic; one stack needs no count.
    const fs::RangeSpan r{kBase, 1ULL << 20, 1, 4096, 0, 8192};
    const auto plan = fs::plan_page_states(&r, 1, table, fs::kMaxStatePages);
    CHECK(plan.striped && d.interleaved == 1);
    CHECK(!fs::plan_page_states(&r, 1, a3_table(), fs::kMaxStatePages).striped);
    CHECK(!fs::plan_page_states(&r, 1, table, fs::kMaxStatePages, true).striped);
    // The page directory names each page's logical page and stack.
    const auto spans = fs::directory_spans(plan, &r, 1);
    CHECK(spans.size() == 1 && spans[0].first == 0 && spans[0].pages == 256 && spans[0].logical == 2);
    const auto words = fs::directory_image(spans[0], 4);
    CHECK(hbfsim::arch::directory_page(words[5]) == 7 && hbfsim::arch::directory_stack(words[5]) == 3);
    const fs::RangeSpan far{kBase, 4096, 1, 4096, 0, 1ULL << 60};
    CHECK(fs::directory_spans(plan, &far, 1).empty());
}

void linked_pool_adds_link_transfer_and_round_trip()
{
    auto table = a3_table();
    table.pools[0].flags |= hbfsim::arch::kPoolHasLink;
    table.pools[0].link_rtt_ns = 1'000;
    table.pools[0].link_bandwidth_bytes_per_s = 64'000'000'000ULL;  // 64 ns/page
    const auto d = described(table, 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    // One page: 20 us + max(3 ns, 64 ns) + 1 us, as arch::pool_service.
    CHECK(fs::settle_delay_ns(d, 1, 1) == 21'064);
    // Link-bound: one sense, 16,384 x 64 ns, one round trip.
    CHECK(fs::settle_delay_ns(d, 16'384, 1) == 20'000 + 16'384ULL * 64 + 1'000);
    // A link as fast as the stack (the daisy chain with nothing cached) costs
    // what the pool costs without it.
    table.pools[0].flags |= hbfsim::arch::kPoolSharedWithNative;
    table.pools[0].link_rtt_ns = 0;
    table.pools[0].link_bandwidth_bytes_per_s = table.pools[0].bandwidth_bytes_per_s;
    const auto chain = described(table, 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    const auto direct = described(a3_table(), 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    for (const std::uint64_t pages : {1ULL, 6'144ULL, 100'000ULL})
        for (const std::uint64_t elapsed : {0ULL, 30'000ULL})
            CHECK(fs::settle_delay_overlap_ns(chain, pages, 20'003, elapsed) ==
                  fs::settle_delay_overlap_ns(direct, pages, 20'003, elapsed));
}

void time_scale_multiplies_every_term()
{
    const auto d = described(a3_table(), 3, {{kBase, 64ULL << 20, 1, 4096, 0}});
    CHECK(fs::settle_delay_ns(d, 4, 4) == 240'036);
    CHECK(fs::settle_delay_ns(d, 16'384, 1) == 60'000 + (16'384ULL * 3 * 2'667 + 999) / 1000);
    // fast_modeled_ns keeps the unscaled service time per page.
    CHECK(d.unscaled_page_service_ns == 20'003);
}

void plan_covers_the_hull_and_marks_registered_pages()
{
    const std::vector<fs::RangeSpan> ranges = {
        {kBase + (8ULL << 20), 4ULL << 20, 1, 4096, 0},
        {kBase, 2ULL << 20, 1, 4096, 0},
    };
    const auto plan = fs::plan_page_states(ranges.data(), ranges.size(),
                                           a3_table(), fs::kMaxStatePages);
    CHECK(plan.ok);
    CHECK(plan.begin == kBase);
    CHECK(plan.shift == 12);
    CHECK(plan.pages == (12ULL << 20) / 4096);
    CHECK(plan.registered.size() == 2);
    // Sorted by first page.
    CHECK(plan.registered[0].first == 0);
    CHECK(plan.registered[0].second == 512);
    CHECK(plan.registered[1].first == 2048);
    CHECK(plan.registered[1].second == 1024);
    CHECK(plan.misaligned == 0);
}

void plan_counts_a_range_that_is_not_page_aligned()
{
    const std::vector<fs::RangeSpan> ranges = {
        {kBase, 8192, 1, 4096, 0},
        {kBase + 3 * 4096 + 512, 4096, 1, 4096, 0},
    };
    const auto plan = fs::plan_page_states(ranges.data(), ranges.size(),
                                           a3_table(), fs::kMaxStatePages);
    CHECK(plan.ok);
    CHECK(plan.misaligned == 1);
    // The second range touches pages 3 and 4.
    CHECK(plan.pages == 5);
    CHECK(plan.registered[1].first == 3);
    CHECK(plan.registered[1].second == 2);
    auto table = a3_table();
    table.pools[0].flags |= hbfsim::arch::kPoolInterleaved;
    CHECK(!fs::plan_page_states(ranges.data(), ranges.size(), table, fs::kMaxStatePages).ok);
    const fs::RangeSpan partial{kBase, 2048, 1, 4096, 0};
    CHECK(!fs::plan_page_states(&partial, 1, table, fs::kMaxStatePages).ok);
}

void plan_refuses_what_settle_cannot_model()
{
    const fs::RangeSpan good{kBase, 1ULL << 20, 1, 4096, 0};
    {   // capacity range
        const std::vector<fs::RangeSpan> r = {good, {kBase + (4ULL << 20), 4096, 2, 4096, 0}};
        CHECK(!fs::plan_page_states(r.data(), r.size(), a3_table(), fs::kMaxStatePages).ok);
    }
    {   // range page size differs from the pool page size
        const std::vector<fs::RangeSpan> r = {{kBase, 1ULL << 20, 1, 16384, 0}};
        CHECK(!fs::plan_page_states(r.data(), r.size(), a3_table(), fs::kMaxStatePages).ok);
    }
    {   // HBM cache in front of the pool: modeled (cache claim), flagged
        auto table = a3_table();
        table.flags |= hbfsim::arch::kTableCacheEnabled;
        table.pools[0].flags |= hbfsim::arch::kPoolHbmCached;
        const std::vector<fs::RangeSpan> r = {good};
        const auto plan = fs::plan_page_states(r.data(), r.size(), table, fs::kMaxStatePages);
        CHECK(plan.ok);
        CHECK(plan.cache);
        fs::Descriptor d{};
        CHECK(fs::describe(d, plan, table, 1, 1'000'000'000ULL, fs::Mode::Apply, 7, 0x1000));
        CHECK(d.cache == 1);
        // A cache that does not front this pool: no cache claim.
        table.pools[0].flags &= ~hbfsim::arch::kPoolHbmCached;
        const auto bypass = fs::plan_page_states(r.data(), r.size(), table, fs::kMaxStatePages);
        CHECK(bypass.ok && !bypass.cache);
        CHECK(fs::describe(d, bypass, table, 1, 1'000'000'000ULL, fs::Mode::Apply, 7, 0x1000));
        CHECK(d.cache == 0);
        CHECK(!fs::plan_page_states(r.data(), r.size(), a3_table(), fs::kMaxStatePages).cache);
    }
    {   // charge filter off: today's model charges per warp request, not per page
        auto table = a3_table();
        table.flags = 0;
        const std::vector<fs::RangeSpan> r = {good};
        CHECK(!fs::plan_page_states(r.data(), r.size(), table, fs::kMaxStatePages).ok);
    }
    {   // ranges on two pools
        auto table = a3_table();
        table.pool_count = 2;
        table.pools[1] = table.pools[0];
        table.pools[1].id = 1;
        const std::vector<fs::RangeSpan> r = {
            good, {kBase + (4ULL << 20), 4096, 1, 4096,
                   hbfsim::arch::encode_range_pool(1)}};
        CHECK(!fs::plan_page_states(r.data(), r.size(), table, fs::kMaxStatePages).ok);
    }
    {   // hull larger than the cap
        const std::vector<fs::RangeSpan> r = {good, {kBase + (1ULL << 40), 4096, 1, 4096, 0}};
        CHECK(!fs::plan_page_states(r.data(), r.size(), a3_table(), 1ULL << 20).ok);
    }
    {   // no timing range at all
        const std::vector<fs::RangeSpan> r = {};
        CHECK(!fs::plan_page_states(r.data(), r.size(), a3_table(), fs::kMaxStatePages).ok);
    }
}

void waves_follow_the_shared_memory_limit()
{
    // RTX PRO 6000: 102,400 bytes of shared memory per SM and 1,024 bytes
    // reserved per block, besides 188 SMs, 1,536 threads and 32 blocks per SM.
    const fs::DeviceLimits gpu{188, 1536, 32, 102400, 1024};
    // 256-thread blocks with 30 KiB each: the thread limit allows six per SM,
    // shared memory three (3 x 31 KiB), so 564 run at once.
    CHECK(fs::launch_waves(564, 256, 30 * 1024, gpu) == 1);
    CHECK(fs::launch_waves(565, 256, 30 * 1024, gpu) == 2);
    CHECK(fs::launch_waves(2048, 256, 30 * 1024, gpu) == 4);
    // Without shared memory only the reserved bytes count and the thread
    // limit binds, as before.
    CHECK(fs::launch_waves(1129, 256, 0, gpu) == 2);
    // A block that needs more than one SM holds is counted one per SM.
    CHECK(fs::launch_waves(376, 256, 200 * 1024, gpu) == 2);
    // Shared-memory capacity unknown: thread and block limits only.
    CHECK(fs::launch_waves(2048, 256, 30 * 1024, fs::DeviceLimits{188, 1536, 32}) == 2);
    // The descriptor keeps the shared-memory limits.
    const auto plan_ranges = std::vector<fs::RangeSpan>{{kBase, 1ULL << 20, 1, 4096, 0}};
    const auto plan = fs::plan_page_states(plan_ranges.data(), plan_ranges.size(),
                                           a3_table(), fs::kMaxStatePages);
    fs::Descriptor d{};
    CHECK(fs::describe(d, plan, a3_table(), 1, 1'000'000'000ULL, fs::Mode::Apply, 7,
                       0x1000, gpu));
    CHECK(d.max_smem_per_sm == 102400);
    CHECK(d.reserved_smem_per_block == 1024);
}

void waves_follow_the_register_limit()
{
    // RTX PRO 6000: 65,536 registers per SM besides 188 SMs, 1,536 threads,
    // 32 blocks and 102,400 bytes of shared memory per SM. Registers are
    // allocated per warp in units of 256.
    fs::DeviceLimits gpu{188, 1536, 32, 102400, 1024};
    gpu.max_regs_per_sm = 65536;
    // 256-thread blocks at 64 registers: 2,048 per warp, 32 warps = 4 blocks
    // per SM (the thread limit allows six), so 752 run at once.
    CHECK(fs::launch_waves(752, 256, 0, 64, gpu) == 1);
    CHECK(fs::launch_waves(753, 256, 0, 64, gpu) == 2);
    // 170 registers: 5,440 per warp rounded up to 5,632, 11 warps, one
    // 8-warp block per SM: 2,048 blocks take 11 waves.
    CHECK(fs::launch_waves(2048, 256, 0, 170, gpu) == 11);
    // 40 registers: 1,280 per warp, 51 warps, six blocks: the thread limit
    // binds, as without registers.
    CHECK(fs::launch_waves(1129, 256, 0, 40, gpu) == 2);
    CHECK(fs::launch_waves(1128, 256, 0, 40, gpu) == 1);
    // Register count unknown (0) or registers per SM unknown: no register limit.
    CHECK(fs::launch_waves(753, 256, 0, 0, gpu) == 1);
    CHECK(fs::launch_waves(753, 256, 0, 64, fs::DeviceLimits{188, 1536, 32, 102400, 1024}) == 1);
    // Shared memory and registers both limit: the smaller count wins (three
    // blocks by 30 KiB, four by 64 registers).
    CHECK(fs::launch_waves(565, 256, 30 * 1024, 64, gpu) == 2);
    // The descriptor keeps the register capacity.
    const auto plan_ranges = std::vector<fs::RangeSpan>{{kBase, 1ULL << 20, 1, 4096, 0}};
    const auto plan = fs::plan_page_states(plan_ranges.data(), plan_ranges.size(),
                                           a3_table(), fs::kMaxStatePages);
    fs::Descriptor d{};
    CHECK(fs::describe(d, plan, a3_table(), 1, 1'000'000'000ULL, fs::Mode::Apply, 7,
                       0x1000, gpu));
    CHECK(d.max_regs_per_sm == 65536);
}

void waves_follow_the_hardware_block_limit()
{
    // RTX PRO 6000: 188 SMs, 1,536 threads and 32 blocks per SM.
    const fs::DeviceLimits gpu{188, 1536, 32};
    // 1,024-thread blocks: one per SM, so 512 blocks run in 3 waves.
    CHECK(fs::launch_waves(512, 1024, gpu) == 3);
    // 256-thread blocks: six per SM, 1,128 at once: one wave.
    CHECK(fs::launch_waves(512, 256, gpu) == 1);
    CHECK(fs::launch_waves(1129, 256, gpu) == 2);
    // 32-thread blocks: the 32-block limit, not the thread limit, binds.
    CHECK(fs::launch_waves(188 * 32 + 1, 32, gpu) == 2);
    // Unknown limits: one wave.
    CHECK(fs::launch_waves(512, 1024, fs::DeviceLimits{}) == 1);
    // Blocks larger than the SM thread limit cannot run; count one per SM.
    CHECK(fs::launch_waves(376, 2048, gpu) == 2);
    // The descriptor keeps the limits it was described with.
    const auto plan_ranges = std::vector<fs::RangeSpan>{{kBase, 1ULL << 20, 1, 4096, 0}};
    const auto plan = fs::plan_page_states(plan_ranges.data(), plan_ranges.size(),
                                           a3_table(), fs::kMaxStatePages);
    fs::Descriptor d{};
    CHECK(fs::describe(d, plan, a3_table(), 1, 1'000'000'000ULL, fs::Mode::Apply, 7,
                       0x1000, gpu));
    CHECK(d.sm_count == 188 && d.max_threads_per_sm == 1536 && d.max_blocks_per_sm == 32);
}

// Computed-stall (slack) rule: the in-kernel stall the warps would have
// waited (stall chain = longest per-thread stall x waves, already in ns),
// or the transfer the pool needs beyond the time the kernel already ran,
// whichever is larger.
void slack_delay_is_stall_or_unhidden_transfer()
{
    const auto d = described(a3_table(), 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    CHECK(fs::slack_delay_ns(d, 4, 50'000, 0) == 50'000);
    CHECK(fs::slack_delay_ns(d, 0, 50'000, 0) == 0);
    // 20 us + 16,384 pages x 2.667 ns = 63,697 ns; the kernel ran 10 us.
    CHECK(fs::slack_delay_ns(d, 16'384, 0, 10'000) == 53'697);
    CHECK(fs::slack_delay_ns(d, 16'384, 55'000, 10'000) == 55'000);
    CHECK(fs::slack_delay_ns(d, 16'384, 0, 64'000) == 0);
}

// The consume variants read the page service (low half) and the per-page
// pool transfer (one stack's transfer over the stacks, high half) from one
// descriptor word the host fills.
void consume_view_packs_service_and_pool_transfer()
{
    const auto d = described(a3_table(), 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    // High half: the per-page pool transfer in picoseconds.
    CHECK(fs::consume_view(d) == (20'003ULL | (2'667ULL << 32)));
    CHECK(d.consume_view == fs::consume_view(d));
    auto table = a3_table();
    table.pools[0].stacks = 4;
    const auto four = described(table, 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    CHECK(fs::consume_view(four) == (20'011ULL | (2'667ULL << 32)));  // ceil(10,667 / 4)
    CHECK(fs::kConsumeViewOffset == offsetof(fs::Descriptor, consume_view));
}

// A consume variant keeps a register-limited kernel's blocks per SM: the
// largest register count (multiple of 8) with as many blocks per SM by
// registers as the native count; 0 (no cap) when threads per SM, not
// registers, limit the native kernel.
void consume_cap_keeps_register_limited_occupancy()
{
    CHECK(fs::consume_register_cap(86, 128, 1536) == 96);   // 5 blocks
    CHECK(fs::consume_register_cap(94, 128, 1536) == 96);
    CHECK(fs::consume_register_cap(120, 128, 1536) == 128); // 4 blocks
    // A 12 KiB tile permits seven 128-thread blocks on SM 120.
    CHECK(fs::wait_register_cap_sm120(40, 128, 12288) == 72);
    CHECK(fs::wait_register_cap_sm120(40, 128, 0) == 0);
    // Room for the claims of a cached pool: 72 has it; five blocks of 128 threads
    // with 96 registers become four with 128.
    CHECK(fs::wait_register_cap_sm120(94, 128, 16384) == 96);
    CHECK(fs::roomier_register_cap(72, 40, 128) == 72 && fs::roomier_register_cap(0, 40, 128) == 0);
    CHECK(fs::roomier_register_cap(96, 94, 128) == 128 && fs::roomier_register_cap(96, 86, 128) == 128);
    CHECK(fs::roomier_register_cap(96, 94, 0) == 96 && fs::roomier_register_cap(128, 120, 256) == 128);
    CHECK(fs::wait_register_cap_sm120(0, 128, 12288) == 0);
    CHECK(fs::consume_register_cap(40, 128, 1536) == 0);    // thread-limited
    CHECK(fs::consume_register_cap(0, 128, 1536) == 0);     // unknown
    CHECK(fs::consume_register_cap(86, 0, 1536) == 0);      // unknown block
    CHECK(fs::consume_register_cap(128, 256, 1536) == 128); // 2 blocks
}

}  // namespace

// Settle mode: the latency term is added to the kernel, the transfer
// replaces the part of the kernel's own run that already moved the bytes:
// modeled kernel = max(kernel + latency, transfer), so the delay is
// max(latency, transfer - elapsed) (the additive rule counted the
// transfer twice on a kernel that reads the same bytes from GPU memory).
void settle_delay_overlaps_the_transfer_with_the_kernel()
{
    const auto d = described(a3_table(), 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    // The busiest stripe, not the mean, determines an interleaved launch.
    auto table = a3_table();
    table.pools[0].stacks = 8;
    const auto striped = described(table, 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    CHECK(fs::settle_delay_overlap_ns(striped, 1'000, 0, 0, 125) == 22'667);
    CHECK(fs::settle_delay_overlap_ns(striped, 1'000, 0, 0, 900) == 39'201);
    // 1,000 pages: the sense and ceil(2,667,000 ps) = 2,667 ns of transfer.
    CHECK(fs::settle_delay_overlap_ns(d, 1'000, 0, 0) == 22'667);
    CHECK(fs::settle_delay_overlap_ns(d, 1'000, 0, 1'000) == 21'667);
    CHECK(fs::settle_delay_overlap_ns(d, 1'000, 25'000, 1'000) == 25'000);
    CHECK(fs::settle_delay_overlap_ns(d, 1'000, 0, 30'000) == 0);
    CHECK(fs::settle_delay_overlap_ns(d, 0, 5'000, 0) == 0);
}

// Waves: a wave contributes the largest latency of the warps that claimed
// pages in it; a wave whose warps found every page already fetched in this
// launch contributes nothing (access-cost K1/K4: the old rule charged
// the longest warp latency once per wave of the whole grid). Every wave has
// its own value, however many waves the grid has: the first kWaveBuckets
// in the slot's buckets, later ones in the area's wave arena; a late wave
// that claims a page adds its own latency once, not once per late wave.
void wave_sum_charges_only_waves_with_claims()
{
    std::uint64_t b[fs::kWaveBuckets] = {};
    b[0] = 200;
    CHECK(fs::wave_latency_sum(b, 4) == 200);
    b[1] = b[2] = b[3] = 200;
    CHECK(fs::wave_latency_sum(b, 4) == 800);
    // 40 waves, only wave 35 claimed: its latency once.
    std::vector<std::uint64_t> v(40, 0);
    v[35] = 100;
    CHECK(fs::wave_latency_sum_by([&](std::uint32_t i) { return v[i]; }, 40) == 100);
    v[0] = 50;
    v[39] = 70;
    CHECK(fs::wave_latency_sum_by([&](std::uint32_t i) { return v[i]; }, 40) == 220);
    // The device reads only the values a grid of n waves can write.
    int reads = 0;
    const auto sum = fs::wave_latency_sum_by([&](std::uint32_t i) { ++reads; return b[i]; }, 2);
    CHECK(sum == 400 && reads == 2);
    // The wave of a block (computed once per warp at kernel entry): no
    // shared last bucket.
    CHECK(fs::block_wave(5, 768, 1316) == fs::kSingleWave);   // one wave
    CHECK(fs::block_wave(5, 4096, 0) == fs::kSingleWave);     // occupancy unknown
    CHECK(fs::block_wave(1127, 4096, 1128) == 0);
    CHECK(fs::block_wave(1128, 4096, 1128) == 1);
    CHECK(fs::block_wave(1128ULL * 40, 1128ULL * 50, 1128) == 40);
    // Waves from kWaveBuckets on live in the area's wave arena, a ring of
    // kWaveArena entries; a launch's run starts at the entry its first late
    // writer reserved (the slot word holds 1 + start; 0 none).
    CHECK(fs::wave_arena_index(1, fs::kWaveBuckets) == 0);
    CHECK(fs::wave_arena_index(1 + 7, fs::kWaveBuckets + 3) == 10);
    CHECK(fs::wave_arena_index(fs::kWaveArena, fs::kWaveBuckets + 2) == 1);  // wraps
    // A launch with more late waves than the arena holds: the waves beyond
    // share its last entry.
    CHECK(fs::wave_arena_index(1, fs::kWaveBuckets + fs::kWaveArena + 5) == fs::kWaveArena - 1);
    CHECK(fs::wave_arena_entries(fs::kWaveBuckets + 9) == 9);
    CHECK(fs::wave_arena_entries(fs::kWaveBuckets) == 0);
    CHECK(fs::wave_arena_entries(fs::kWaveBuckets + fs::kWaveArena + 5) == fs::kWaveArena);
}

// The resident blocks per wave are the divisor of launch_waves; the 32-bit
// form the device uses gives the same count.
void resident_blocks_divide_the_waves()
{
    const fs::DeviceLimits limits{188, 1536, 24, 102400, 1024, 65536};
    for (std::uint32_t threads : {32U, 128U, 256U, 1024U})
        for (std::uint32_t smem : {0U, 12288U, 16384U, 30720U})
            for (std::uint32_t regs : {0U, 40U, 55U, 86U, 128U})
                CHECK(fs::resident_blocks32(threads, smem, regs, limits) ==
                      fs::resident_blocks(threads, smem, regs, limits));
    for (std::uint64_t blocks : {1ULL, 187ULL, 1128ULL, 1129ULL, 4096ULL}) {
        const auto r = fs::resident_blocks(256, 0, 40, limits);
        CHECK(r == 188ULL * 6);
        CHECK(fs::launch_waves(blocks, 256, 0, 40, limits) == (blocks + r - 1) / r);
    }
}

// The settle wait has no built-in cap: the request timeout of the run no
// longer ends it (on a slow NVMe tier 1.65 s delays were cut at 1.0006 s). A cap
// exists only when the run sets one (wait_cap_ns, HBFSIM_FAST_WAIT_CAP_NS).
void the_settle_wait_has_no_cap_by_default()
{
    const auto d = described(a3_table(), 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    CHECK(d.request_timeout_ns == 1'000'000'000ULL);
    CHECK(d.wait_cap_ns == 0);
}

// HBFSIM_FAST_WAIT_CAP_NS: unset, empty, 0 or not a number = no cap.
void wait_cap_comes_from_the_environment_value()
{
    CHECK(fs::wait_cap_from(nullptr) == 0);
    CHECK(fs::wait_cap_from("") == 0);
    CHECK(fs::wait_cap_from("0") == 0);
    CHECK(fs::wait_cap_from("2000000") == 2'000'000);
    CHECK(fs::wait_cap_from("2ms") == 0);
}

// Re-fetch option (HBFSIM_FAST_REFETCH=measure): the bandwidth term of a
// launch whose pages were read by more than one block uses the measured
// weight bytes of its (kernel, grid) signature: effective pages =
// max(P, ceil((DRAM read bytes - non-weight bytes) / page bytes)). A launch
// whose every page was read by one block keeps P (r = 1, no measurement).
void refetch_scales_the_transfer_pages()
{
    CHECK(fs::refetch_pages(1'000, 4096, 3ULL * 1'000 * 4096 + 512, 512) == 3'000);
    CHECK(fs::refetch_pages(1'000, 4096, 3ULL * 1'000 * 4096 + 1, 0) == 3'001);
    CHECK(fs::refetch_pages(0, 4096, 4096, 0) == 0); // all hits, no link traffic
    CHECK(fs::refetch_pages(1'000, 4096, 500ULL * 4096, 0) == 1'000);  // never below P
    CHECK(fs::refetch_pages(1'000, 4096, 100, 4'000) == 1'000);       // non-weight > DRAM
    // Signature hash: FNV-1a 32-bit of the entry name, low 21 bits (it rides
    // in bits 8..28 of the exit's registers argument).
    CHECK(fs::refetch_kernel_hash("fused_moe_kernel") == (fs::fnv1a32("fused_moe_kernel") & 0x1fffffU));
    CHECK(fs::fnv1a32("") == 2166136261U);
    CHECK(fs::fnv1a32("a") == 0xe40c292cU);
    fs::RefetchTable table{};
    CHECK(fs::refetch_insert(table, fs::refetch_kernel_hash("k"), 10, 1, 1, 4096, 0));
    const auto* e = fs::refetch_find(table, fs::refetch_kernel_hash("k"), 10, 1, 1);
    CHECK(e != nullptr && e->dram_read_bytes == 4096);
    CHECK(fs::refetch_find(table, fs::refetch_kernel_hash("k"), 11, 1, 1) == nullptr);
}

int main()
{
    fs::LaunchSlot slot{};
    slot.start = 42;
    CHECK(!fs::store_warp_exit(slot, 32, 16, 3, 2, 7, 900));
    CHECK(!fs::store_warp_exit(slot, 64, 32, 3, 2, 7, 900));
    CHECK(slot.packed == 0);
    CHECK(fs::store_warp_exit(slot, 16, 16, 3, 2, 7, 900));
    CHECK(slot.packed == (3ULL << 32) + 16 && slot.start == 42);
    CHECK(slot.chain == 2 && slot.busy_threads == 7 && slot.latency == 900);
    // Two independent warps can report an identical longest chain.
    CHECK(fs::auto_serial_match(7, 8, 32, 32, 20, 20, 640));
    CHECK(!fs::auto_serial_match(7, 8, 64, 32, 20, 20, 640));
    CHECK(!fs::auto_serial_match(7, 8, 32, 16, 20, 20, 320));
    CHECK(!fs::auto_serial_match(7, 8, 32, 32, 20, 20, 672));
    CHECK(fs::serial_match(7, 8, 32, 20, 20));
    CHECK(!fs::serial_match(7, 9, 32, 20, 20));
    CHECK(!fs::serial_match(7, 8, 64, 20, 20));
    CHECK(!fs::serial_match(7, 8, 32, 20, 5));
    // A serialized memory stream already spent part of its service
    // interval in dispatch and instrumentation.
    CHECK(fs::serial_remaining_ns(100, 60, 1000, 1030) == 70);
    CHECK(fs::serial_remaining_ns(40, 90, 1000, 1100) == 0);
    CHECK(fs::serial_remaining_ns(40, 90, 0, 1100) == 90);
    refetch_scales_the_transfer_pages();
    wait_cap_comes_from_the_environment_value();
    settle_delay_overlaps_the_transfer_with_the_kernel();
    wave_sum_charges_only_waves_with_claims();
    resident_blocks_divide_the_waves();
    the_settle_wait_has_no_cap_by_default();
    epoch_is_never_zero_or_never();
    latency_bound_delay_is_chain_times_latency();
    bandwidth_bound_delay_is_one_sense_and_the_stream();
    stacks_split_the_pages();
    linked_pool_adds_link_transfer_and_round_trip();
    time_scale_multiplies_every_term();
    plan_covers_the_hull_and_marks_registered_pages();
    plan_counts_a_range_that_is_not_page_aligned();
    plan_refuses_what_settle_cannot_model();
    waves_follow_the_hardware_block_limit();
    waves_follow_the_shared_memory_limit();
    waves_follow_the_register_limit();
    slack_delay_is_stall_or_unhidden_transfer();
    consume_view_packs_service_and_pool_transfer();
    consume_cap_keeps_register_limited_occupancy();
    std::puts("fast_settle: all checks passed");
    return 0;
}