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
    // Four first touches in sequence by one warp, four pages in all.
    CHECK(fs::settle_delay_ns(d, 4, 4) == 80'000);
    // One page.
    CHECK(fs::settle_delay_ns(d, 1, 1) == 20'000);
    CHECK(fs::settle_delay_ns(d, 0, 0) == 0);
}

void bandwidth_bound_delay_is_pages_times_transfer()
{
    const auto d = described(a3_table(), 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    // ceil(4096 B * 1e9 / 1.536e12 B/s) = 3 ns per page, the same rounding
    // as the device pool path (arch::stack_transfer_ns).
    CHECK(d.stack_transfer_ns == 3);
    CHECK(fs::settle_delay_ns(d, 16'384, 1) == 49'152);
    CHECK(fs::settle_delay_ns(d, 16'384, 4) == 80'000);
}

void stacks_split_the_pages()
{
    auto table = a3_table();
    table.pools[0].stacks = 4;
    const auto d = described(table, 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    // Per stack: ceil(4096 * 4 * 1e9 / 1.536e12) = 11 ns; 16,385 pages over
    // 4 stacks: the fullest stack holds 4,097.
    CHECK(d.stack_transfer_ns == 11);
    CHECK(fs::settle_delay_ns(d, 16'385, 1) == 4'097ULL * 11);
}

void linked_pool_adds_link_transfer_and_round_trip()
{
    auto table = a3_table();
    table.pools[0].flags |= hbfsim::arch::kPoolHasLink;
    table.pools[0].link_rtt_ns = 1'000;
    table.pools[0].link_bandwidth_bytes_per_s = 64'000'000'000ULL;  // 64 ns/page
    const auto d = described(table, 1, {{kBase, 64ULL << 20, 1, 4096, 0}});
    // One page: max(20 us, 3 ns) + 64 ns + 1 us, as arch::pool_service.
    CHECK(fs::settle_delay_ns(d, 1, 1) == 21'064);
    // Link-bound: 16,384 x 64 ns + 1 us.
    CHECK(fs::settle_delay_ns(d, 16'384, 1) == 16'384ULL * 64 + 1'000);
}

void time_scale_multiplies_every_term()
{
    const auto d = described(a3_table(), 3, {{kBase, 64ULL << 20, 1, 4096, 0}});
    CHECK(fs::settle_delay_ns(d, 4, 4) == 240'000);
    CHECK(fs::settle_delay_ns(d, 16'384, 1) == 3ULL * 49'152);
    // fast_modeled_ns keeps the unscaled service time per page.
    CHECK(d.unscaled_page_service_ns == 20'000);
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
    {   // HBM cache in front of the pool
        auto table = a3_table();
        table.flags |= hbfsim::arch::kTableCacheEnabled;
        const std::vector<fs::RangeSpan> r = {good};
        CHECK(!fs::plan_page_states(r.data(), r.size(), table, fs::kMaxStatePages).ok);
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

}  // namespace

int main()
{
    epoch_is_never_zero_or_never();
    latency_bound_delay_is_chain_times_latency();
    bandwidth_bound_delay_is_pages_times_transfer();
    stacks_split_the_pages();
    linked_pool_adds_link_transfer_and_round_trip();
    time_scale_multiplies_every_term();
    plan_covers_the_hull_and_marks_registered_pages();
    plan_counts_a_range_that_is_not_page_aligned();
    plan_refuses_what_settle_cannot_model();
    waves_follow_the_hardware_block_limit();
    waves_follow_the_shared_memory_limit();
    waves_follow_the_register_limit();
    std::puts("fast_settle: all checks passed");
    return 0;
}