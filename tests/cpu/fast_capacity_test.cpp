// FAST capacity (include/hbfsim/fast_capacity.hpp): capacity ranges inside
// the FAST settle mode. CPU checks of the plan, the capacity hull, the page
// mapping, the miss mailbox protocol and the active-reader reclaim rule.
#include <hbfsim/fast_capacity.hpp>
#include <hbfsim/fast_settle.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,    \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace fc = hbfsim::fast_capacity;
namespace fs = hbfsim::fast_settle;
namespace arch = hbfsim::arch;

namespace {

constexpr std::uint64_t kPage = 4096;

arch::ArchPoolTable table(std::uint32_t pool_flags = 0, std::uint32_t table_flags = 0)
{
    arch::ArchPoolTable t{};
    t.magic = arch::kTableMagic;
    t.version = arch::kTableVersion;
    t.table_bytes = sizeof(t);
    t.pool_count = 1;
    t.flags = arch::kTableFilterEnabled | table_flags;
    t.pools[0].read_latency_ns = 1000;
    t.pools[0].program_latency_ns = 1000;
    t.pools[0].bandwidth_bytes_per_s = 1'000'000'000ULL;
    t.pools[0].stacks = 1;
    t.pools[0].page_bytes = kPage;
    t.pools[0].kind = static_cast<std::uint32_t>(arch::PoolKind::Hbf);
    t.pools[0].flags = arch::kPoolPresent | pool_flags;
    return t;
}

void plan_cases()
{
    const auto t = table();
    const fs::RangeSpan capacity{0x7f0000000000ULL, 16 * kPage, 2, kPage, 0};
    // Without the capacity path the settle plan still refuses a capacity range.
    auto plan = fs::plan_page_states(&capacity, 1, t, fs::kMaxStatePages);
    CHECK(!plan.ok);
    CHECK(std::string(plan.reason) == "range_mode_not_fast");
    // With it, a capacity range is planned like a timing range.
    plan = fs::plan_page_states(&capacity, 1, t, fs::kMaxStatePages, true);
    CHECK(plan.ok);
    CHECK(plan.pages == 16);
    CHECK(plan.begin == capacity.base);
    CHECK(plan.registered.size() == 1);
    CHECK(plan.registered[0].first == 0 && plan.registered[0].second == 16);
    // Timing and capacity ranges together share one hull.
    const fs::RangeSpan mixed[] = {{0x7f0000000000ULL, 4 * kPage, 1, kPage, 0},
                                   {0x7f0000010000ULL, 8 * kPage, 2, kPage, 0}};
    plan = fs::plan_page_states(mixed, 2, t, fs::kMaxStatePages, true);
    CHECK(plan.ok);
    CHECK(plan.pages == 0x10 + 8);
    // A mode other than timing or capacity is refused either way.
    const fs::RangeSpan other{0x7f0000000000ULL, kPage, 3, kPage, 0};
    CHECK(!fs::plan_page_states(&other, 1, t, fs::kMaxStatePages, true).ok);
    // A pool behind the HBM cache or an interleaved pool is not modeled for
    // capacity ranges: refused with a reason (settle kernels then trap).
    const auto cached = table(arch::kPoolHbmCached, arch::kTableCacheEnabled);
    plan = fs::plan_page_states(&capacity, 1, cached, fs::kMaxStatePages, true);
    CHECK(!plan.ok);
    CHECK(std::string(plan.reason) == "capacity_on_cached_pool");
    // The same pool with only timing ranges stays accepted.
    const fs::RangeSpan timing{0x7f0000000000ULL, 4 * kPage, 1, kPage, 0};
    CHECK(fs::plan_page_states(&timing, 1, cached, fs::kMaxStatePages, true).ok);
    const auto striped = table(arch::kPoolInterleaved);
    plan = fs::plan_page_states(&capacity, 1, striped, fs::kMaxStatePages, true);
    CHECK(!plan.ok);
    CHECK(std::string(plan.reason) == "capacity_on_interleaved_pool");
}

void hull_cases()
{
    // Capacity hull: the capacity ranges only, page aligned.
    const std::vector<fc::Range> ranges{{0x7f0000100000ULL, 3 * kPage, 5 * kPage, 7},
                                        {0x7f0000108000ULL, 2 * kPage, 64 * kPage, 9}};
    const auto hull = fc::plan_hull(ranges, kPage);
    CHECK(hull.ok);
    CHECK(hull.begin == 0x7f0000100000ULL);
    CHECK(hull.pages == 10);
    CHECK(hull.shift == 12);
    // Hull page -> global logical page (range file offset + page offset).
    CHECK(fc::logical_page_of(ranges, hull, 0) == std::optional<std::uint64_t>{5});
    CHECK(fc::logical_page_of(ranges, hull, 2) == std::optional<std::uint64_t>{7});
    CHECK(!fc::logical_page_of(ranges, hull, 3).has_value());  // hole
    CHECK(fc::logical_page_of(ranges, hull, 8) == std::optional<std::uint64_t>{64});
    CHECK(fc::logical_page_of(ranges, hull, 9) == std::optional<std::uint64_t>{65});
    CHECK(!fc::logical_page_of(ranges, hull, 10).has_value());  // past the end
    // And back.
    CHECK(fc::hull_page_of(ranges, hull, 7) == std::optional<std::uint64_t>{2});
    CHECK(fc::hull_page_of(ranges, hull, 65) == std::optional<std::uint64_t>{9});
    CHECK(fc::hull_page_of(ranges, hull, 6) == std::optional<std::uint64_t>{1});
    CHECK(!fc::hull_page_of(ranges, hull, 100).has_value());
    // No capacity ranges: an empty hull.
    CHECK(!fc::plan_hull({}, kPage).ok);
    // A page size that is not a power of two is refused.
    CHECK(!fc::plan_hull(ranges, 3000).ok);
    // A range whose base is not page aligned is refused (the frame offset
    // of a byte must equal its offset in the logical page).
    const std::vector<fc::Range> odd{{0x7f0000100010ULL, kPage, 0, 1}};
    CHECK(!fc::plan_hull(odd, kPage).ok);
}

void route_cases()
{
    // hbfsim_map_file's path for a capacity range (fast_capacity::map_route).
    using R = fc::MapRoute;
    const fc::MapInputs fast{.fast_model = true, .declared = true, .settle = true, .cache = false,
                             .interleaved = false, .read_only = true, .programs = false};
    CHECK(fc::map_route(fast).route == R::Fast);
    // Not a FAST settle run with HBFSIM_CAPACITY=1: the reference path.
    auto in = fast;
    in.fast_model = false;
    CHECK(fc::map_route(in).route == R::Reference);
    in = fast;
    in.declared = false;
    CHECK(fc::map_route(in).route == R::Reference);
    // The pass took the helper (HBFSIM_FAST_IMPL=helper, or its automatic
    // fallback for a cached or interleaved pool or program obligations): the
    // reference path serves the range, read-write included.
    in = fast;
    in.settle = false;
    in.read_only = false;
    in.programs = true;
    CHECK(fc::map_route(in).route == R::Reference);
    // Settle modules that cannot read the range: refused at map time.
    in = fast;
    in.read_only = false;
    CHECK(fc::map_route(in).route == R::Refuse);
    CHECK(std::string(fc::map_route(in).reason) == "capacity_read_write");
    CHECK(!std::string(fc::map_refusal_hint(fc::map_route(in).reason)).empty());
    in = fast;
    in.cache = true;
    CHECK(fc::map_route(in).route == R::Refuse);
    CHECK(std::string(fc::map_route(in).reason) == "capacity_on_cached_pool");
    in = fast;
    in.interleaved = true;
    CHECK(std::string(fc::map_route(in).reason) == "capacity_on_interleaved_pool");
    in = fast;
    in.programs = true;
    CHECK(fc::map_route(in).route == R::Refuse);
    CHECK(std::string(fc::map_route(in).reason) == "capacity_program_obligations");
    CHECK(!std::string(fc::map_refusal_hint("capacity_program_obligations")).empty());
    CHECK(!std::string(fc::map_refusal_hint("capacity_on_interleaved_pool")).empty());
}

void gap_cases()
{
    // A hull page between two capacity ranges keeps its address: its entry's
    // frame is the page itself (memory in the gap is read in place).
    const std::vector<fc::Range> ranges{{0x7f0000100000ULL, 3 * kPage, 5 * kPage, 7},
                                        {0x7f0000108000ULL, 2 * kPage, 64 * kPage, 9}};
    const auto hull = fc::plan_hull(ranges, kPage);
    CHECK(hull.ok);
    for (std::uint64_t page = 3; page < 8; ++page) {
        const auto entry = fc::gap_entry(ranges, hull, page);
        CHECK(entry.has_value());
        CHECK(fc::pte_valid(*entry));
        CHECK(fc::pte_frame(*entry) == hull.begin + page * kPage);
    }
    // Pages of a range, and pages past the hull, have no gap entry.
    CHECK(!fc::gap_entry(ranges, hull, 0).has_value());
    CHECK(!fc::gap_entry(ranges, hull, 2).has_value());
    CHECK(!fc::gap_entry(ranges, hull, 8).has_value());
    CHECK(!fc::gap_entry(ranges, hull, 10).has_value());
    CHECK(!fc::gap_entry(ranges, fc::Hull{}, 3).has_value());
}

void install_cases()
{
    // A host write of an entry after a resolve is valid only if the page was
    // not invalidated (its frame reused) since the resolve began.
    fc::InstallGuard guard;
    auto token = guard.begin(5);
    CHECK(guard.pending() == 1);
    CHECK(guard.finish(5, token));
    CHECK(guard.pending() == 0);
    // Invalidated in between: not valid (the caller resolves again).
    token = guard.begin(5);
    guard.invalidate(5);
    CHECK(!guard.finish(5, token));
    // An invalidation of another page does not matter, and one of a page
    // with no install in flight is not remembered.
    guard.invalidate(6);
    token = guard.begin(5);
    guard.invalidate(7);
    CHECK(guard.finish(5, token));
    CHECK(guard.pending() == 0);
    // Two installs of one page: the invalidation between their begins voids
    // only the first (the second resolve started after the reuse).
    const auto first = guard.begin(9);
    guard.invalidate(9);
    const auto second = guard.begin(9);
    CHECK(guard.pending() == 1);
    CHECK(!guard.finish(9, first));
    CHECK(guard.finish(9, second));
    CHECK(guard.pending() == 0);
    // finish() without begin(): not valid.
    CHECK(!guard.finish(11, 1));
}

void entry_cases()
{
    // Page-table entries: frame | valid; 0 = not resident.
    CHECK(fc::pte_entry(0x7f0000200000ULL) == (0x7f0000200000ULL | fc::kPteValid));
    CHECK(fc::pte_frame(fc::pte_entry(0x7f0000200000ULL)) == 0x7f0000200000ULL);
    CHECK(!fc::pte_valid(0));
    CHECK(fc::pte_valid(fc::pte_entry(4096)));
    CHECK(fc::capacity_declared("1"));
    CHECK(!fc::capacity_declared("0"));
    CHECK(!fc::capacity_declared(""));
    CHECK(!fc::capacity_declared(nullptr));
}

void mailbox_cases()
{
    // The miss mailbox: a ring of slots in host-mapped memory. A device
    // thread with ticket t waits until the slot's sequence is t (free),
    // posts (t + 1), the host completes (t + 2) and the thread releases the
    // slot for ticket t + n.
    constexpr std::uint64_t n = 4;
    std::vector<fc::MissSlot> slots(n);
    fc::init_mailbox(slots.data(), n);
    for (std::uint64_t i = 0; i < n; ++i) CHECK(slots[i].sequence == i);
    std::uint64_t cursor = 0;
    std::uint64_t page = 0;
    CHECK(!fc::host_take(slots.data(), n - 1, cursor, page));  // nothing posted
    // Device side (simulated): ticket 0 posts hull page 42.
    CHECK(fc::device_slot_free(slots[0].sequence, 0));
    slots[0].page = 42;
    slots[0].sequence = 1;
    CHECK(fc::host_take(slots.data(), n - 1, cursor, page));
    CHECK(page == 42);
    fc::host_complete(slots.data(), n - 1, cursor, fc::pte_entry(0x10000));
    CHECK(cursor == 1);
    CHECK(slots[0].sequence == 2);
    CHECK(slots[0].result == fc::pte_entry(0x10000));
    CHECK(fc::device_slot_done(slots[0].sequence, 0));
    slots[0].sequence = fc::device_release_value(0, n);
    CHECK(slots[0].sequence == n);
    // Ticket n reuses slot 0 only after the release.
    CHECK(fc::device_slot_free(slots[0].sequence, n));
    CHECK(!fc::device_slot_free(slots[1].sequence, n + 1));
}

void reader_cases()
{
    // The later reader has already retired, but the earlier one is live.
    // Their full grid numbers can coincide in the timing filter's epoch.
    constexpr std::uint64_t a = 13, b = a + 0xfffffffeULL;
    static_assert(fs::epoch_of(a) == fs::epoch_of(b));
    fc::Readers readers{};
    readers.active[a % fs::kLaunchSlots] = a + 1;
    CHECK(!fc::reclaim_allowed(b + 1, readers));
    CHECK(fc::reclaim_allowed(0, readers));  // untouched
    readers.active[a % fs::kLaunchSlots] = 0;
    readers.active[b % fs::kLaunchSlots] = b + 1;
    CHECK(fc::reclaim_allowed(a + 1, readers));  // unrelated older page
    CHECK(!fc::reclaim_allowed(b + 1, readers));
    readers.active[b % fs::kLaunchSlots] = 0;
    CHECK(fc::reclaim_allowed(b + 1, readers));
}

void layout_cases()
{
    // Offsets the emitted PTX reads (src/ptxpass_hbf/capacity_emit.cpp).
    // Version 1 modules read the span at byte 24 without checking magic.
    fc::CapacityArea header{};
    header.hull_span = 4096;
    std::uint64_t legacy_span = 0;
    std::memcpy(&legacy_span, reinterpret_cast<const char*>(&header) + 24, 8);
    CHECK(legacy_span == 0);
    CHECK(offsetof(fc::CapacityArea, page_shift) == fc::kShiftOffset);
    CHECK(offsetof(fc::CapacityArea, hull_begin) == fc::kHullOffset);
    CHECK(offsetof(fc::CapacityArea, hull_span) == fc::kHullOffset + 8);
    CHECK(offsetof(fc::CapacityArea, page_table) == fc::kTablesOffset);
    CHECK(offsetof(fc::CapacityArea, touch) == fc::kTablesOffset + 8);
    CHECK(offsetof(fc::CapacityArea, page_mask) == fc::kMaskOffset);
    CHECK(offsetof(fc::CapacityArea, mailbox) == fc::kMailboxOffset);
    CHECK(offsetof(fc::CapacityArea, mailbox_mask) == fc::kMailboxMaskOffset);
    CHECK(offsetof(fc::CapacityArea, timeout_ns) == fc::kTimeoutOffset);
    CHECK(offsetof(fc::CapacityArea, tail) == fc::kTailOffset);
    CHECK(offsetof(fc::CapacityArea, misses) == fc::kMissesOffset);
    CHECK(fc::kHullOffset % 16 == 0 && fc::kTablesOffset % 16 == 0);
    CHECK(sizeof(fc::MissSlot) == fc::kSlotBytes);
    // The settle area word that points at the capacity area.
    CHECK(fc::kSettleAreaWord == offsetof(fs::Area, totals) + offsetof(fs::Totals, capacity_area));
}

}  // namespace

int main()
{
    plan_cases();
    route_cases();
    hull_cases();
    gap_cases();
    install_cases();
    entry_cases();
    mailbox_cases();
    reader_cases();
    layout_cases();
    std::puts("fast_capacity: ok");
    return 0;
}