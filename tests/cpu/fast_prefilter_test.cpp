// Host plan of the FAST-path pre-filter cells (include/hbfsim/fast_prefilter.hpp).
// A cell may let accesses skip the device helper only if every access that
// can land in it charges the same logical page of the same range; anything
// else must stay NEVER (always call the helper).
#include <hbfsim/fast_prefilter.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,     \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace fp = hbfsim::fast_prefilter;

namespace {

fp::RangeShape range(std::uint64_t base, std::uint64_t length,
                     std::uint64_t page_bytes, std::uint32_t mode = 1)
{
    return {.base = base, .length = length, .page_bytes = page_bytes, .mode = mode};
}

bool is_never(const fp::Plan& plan, std::uint64_t cell)
{
    for (const auto& interval : plan.never) {
        if (cell >= interval.first && cell < interval.last) return true;
    }
    return false;
}

}  // namespace

int main()
{
    // One aligned FAST range: every cell may skip once marked.
    {
        const std::vector<fp::RangeShape> ranges{range(0x10000, 64 * 1024, 4096)};
        const auto plan = fp::make_plan(ranges.data(), ranges.size());
        CHECK(plan.enabled);
        CHECK(plan.lo == 0x10000);
        CHECK(plan.shift == 12);
        CHECK(plan.cells == 16);
        CHECK(plan.never.empty());
        CHECK(fp::cell_of(plan.lo, plan.shift, 0x10000 + 5 * 4096 + 17) == 5);
    }
    // Two ranges with a gap: the hull spans both; gap cells are ordinary
    // (the helper decides whether an out-of-range lane may be skipped).
    {
        const std::vector<fp::RangeShape> ranges{range(0x100000, 8192, 4096),
                                                 range(0x200000, 4096, 4096)};
        const auto plan = fp::make_plan(ranges.data(), ranges.size());
        CHECK(plan.enabled);
        CHECK(plan.lo == 0x100000);
        CHECK(plan.cells == (0x201000 - 0x100000) / 4096);
        CHECK(plan.never.empty());
    }
    // The cell size is the smallest page; a larger page that is a multiple
    // of it and aligned keeps one logical page per cell.
    {
        const std::vector<fp::RangeShape> ranges{range(0x40000, 65536, 16384),
                                                 range(0x80000, 8192, 4096)};
        const auto plan = fp::make_plan(ranges.data(), ranges.size());
        CHECK(plan.enabled);
        CHECK(plan.shift == 12);
        CHECK(plan.never.empty());
    }
    // A range whose base is not on a cell boundary: its cells straddle two of
    // its pages, so all of them stay NEVER. The aligned range is unaffected.
    {
        const std::vector<fp::RangeShape> ranges{range(0x10000, 8192, 4096),
                                                 range(0x20100, 8192, 4096)};
        const auto plan = fp::make_plan(ranges.data(), ranges.size());
        CHECK(plan.enabled);
        CHECK(plan.lo == 0x10000);
        CHECK(!is_never(plan, 0) && !is_never(plan, 1));
        const auto first = fp::cell_of(plan.lo, plan.shift, 0x20100);
        const auto last = fp::cell_of(plan.lo, plan.shift, 0x20100 + 8192 - 1);
        for (auto cell = first; cell <= last; ++cell) CHECK(is_never(plan, cell));
        CHECK(plan.cells == last + 1);
    }
    // A length that ends inside a cell: that cell also holds unregistered
    // bytes, so a skip mark set by an out-of-range lane must not let an
    // in-range access through. It stays NEVER; the full cells do not.
    {
        const std::vector<fp::RangeShape> ranges{range(0x20000, 5000, 4096)};
        const auto plan = fp::make_plan(ranges.data(), ranges.size());
        CHECK(plan.enabled);
        CHECK(plan.cells == 2);
        CHECK(!is_never(plan, 0));
        CHECK(is_never(plan, 1));
    }
    // A capacity (mode 2) range is never pre-filtered.
    {
        const std::vector<fp::RangeShape> ranges{range(0x10000, 8192, 4096),
                                                 range(0x20000, 8192, 4096, 2)};
        const auto plan = fp::make_plan(ranges.data(), ranges.size());
        CHECK(plan.enabled);
        CHECK(!is_never(plan, 0));
        CHECK(is_never(plan, fp::cell_of(plan.lo, plan.shift, 0x20000)));
        CHECK(is_never(plan, fp::cell_of(plan.lo, plan.shift, 0x21000)));
    }
    // Nothing to pre-filter: no ranges, no FAST range, odd page sizes, or a
    // hull too large for the cell budget.
    {
        CHECK(!fp::make_plan(nullptr, 0).enabled);
        const std::vector<fp::RangeShape> capacity_only{range(0x10000, 8192, 4096, 2)};
        CHECK(!fp::make_plan(capacity_only.data(), capacity_only.size()).enabled);
        const std::vector<fp::RangeShape> odd{range(0x10000, 3 * 4096, 3 * 4096)};
        CHECK(!fp::make_plan(odd.data(), odd.size()).enabled);
        const std::vector<fp::RangeShape> far{range(0x10000, 4096, 4096),
                                              range(0x10000 + (1ULL << 40), 4096, 4096)};
        CHECK(!fp::make_plan(far.data(), far.size(), 1ULL << 20).enabled);
        CHECK(fp::make_plan(far.data(), far.size(), (1ULL << 28) + 2).enabled);
    }
    // NEVER intervals are merged and sorted.
    {
        const std::vector<fp::RangeShape> ranges{range(0x10000, 4096, 4096, 2),
                                                 range(0x11000, 4096, 4096, 2)};
        const std::vector<fp::RangeShape> with_fast{ranges[0], ranges[1],
                                                    range(0x12000, 4096, 4096)};
        const auto plan = fp::make_plan(with_fast.data(), with_fast.size());
        CHECK(plan.enabled);
        CHECK(plan.never.size() == 1);
        CHECK(plan.never[0].first == 0 && plan.never[0].last == 2);
    }
    // Helper mark rule: only a lane whose outcome is fixed for the rest of
    // the launch may let later accesses of its cell skip the call.
    {
        using fp::LaneOutcome;
        CHECK(fp::mark_allowed(false, false, LaneOutcome::FilteredReady));
        CHECK(fp::mark_allowed(false, false, LaneOutcome::OutOfRange));
        CHECK(!fp::mark_allowed(true, false, LaneOutcome::FilteredReady));
        CHECK(!fp::mark_allowed(true, false, LaneOutcome::OutOfRange));
        CHECK(!fp::mark_allowed(false, true, LaneOutcome::FilteredReady));
        CHECK(!fp::mark_allowed(false, true, LaneOutcome::OutOfRange));
        CHECK(!fp::mark_allowed(false, false, LaneOutcome::Other));
    }
    // Descriptor layout the PTX pass addresses by offset.
    static_assert(sizeof(fp::Descriptor) == fp::kDescriptorBytes);
    static_assert(offsetof(fp::Descriptor, oob_epoch) == fp::kOobEpochOffset);
    static_assert(offsetof(fp::Descriptor, lo) == fp::kLoOffset);
    static_assert(offsetof(fp::Descriptor, cells) == fp::kCellsOffset);
    static_assert(offsetof(fp::Descriptor, shift) == fp::kShiftOffset);
    std::puts("fast_prefilter_test: PASS");
    return 0;
}
