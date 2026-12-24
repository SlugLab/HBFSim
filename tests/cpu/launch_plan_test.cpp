// The pieces of a remembered launch decision (src/cuda_runtime/launch_plan.hpp)
// and the environment watch, without a driver.
#include "hbfsim/environment_watch.hpp"
#include "launch_plan.hpp"

#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* expression, int line)
{
    if (!condition) {
        std::cerr << "launch_plan CHECK failed at line " << line << ": "
                  << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

using hbfsim::RangePolicy;

void range_index_matches_the_list()
{
    std::mt19937_64 random(7);
    CHECK(hbfsim::launch_plan::RangeIndex().policy(0) == RangePolicy::None);
    for (int round = 0; round < 200; ++round) {
        std::vector<hbfsim::RegisteredRange> ranges;
        for (std::uint64_t count = random() % 9; count > 0; --count) {
            const std::uintptr_t begin = random() % 64;
            ranges.push_back({begin, begin + 1 + random() % 16,
                              static_cast<RangePolicy>(1 + random() % 3)});
        }
        const hbfsim::launch_plan::RangeIndex index(ranges);
        CHECK(index.empty() == ranges.empty());
        for (std::uintptr_t address = 0; address < 96; ++address) {
            auto expected = RangePolicy::None;
            for (const auto& range : ranges)
                if (address >= range.begin && address < range.end)
                    expected = hbfsim::stricter_range_policy(expected, range.policy);
            if (index.policy(address) != expected) {
                CHECK(index.policy(address) == expected);
                return;
            }
        }
        CHECK(index.policy(UINTPTR_MAX) == RangePolicy::None);
    }
}

void plan_reuses_only_the_same_combination()
{
    hbfsim::launch_plan::Plan plan;
    hbfsim::KernelLaunch launch{.module_id = "ptx:a", .kernel = "k"};
    launch.parameters.push_back({.index = 0, .offset = 0, .width = 8, .slots = {{0, 100}}});
    launch.parameters.push_back({.index = 1, .offset = 8, .width = 4});
    launch.parameters.push_back({.index = 2, .offset = 16, .width = 24,
                                 .opaque_aggregate = true, .slots = {{8, 500}}});
    CHECK(!plan.usable());
    CHECK(plan.set_slots(launch));
    CHECK(plan.slots().size() == 2);
    const std::vector<hbfsim::RegisteredRange> ranges{{400, 600, RangePolicy::TimingBacked}};
    const hbfsim::launch_plan::RangeIndex index(ranges);
    std::uintptr_t first = 100, second = 500;
    const auto read = [&](const hbfsim::launch_plan::PointerSlot& slot, std::uintptr_t& value) {
        value = slot.parameter == 0 ? first : second;
        return true;
    };
    std::uintptr_t values[hbfsim::launch_plan::Plan::kMaximumSlots];
    std::uint64_t signature = 0;
    CHECK(plan.signature(index, read, signature, values));
    CHECK(plan.find(signature, values) == nullptr);
    hbfsim::GateDecision decision{.allowed = true, .module_id = "ptx:a", .kernel = "k",
                                  .parameter_index = 2, .parameter_offset = 24,
                                  .address = 500,
                                  .range_policy = RangePolicy::TimingBacked, .modeled = true};
    auto denied = decision;
    denied.allowed = false;
    CHECK(!plan.remember(signature, values, denied));
    auto foreign = decision;
    foreign.address = 501;  // no argument has this value
    CHECK(!plan.remember(signature, values, foreign));
    CHECK(plan.remember(signature, values, decision));
    second = 599;
    CHECK(plan.signature(index, read, signature, values));
    const auto* found = plan.find(signature, values);
    CHECK(found != nullptr);
    if (found != nullptr) {
        CHECK(found->decision.address == 599);
        CHECK(found->needs_binding);
        decision.address = 599;
        CHECK("{\"address\":599" + found->record.tail ==
              hbfsim::coverage_record_line(decision));
    }
    second = 600;
    CHECK(plan.signature(index, read, signature, values));
    CHECK(plan.find(signature, values) == nullptr);
    first = 400;
    second = 500;
    CHECK(plan.signature(index, read, signature, values));
    CHECK(plan.find(signature, values) == nullptr);

    hbfsim::KernelLaunch many{.kernel = "many"};
    for (std::size_t i = 0; i <= hbfsim::launch_plan::Plan::kMaximumSlots; ++i)
        many.parameters.push_back({.index = i, .offset = 8 * i, .width = 8, .slots = {{0, 1}}});
    CHECK(!plan.set_slots(many));
    CHECK(!plan.usable());
}

void environment_changes_are_noticed()
{
    ::unsetenv("HBFSIM_WATCH_A");
    ::unsetenv("HBFSIM_WATCH_B");
    ::setenv("HBFSIM_WATCH_OTHER", "1", 1);
    hbfsim::EnvironmentWatch<2> watch{
        std::array<const char*, 2>{"HBFSIM_WATCH_A", "HBFSIM_WATCH_B"}};
    const auto value = [&](std::size_t index) {
        const char* text = watch.value(index);
        return std::string(text == nullptr ? "(unset)" : text);
    };
    CHECK(watch.changed());
    CHECK(!watch.changed());
    CHECK(value(0) == "(unset)");
    ::setenv("HBFSIM_WATCH_A", "one", 1);
    CHECK(watch.changed() && value(0) == "one" && value(1) == "(unset)");
    CHECK(!watch.changed());
    ::setenv("HBFSIM_WATCH_A", "two", 1);
    CHECK(watch.changed() && value(0) == "two");
    // Removing another variable and adding a watched one in its place.
    ::unsetenv("HBFSIM_WATCH_OTHER");
    ::setenv("HBFSIM_WATCH_B", "new", 1);
    CHECK(watch.changed() && value(0) == "two" && value(1) == "new");
    ::unsetenv("HBFSIM_WATCH_B");
    CHECK(watch.changed() && value(1) == "(unset)");
    ::setenv("HBFSIM_WATCH_B", "", 1);
    CHECK(watch.changed() && value(1).empty());
    ::unsetenv("HBFSIM_WATCH_A");
    CHECK(watch.changed() && value(0) == "(unset)" && value(1).empty());
    CHECK(!watch.changed());
}

}  // namespace

int main()
{
    range_index_matches_the_list();
    plan_reuses_only_the_same_combination();
    environment_changes_are_noticed();
    if (failures != 0) return 1;
    std::cout << "launch_plan: all checks passed\n";
    return 0;
}
