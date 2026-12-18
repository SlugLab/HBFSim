// Default derating policy: level 0 never moves an arrival; a level above 0
// spaces consecutive admitted arrivals by the gap of that level.
#include <hbfsim/eq3_thermal/derating.hpp>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

using hbfsim::eq3_thermal::MinimumGapDerating;

namespace {
void require(bool ok, const char* what)
{
    if (!ok) {
        std::fprintf(stderr, "derating test failed: %s\n", what);
        std::exit(1);
    }
}
}  // namespace

int main()
{
    {
        MinimumGapDerating policy({0, 100, 1000, 10000});
        require(policy.arrival_ns(50, 0) == 50, "level 0 keeps arrival");
        require(policy.arrival_ns(10, 0) == 10, "level 0 keeps out-of-order arrival");
        require(policy.arrival_ns(0, 1) == 0, "first throttled arrival is not delayed");
        require(policy.arrival_ns(0, 1) == 100, "second arrival waits one light gap");
        require(policy.arrival_ns(150, 1) == 200, "arrival before the slot waits");
        require(policy.arrival_ns(5000, 2) == 5000, "arrival after the slot is kept");
        require(policy.arrival_ns(5000, 2) == 6000, "severe gap applies");
        require(policy.arrival_ns(0, 7) == 7000, "levels above 3 use the shutdown gap");
        require(policy.arrival_ns(0, 7) == 17000, "shutdown gap applies");
        require(policy.arrival_ns(3, 0) == 3, "level 0 after throttling keeps arrival");
    }
    bool rejected = false;
    try {
        MinimumGapDerating bad({1, 2, 3, 4});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "a non-zero level-0 gap is rejected");
    rejected = false;
    try {
        MinimumGapDerating policy({0, 10, 10, 10});
        (void)policy.arrival_ns(std::numeric_limits<std::uint64_t>::max() - 5, 1);
    } catch (const std::overflow_error&) {
        rejected = true;
    }
    require(rejected, "arrival overflow is reported");
    std::printf("derating PASS\n");
    return 0;
}
