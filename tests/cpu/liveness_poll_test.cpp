// CPU test of the FAST-path wait schedule (D4 of the device-helper fix):
// the wait reads only the GPU clock and polls the host liveness flags at most
// once per kLivenessPollIntervalNs, never during a wait shorter than one
// interval, and never more than about one interval plus one nap apart (naps are
// capped at kWaitLivenessNapCapNs).
//
// Waits of modeled HBF latencies up to milliseconds must read no host memory:
// on an RTX PRO 6000 the host reads of thousands of waiting warps lengthened
// 200 us waits about threefold (access-cost K1, 4,096 warps, a3 profile with
// a 200 us read latency: nominal - zero_injected 8.4 ms for a modeled chain of
// 0.8 ms; 1.0 ms with the polls removed).
#include "hbf_device.cuh"

#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace {
int failures = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) {                                                           \
            ++failures;                                                       \
            std::fprintf(stderr, "liveness poll CHECK failed at line %d: %s\n", \
                         __LINE__, #x);                                       \
        }                                                                     \
    } while (false)

using hbfsim::device::kLivenessPollIntervalNs;

struct Result {
    unsigned polls;
    std::uint64_t first_poll_offset;
    std::uint64_t largest_gap;
};

// The wait loop of the helper, with a clock that advances by each nap plus
// spin_cost per iteration.
Result simulate(std::uint64_t begin, std::uint64_t length, std::uint64_t spin_cost)
{
    const std::uint32_t cap = hbfsim::device::kWaitLivenessNapCapNs;
    const auto target = begin + length;
    std::uint64_t next = begin + kLivenessPollIntervalNs;
    std::uint64_t now = begin, last = begin;
    Result r{0, 0, 0};
    while (now < target) {
        if (hbfsim::device::liveness_poll_due(now, next)) {
            if (r.polls == 0) r.first_poll_offset = now - begin;
            r.largest_gap = now - last > r.largest_gap ? now - last : r.largest_gap;
            last = now;
            ++r.polls;
        }
        now += hbfsim::device::wait_sleep_ns(now, target, cap, 64) + spin_cost;
    }
    return r;
}
}  // namespace

int main()
{
    // Shorter than one interval: no host read at all. This includes modeled
    // waits of a few milliseconds (HBF read latency, queueing on a pool).
    CHECK(kLivenessPollIntervalNs >= 10'000'000);
    for (std::uint64_t length : {1ULL, 500ULL, 10'000ULL, 99'000ULL, 200'000ULL,
                                 2'000'000ULL, 9'900'000ULL}) {
        CHECK(simulate(1'000'000, length, 20).polls == 0);
    }
    // A nap never exceeds the PTX ISA's ~1 ms nanosleep ceiling.
    CHECK(hbfsim::device::kWaitLivenessNapCapNs <= 1'000'000);
    // Long waits: at most one poll per interval, first one an interval in.
    for (std::uint64_t length : {kLivenessPollIntervalNs, 3 * kLivenessPollIntervalNs,
                                 10 * kLivenessPollIntervalNs}) {
        for (std::uint64_t spin : {1ULL, 20ULL, 300ULL}) {
            const auto r = simulate(5'000'000, length, spin);
            CHECK(r.polls <= length / kLivenessPollIntervalNs + 1);
            if (length >= 2 * kLivenessPollIntervalNs) {
                CHECK(r.polls >= length / (2 * kLivenessPollIntervalNs + spin) );
                CHECK(r.first_poll_offset >= kLivenessPollIntervalNs);
                CHECK(r.first_poll_offset <=
                      kLivenessPollIntervalNs + hbfsim::device::kWaitLivenessNapCapNs + spin);
                CHECK(r.largest_gap <=
                      kLivenessPollIntervalNs + hbfsim::device::kWaitLivenessNapCapNs + spin);
            }
        }
    }
    // No wrap at the end of the clock.
    std::uint64_t next = UINT64_MAX - 10;
    CHECK(hbfsim::device::liveness_poll_due(UINT64_MAX - 5, next));
    CHECK(next == UINT64_MAX);
    if (failures) {
        std::printf("{\"status\":\"FAIL\",\"failures\":%d}\n", failures);
        return 1;
    }
    std::puts("{\"status\":\"PASS\"}");
    return 0;
}