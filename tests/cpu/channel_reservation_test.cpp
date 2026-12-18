// CPU test of the FAST channel reservation without a retry loop.
//
// The channel serves requests one after another: a request may start no
// earlier than its arrival and no earlier than the end of every request
// reserved before it. The old code reached this with a compare-and-swap
// loop (tail = max(tail, arrival) + transfer), which thousands of warps
// retried against each other. reserve_channel uses one fetch_max (skipped
// when the tail is already past the arrival) and one fetch_add. Under any
// interleaving of its steps the slots must be disjoint, start at or after
// their arrival, and leave no gap that a serial schedule would not; run one
// at a time it must equal the compare-and-swap rule exactly.
#include "hbf_device.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
int failures = 0;
#define CHECK(x)                                                                  \
    do {                                                                          \
        if (!(x)) {                                                               \
            ++failures;                                                           \
            if (failures < 20)                                                    \
                std::fprintf(stderr, "channel reservation CHECK failed at line %d: %s\n", \
                             __LINE__, #x);                                       \
        }                                                                         \
    } while (false)

struct Tail {
    std::uint64_t value;
    std::uint64_t load() const { return value; }
    void fetch_max(std::uint64_t v) { value = std::max(value, v); }
    std::uint64_t fetch_add(std::uint64_t v) { const auto old = value; value += v; return old; }
};

// One thread's reservation split into its atomic steps so a scheduler can
// interleave them: step 0 load (and maybe max), step 1 add.
struct Thread {
    std::uint64_t arrival, transfer;
    int step{0};
    bool done{false};
    hbfsim::device::ChannelSlot slot{};
};
}  // namespace

int main()
{
    // Serial: equal to the compare-and-swap rule.
    {
        std::mt19937_64 random(5);
        std::uint64_t cas_tail = 0;
        Tail tail{0};
        std::uint64_t now = 1000;
        for (int i = 0; i < 100000; ++i) {
            now += random() % 3000;
            const std::uint64_t transfer = 1 + random() % 2000;
            const auto start = std::max(cas_tail, now);
            cas_tail = start + transfer;
            const auto slot = hbfsim::device::reserve_channel(tail, now, transfer);
            CHECK(slot.start == start && slot.end == cas_tail);
        }
    }
    // Interleaved: slots disjoint, start >= arrival, tail = last end.
    std::mt19937_64 random(11);
    for (int trial = 0; trial < 2000; ++trial) {
        Tail tail{random() % 5000};
        std::vector<Thread> threads(2 + random() % 40);
        std::uint64_t clock = 1000;
        for (auto& t : threads) {
            clock += random() % 50;
            t.arrival = clock;
            t.transfer = 1 + random() % 300;
        }
        // Each thread takes its arrival when it starts; threads start in
        // arrival order but their two steps interleave arbitrarily.
        std::size_t live = threads.size();
        while (live) {
            auto& t = threads[random() % threads.size()];
            if (t.done) continue;
            if (t.step == 0) {
                if (tail.load() < t.arrival) tail.fetch_max(t.arrival);
                t.step = 1;
            } else {
                const auto start = tail.fetch_add(t.transfer);
                t.slot = {start, start + t.transfer};
                t.done = true;
                --live;
            }
        }
        std::vector<hbfsim::device::ChannelSlot> slots;
        std::uint64_t last_end = 0;
        for (const auto& t : threads) {
            CHECK(t.slot.start >= t.arrival);
            CHECK(t.slot.end == t.slot.start + t.transfer);
            slots.push_back(t.slot);
            last_end = std::max(last_end, t.slot.end);
        }
        std::sort(slots.begin(), slots.end(),
                  [](auto a, auto b) { return a.start < b.start; });
        for (std::size_t i = 1; i < slots.size(); ++i) CHECK(slots[i].start >= slots[i - 1].end);
        CHECK(tail.value == last_end);
        // No idle time the channel did not have to take: every gap between
        // consecutive slots ends at some thread's arrival (the tail only jumps
        // forward to an arrival).
        for (std::size_t i = 1; i < slots.size(); ++i) {
            if (slots[i].start > slots[i - 1].end) {
                bool at_arrival = false;
                for (const auto& t : threads) at_arrival = at_arrival || t.arrival == slots[i].start;
                CHECK(at_arrival);
            }
        }
    }
    if (failures) {
        std::printf("{\"status\":\"FAIL\",\"failures\":%d}\n", failures);
        return 1;
    }
    std::puts("{\"status\":\"PASS\"}");
    return 0;
}
