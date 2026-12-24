// The detailed HBF geometry (configs/profiles/arch/a3-flash.json, documented in
// docs/reference/flash-geometry.md): 16 host channels, 512 banks per channel,
// 20 us array reads, 4 KiB pages, two page buffers per bank.
#include <hbfsim/mqsim_online.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace {
using hbfsim::HbfRequest;
constexpr std::uint64_t kPage = 4096;

HbfRequest read(std::uint64_t id, std::uint64_t page, std::uint64_t arrival)
{
    HbfRequest r{};
    r.request_id = r.sequence = id;
    r.arrival_ns = arrival;
    r.logical_address = page * kPage;
    r.bytes = kPage;
    r.range_id = 1;
    r.page_generation = 1;
    return r;
}

// Completion time of each request, in submission order.
std::vector<std::uint64_t> run(const hbfsim::Profile& p,
                               const std::vector<std::pair<std::uint64_t, std::uint64_t>>& reads,
                               std::uint64_t* hits = nullptr)
{
    hbfsim::MqsimOnlineEngine engine(p);
    std::vector<std::uint64_t> done(reads.size());
    std::uint64_t id = 0;
    for (const auto& [page, arrival] : reads) engine.submit(read(++id, page, arrival));
    while (engine.pending() != 0) {
        const auto c = engine.run_next_completion();
        if (!c) break;
        done[c->request_id - 1] = c->modeled_completion_ns;
    }
    if (hits) *hits = engine.page_buffer_hits();
    return done;
}
#define CHECK(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); return 1; } } while (0)
}  // namespace

int main()
{
    const auto p = hbfsim::load_profile("configs/profiles/arch/a3-flash.json");
    const std::uint64_t banks = std::uint64_t{p.channels} * p.chips_per_channel;
    CHECK(banks == 8192);

    // One read: array sense plus one page on the channel.
    const auto one = run(p, {{5, 0}});
    CHECK(one[0] >= 20'000 && one[0] <= 20'100);
    // Two banks of one channel sense in parallel; two pages of one bank do not.
    const auto two = run(p, {{0, 0}, {16, 0}, {0 + banks, 0}});
    CHECK(two[1] <= 20'200);
    CHECK(two[2] >= 40'000 && two[2] <= 40'300);

    // Sequential 4 KiB pages at t = 0 stream at the interface bandwidth.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> stream;
    for (std::uint64_t i = 0; i < 8 * banks; ++i) stream.push_back({i, 0});
    const auto end = run(p, stream);
    const auto last = *std::max_element(end.begin(), end.end());
    const double tbps = 8.0 * banks * kPage / static_cast<double>(last - 20'000) / 1000.0;
    std::printf("single read %llu ns, stream %.3f TB/s\n",
                static_cast<unsigned long long>(one[0]), tbps);
    CHECK(tbps > 1.45 && tbps < 1.60);

    // Page buffers: a repeated read of a page shares the array read while it
    // runs and is free afterwards; the third page of a bank evicts the first.
    std::uint64_t hits = 0;
    const auto again = run(p, {{3, 0}, {3, 1'000}, {3, 30'000}, {3 + banks, 31'000},
                               {3 + 2 * banks, 60'000}, {3, 90'000}}, &hits);
    CHECK(again[1] == again[0] && again[2] == 30'000 && again[5] >= 110'000);
    CHECK(hits == 2);
    // As the daemon runs: rounds of requests, eight per page, each round
    // drained before the next arrives.
    {
        hbfsim::MqsimOnlineEngine engine(p);
        std::uint64_t done = 0;
        for (std::uint64_t i = 0, id2 = 0; i < 6; ++i) {
            const auto now = engine.current_time_ns() + 1;
            for (std::uint64_t k = 0; k < 4096; ++k) engine.submit(read(++id2, i * 3 * banks + k / 8 * 7, now + k % 8));
            while (engine.pending() != 0) {
                if (!engine.run_next_completion()) break;
                ++done;
            }
        }
        CHECK(done == 6 * 4096 && engine.page_buffer_hits() == 6 * 4096 * 7 / 8);
    }
    auto plain = p;
    plain.page_buffers_per_bank = 0;
    const auto repeat = run(plain, {{3, 0}, {3, 1'000}});
    CHECK(repeat[1] >= 40'000);
    return 0;
}
