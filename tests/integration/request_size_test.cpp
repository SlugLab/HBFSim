// Profile key request_bytes: one read request moves 64 B to a page over the
// interface while the array still senses whole pages (docs/reference/flash-geometry.md).
#include <hbfsim/mqsim_online.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
constexpr std::uint64_t kPage = 4096;
struct Read {
    std::uint64_t address, arrival;
};

std::vector<std::uint64_t> run(const hbfsim::Profile& p, const std::vector<Read>& reads, std::uint32_t bytes,
                               std::uint64_t* hits = nullptr)
{
    hbfsim::MqsimOnlineEngine engine(p);
    std::vector<std::uint64_t> done(reads.size());
    std::uint64_t id = 0;
    for (const auto& r : reads) {
        hbfsim::HbfRequest q{};
        q.request_id = q.sequence = ++id;
        q.arrival_ns = r.arrival;
        q.logical_address = r.address;
        q.bytes = bytes;
        q.range_id = 1;
        q.page_generation = 1;
        engine.submit(q);
    }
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
    const auto base = hbfsim::load_profile("configs/profiles/arch/a3-flash.json");
    const std::uint64_t banks = std::uint64_t{base.channels} * base.chips_per_channel;
    for (const std::uint32_t bytes : {64U, 512U, 1024U, 4096U}) {
        auto p = base;
        p.request_bytes = bytes;
        hbfsim::validate_profile(p);
        const std::uint64_t units = kPage / bytes;
        // The array read does not depend on the size of the request.
        const auto one = run(p, {{5 * kPage, 0}}, bytes)[0];
        std::printf("%u B: one read %llu ns\n", bytes, static_cast<unsigned long long>(one));
        CHECK(one >= 20'000 && one <= 20'070);
        // All parts of a page: one array read, and together the bus time of the page.
        std::vector<Read> page;
        for (std::uint64_t i = 0; i < units; ++i) page.push_back({3 * kPage + i * bytes, 0});
        std::uint64_t hits = 0;
        const auto parts = run(p, page, bytes, &hits);
        const auto last = *std::max_element(parts.begin(), parts.end());
        CHECK(hits == units - 1);
        CHECK(last >= 20'060 && last <= 20'070);  // 21 ns of MQSim's command path, 42.7 ns of bus
        // A part of a page that is still in a buffer costs its transfer only.
        const auto later = run(p, {{3 * kPage, 0}, {3 * kPage + kPage - bytes, 30'000}}, bytes, &hits)[1];
        CHECK(hits == 1);
        CHECK(later > 30'000 && later <= 30'000 + 1 + bytes / 96);
        // The third page of a bank evicts the first: its next part needs the array again.
        CHECK(run(p, {{0, 0}, {banks * kPage, 30'000}, {2 * banks * kPage, 60'000}, {0, 90'000}}, bytes)[3] >= 110'000);
        // A sequential stream reaches the interface bandwidth with every size.
        std::vector<Read> stream;
        for (std::uint64_t i = 0; i < 2 * banks * units; ++i) stream.push_back({i * bytes, 0});
        const auto end = run(p, stream, bytes);
        const double tbps = 2.0 * banks * kPage / static_cast<double>(*std::max_element(end.begin(), end.end()) - 20'000) / 1000.0;
        std::printf("%u B: stream %.3f TB/s\n", bytes, tbps);
        CHECK(tbps > 1.45 && tbps < 1.60);
    }
    // advance_to and take_ready return what run_next_completion_until returns.
    {
        auto p = base;
        p.request_bytes = 64;
        std::vector<std::vector<std::uint64_t>> seen(2);
        for (int mode = 0; mode < 2; ++mode) {
            hbfsim::MqsimOnlineEngine engine(p);
            for (std::uint64_t i = 0; i < 20'000; ++i) {
                hbfsim::HbfRequest q{};
                q.request_id = q.sequence = i + 1;
                q.arrival_ns = i;
                q.logical_address = i * 64 * 7;
                q.bytes = 64;
                q.range_id = 1;
                engine.submit(q);
            }
            for (std::uint64_t now = 1'000; engine.pending() != 0 && now < 1'000'000; now += 1'000) {
                if (mode == 0) {
                    while (const auto c = engine.run_next_completion_until(now)) seen[0].push_back(c->modeled_completion_ns);
                } else {
                    engine.advance_to(now);
                    CHECK(engine.current_time_ns() == now);
                    while (const auto c = engine.take_ready()) {
                        CHECK(c->modeled_completion_ns <= now);
                        seen[1].push_back(c->modeled_completion_ns);
                    }
                }
            }
        }
        CHECK(seen[0].size() == 20'000 && seen[0] == seen[1]);
    }
    // Whole pages: the same completions as without the key, apart from the rounding of MQSim's bus.
    std::mt19937_64 random(7);
    std::vector<Read> scattered;
    for (std::uint64_t i = 0; i < 4000; ++i) scattered.push_back({random() % (1U << 24) * kPage, i * 10});
    auto whole = base;
    whole.request_bytes = 4096;
    const auto a = run(base, scattered, 4096), b = run(whole, scattered, 4096);
    // The bus serves them first come first served, MQSim picks among the waiting banks: a few transfers.
    std::uint64_t worst = 0, sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto d = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
        worst = std::max(worst, d);
        sum += d;
    }
    std::printf("whole pages: largest difference %llu ns, mean %.1f ns\n", static_cast<unsigned long long>(worst),
                static_cast<double>(sum) / static_cast<double>(a.size()));
    CHECK(worst <= 10 * 43 && sum <= 43 * a.size());
    for (const std::uint32_t bad : {32U, 96U, 8192U}) {
        auto p = base;
        p.request_bytes = bad;
        bool refused = false;
        try { hbfsim::validate_profile(p); } catch (const std::exception&) { refused = true; }
        CHECK(refused);
    }
    return 0;
}
