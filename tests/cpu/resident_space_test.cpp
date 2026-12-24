// Resident capacity space bookkeeping (include/hbfsim/resident_space.hpp).
#include <hbfsim/resident_space.hpp>

#include <cstdio>
#include <cstdlib>
#include <list>
#include <random>
#include <set>

#define CHECK(condition)                                                                   \
    do {                                                                                   \
        if (!(condition)) {                                                                \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #condition);   \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (false)

namespace rs = hbfsim::resident_space;
using Chunks = std::vector<std::uint32_t>;

int main()
{
    // Spans to chunks: overlapping spans merge, bad spans are refused.
    {
        const rs::Span spans[] = {{4096, 4096}, {0, 10}, {5000, 8192}};
        CHECK(rs::chunks_of(spans, 3, 1 << 20, 4096) == Chunks({0, 1, 2, 3}));
        const rs::Span outside[] = {{(1 << 20) - 1, 2}};
        CHECK(!rs::chunks_of(outside, 1, 1 << 20, 4096));
        const rs::Span empty[] = {{0, 0}};
        CHECK(!rs::chunks_of(empty, 1, 1 << 20, 4096));
    }
    // Hits, fills and the least recently requested victim.
    {
        rs::ChunkTable t(10, 3);
        auto p = t.request({1, 2});
        CHECK(p.ok && p.hits == 0 && p.fills.size() == 2);
        CHECK(p.fills[0].victim == rs::kNone && p.fills[0].frame != p.fills[1].frame);
        p = t.request({1});
        CHECK(p.ok && p.hits == 1 && p.fills.empty());
        p = t.request({3});
        CHECK(p.fills.size() == 1 && p.fills[0].victim == rs::kNone && t.resident() == 3);
        // 2 is older than 1. A request never evicts its own chunks.
        p = t.request({1, 4});
        CHECK(p.hits == 1 && p.fills.size() == 1 && p.fills[0].victim == 2);
        CHECK(t.frame_of(2) == rs::kNone && t.frame_of(4) == p.fills[0].frame);
        // Larger than the pool: refused, nothing changes.
        p = t.request({5, 6, 7, 8});
        CHECK(!p.ok && p.fills.empty() && t.frame_of(1) != rs::kNone && t.resident() == 3);
        p = t.request({10});
        CHECK(!p.ok);
        // A dropped chunk's frame is taken first.
        const auto frame = t.frame_of(4);
        t.drop(4);
        CHECK(t.resident() == 2);
        p = t.request({9});
        CHECK(p.fills[0].frame == frame && p.fills[0].victim == rs::kNone);
    }
    // Against a plain list model.
    {
        std::mt19937 random(7);
        rs::ChunkTable t(64, 16);
        std::list<std::uint32_t> model;  // front = oldest
        for (int step = 0; step < 4000; ++step) {
            std::set<std::uint32_t> want;
            const auto n = 1 + random() % 16;
            while (want.size() < n) want.insert(random() % 64);
            const Chunks chunks(want.begin(), want.end());
            std::uint64_t hits = 0;
            for (const auto c : chunks) {
                for (auto i = model.begin(); i != model.end(); ++i) {
                    if (*i == c) {
                        model.erase(i);
                        model.push_back(c);
                        ++hits;
                        break;
                    }
                }
            }
            const auto plan = t.request(chunks);
            CHECK(plan.ok && plan.hits == hits && plan.fills.size() == n - hits);
            for (const auto& f : plan.fills) {
                if (model.size() == 16) {
                    CHECK(f.victim == model.front() && !want.contains(f.victim));
                    model.pop_front();
                } else {
                    CHECK(f.victim == rs::kNone);
                }
                model.push_back(f.chunk);
            }
            std::set<std::uint32_t> frames;
            for (const auto c : model) frames.insert(t.frame_of(c));
            CHECK(frames.size() == model.size() && t.resident() == model.size());
        }
    }
    std::puts("resident space bookkeeping: ok");
    return 0;
}
