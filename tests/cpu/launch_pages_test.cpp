// One owner per page and launch, followers finish after it, full sets fall back.
#include <hbfsim/launch_pages.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace lp = hbfsim::launch_pages;

#define CHECK(x)                                                           \
    do {                                                                   \
        if (!(x)) {                                                        \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);   \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

struct Ops {
    std::uint64_t load(const std::uint64_t* p)
    {
        return std::atomic_ref<std::uint64_t>(*const_cast<std::uint64_t*>(p)).load(std::memory_order_acquire);
    }
    bool compare_exchange(std::uint64_t* p, std::uint64_t& expected, std::uint64_t desired)
    {
        return std::atomic_ref<std::uint64_t>(*p).compare_exchange_weak(expected, desired);
    }
};

int main()
{
    Ops ops;
    // One projection touches a subset of a 196,608-page weight range.
    // Also exercise overlapping page numbers in several ranges of one launch.
    {
        constexpr auto n = lp::kDefaultSets;
        std::vector<lp::Entry> slots(n * lp::kWays);
        lp::Table full{lp::kMagic, reinterpret_cast<std::uintptr_t>(slots.data()), n, {}};
        for (unsigned range = 0; range < lp::kWays; ++range) {
            for (std::uint64_t page = 0; page < 196608; ++page) {
                const auto key = lp::tag(11, range, page + 90001);
                CHECK(lp::claim(ops, full, key).role == lp::Role::Owner);
                CHECK(lp::claim(ops, full, key).role == lp::Role::Follower);
            }
        }
    }

    constexpr std::uint64_t sets = 1024;
    std::vector<lp::Entry> entries(sets * lp::kWays);
    lp::Table table{lp::kMagic, reinterpret_cast<std::uintptr_t>(entries.data()), sets, {}};

    CHECK(lp::tag(1, 1, 1ULL << 28) == 0 && lp::tag(1, 1u << 12, 1) == 0);
    CHECK(lp::tag(0, 0, 0) != 0 && lp::tag(1, 2, 3) != lp::tag(2, 2, 3) && lp::tag(1, 2, 3) != lp::tag(1, 3, 3));
    CHECK(lp::claim(ops, table, 0).role == lp::Role::Separate);

    // Eight threads touch the same 2,000 pages in each of 50 launches.
    constexpr int threads = 8, launches = 50, pages = 2000;
    for (int launch = 1; launch <= launches; ++launch) {
        std::vector<std::atomic<int>> owners(pages), served(pages);
        std::atomic<int> separate{0};
        std::vector<std::jthread> pool;
        for (int t = 0; t < threads; ++t) pool.emplace_back([&, t] {
            for (int i = 0; i < pages; ++i) {
                const int page = (i + t * 37) % pages;
                const auto key = lp::tag(launch, 7, page);
                const auto c = lp::claim(ops, table, key);
                if (c.role == lp::Role::Owner) {
                    ++owners[page];
                    served[page] = 1;
                    std::atomic_ref<std::uint64_t>(c.entry->done).store(key, std::memory_order_release);
                } else if (c.role == lp::Role::Follower) {
                    while (lp::progress(ops, c.entry, key) == lp::Progress::Wait) std::this_thread::yield();
                    CHECK(lp::progress(ops, c.entry, key) == lp::Progress::Done);
                    CHECK(served[page] == 1);
                } else {
                    ++separate;
                }
            }
        });
        pool.clear();
        for (auto& n : owners) CHECK(n <= 1);
        int owned = 0;
        for (auto& n : owners) owned += n;
        CHECK(owned + separate / threads == pages && separate % threads == 0);
        CHECK(owned > pages * 8 / 10);
    }

    // A set of this launch's pages is full: the next page is sent separately.
    std::vector<lp::Entry> one(lp::kWays);
    lp::Table small{lp::kMagic, reinterpret_cast<std::uintptr_t>(one.data()), 1, {}};
    for (std::uint64_t p = 0; p < lp::kWays; ++p) CHECK(lp::claim(ops, small, lp::tag(5, 0, p)).role == lp::Role::Owner);
    CHECK(lp::claim(ops, small, lp::tag(5, 0, 9)).role == lp::Role::Separate);
    CHECK(lp::claim(ops, small, lp::tag(5, 0, 2)).role == lp::Role::Follower);
    // The next launch reuses the entries; a follower of the old one notices.
    const auto old = lp::tag(5, 0, 0);
    CHECK(lp::progress(ops, &one[0], old) == lp::Progress::Wait);
    CHECK(lp::claim(ops, small, lp::tag(6, 0, 0)).role == lp::Role::Owner);
    CHECK(lp::progress(ops, &one[0], old) == lp::Progress::Lost);
    return 0;
}
