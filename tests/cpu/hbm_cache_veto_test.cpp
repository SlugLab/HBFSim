// HbmCache::set_evictable: a vetoed victim stays resident and the clock
// moves on; when every candidate is vetoed there is no eviction.
#include "../../src/cuda_runtime/hbm_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,    \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

int main()
{
    hbfsim::runtime::HbmCache cache({0x1000, 0x2000, 0x3000});
    CHECK(cache.publish(10, 0x1000));
    CHECK(cache.publish(11, 0x2000));
    CHECK(cache.publish(12, 0x3000));
    std::set<std::uint64_t> pinned{10, 11};
    int asked = 0;
    cache.set_evictable([&](std::uint64_t page, std::uint64_t frame) {
        ++asked;
        const std::uint64_t expected = page == 13 ? 0x3000 : 0x1000 * (page - 9);
        CHECK(frame == expected);
        return !pinned.contains(page);
    });
    auto victim = cache.begin_eviction();
    CHECK(victim.has_value());
    CHECK(victim->logical_page == 12);
    CHECK(asked >= 1);
    CHECK(cache.complete_eviction(*victim));
    // Pinned pages stay resident.
    CHECK(cache.resolve(10).has_value());
    CHECK(cache.resolve(11).has_value());
    // Everything pinned: no victim.
    CHECK(cache.publish(13, 0x3000));
    pinned = {10, 11, 13};
    CHECK(!cache.begin_eviction().has_value());
    CHECK(cache.resolve(13).has_value());
    // Veto lifted: a victim again.
    cache.set_evictable({});
    CHECK(cache.begin_eviction().has_value());

    // free_frame returns the lowest free frame, also after frames were used
    // and freed again (it starts its scan at a hint, not at frame 0).
    {
        hbfsim::runtime::HbmCache frames({0x1000, 0x2000, 0x3000, 0x4000});
        CHECK(frames.free_frame() == std::optional<std::uint64_t>{0x1000});
        CHECK(frames.publish(1, 0x1000));
        CHECK(frames.free_frame() == std::optional<std::uint64_t>{0x2000});
        CHECK(frames.publish(2, 0x2000));
        CHECK(frames.publish(3, 0x3000));
        CHECK(frames.publish(4, 0x4000));
        CHECK(!frames.free_frame().has_value());
        // Free frame 0x2000, then 0x1000: the lower one comes first.
        auto first = frames.begin_eviction_in_range(2, 1, false);
        CHECK(first.has_value() && first->frame_address == 0x2000);
        CHECK(!frames.free_frame().has_value());  // evicting is not free
        CHECK(frames.complete_eviction(*first));
        CHECK(frames.free_frame() == std::optional<std::uint64_t>{0x2000});
        auto second = frames.begin_eviction_in_range(1, 1, false);
        CHECK(second.has_value() && second->frame_address == 0x1000);
        CHECK(frames.complete_eviction(*second));
        CHECK(frames.free_frame() == std::optional<std::uint64_t>{0x1000});
        CHECK(frames.publish(5, 0x1000));
        CHECK(frames.free_frame() == std::optional<std::uint64_t>{0x2000});
        CHECK(frames.publish(6, 0x2000));
        CHECK(!frames.free_frame().has_value());
    }

    // The veto's owner (the FAST capacity engine) is destroyed before the
    // cache: a scoped registration clears the function when it ends, so a
    // later eviction does not call into the owner.
    {
        hbfsim::runtime::HbmCache owned({0x1000, 0x2000});
        CHECK(owned.publish(1, 0x1000));
        CHECK(owned.publish(2, 0x2000));
        int calls = 0;
        {
            hbfsim::runtime::ScopedEvictionVeto scoped(owned, [&calls](std::uint64_t, std::uint64_t) {
                ++calls;
                return false;
            });
            CHECK(scoped.active());
            CHECK(!owned.begin_eviction().has_value());
            CHECK(calls >= 1);
        }
        const int after_scope = calls;
        CHECK(owned.begin_eviction().has_value());
        CHECK(calls == after_scope);
        // reset() clears it early; a moved-from registration clears nothing.
        hbfsim::runtime::ScopedEvictionVeto first(owned, [&calls](std::uint64_t, std::uint64_t) {
            ++calls;
            return false;
        });
        hbfsim::runtime::ScopedEvictionVeto second(std::move(first));
        CHECK(!first.active() && second.active());
        first.reset();
        const int before_reset = calls;
        (void)owned.begin_eviction();
        CHECK(calls > before_reset);  // still registered through second
        second.reset();
        CHECK(!second.active());
        const int after_reset = calls;
        (void)owned.begin_eviction();
        CHECK(calls == after_reset);
    }
    std::puts("hbm_cache_veto: ok");
    return 0;
}