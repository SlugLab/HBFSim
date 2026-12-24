// Which FAST implementation a run gets (include/hbfsim/fast_impl.hpp):
// settle by default, the helper when asked for, and the helper with a
// recorded reason when the run's profile is one settle mode cannot model.
#include <hbfsim/fast_impl.hpp>
#include <hbfsim/profile.hpp>

#include <cstdio>
#include <cstdlib>
#include <string>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,    \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace fi = hbfsim::fast_impl;

namespace {

std::string refusal(const char* relative)
{
    const auto profile = hbfsim::load_profile(std::string(HBFSIM_SOURCE_DIR) + "/" + relative);
    const auto* reason = fi::profile_refusal(profile);
    return reason == nullptr ? std::string{} : std::string{reason};
}

bool cache(const char* relative)
{
    return fi::profile_cache(hbfsim::load_profile(std::string(HBFSIM_SOURCE_DIR) + "/" + relative));
}

}  // namespace

int main()
{
    // Profiles settle models: one pool, per-launch page filter, no HBM cache.
    CHECK(refusal("configs/profiles/arch/a3.json").empty());
    CHECK(refusal("configs/profiles/arch/a2.json").empty());
    // Pools behind the HBM cache (daisy chain, off package, NVMe): settle
    // models them too, with the cache claim (fast_settle_cache.hpp).
    CHECK(refusal("configs/profiles/arch/a1.json").empty());
    CHECK(refusal("configs/profiles/arch/a4-pcie.json").empty());
    CHECK(refusal("configs/profiles/arch/a4-nvlink.json").empty());
    CHECK(refusal("configs/profiles/arch/nvme-4x20.json").empty());
    CHECK(refusal("configs/profiles/arch/nvme-1x20.json").empty());
    CHECK(refusal("configs/profiles/arch/nvme-1x100.json").empty());
    CHECK(cache("configs/profiles/arch/a1.json"));
    CHECK(cache("configs/profiles/arch/a4-pcie.json"));
    CHECK(cache("configs/profiles/arch/a4-nvlink.json"));
    CHECK(cache("configs/profiles/arch/nvme-4x20.json"));
    CHECK(!cache("configs/profiles/arch/a3.json"));
    CHECK(!cache("configs/profiles/arch/a2.json"));
    // The process's choice carries the cache flag of the named profile.
    setenv("HBFSIM_FAST_PROFILE", (std::string(HBFSIM_SOURCE_DIR) + "/configs/profiles/arch/a1.json").c_str(), 1);
    unsetenv("HBFSIM_FAST_IMPL");
    CHECK(fi::choose_from_environment().settle && fi::choose_from_environment().cache);
    setenv("HBFSIM_FAST_PROFILE", (std::string(HBFSIM_SOURCE_DIR) + "/configs/profiles/arch/a3.json").c_str(), 1);
    CHECK(fi::choose_from_environment().settle && !fi::choose_from_environment().cache);
    setenv("HBFSIM_FAST_IMPL", "per-access", 1);
    CHECK(!fi::choose_from_environment().settle);
    setenv("HBFSIM_FAST_IMPL", "settle", 1);
    setenv("HBFSIM_COMPREHENSIVE_RATIO", "0.1", 1);
    CHECK(!fi::choose_from_environment().settle);
    unsetenv("HBFSIM_COMPREHENSIVE_RATIO");
    unsetenv("HBFSIM_FAST_IMPL");
    unsetenv("HBFSIM_FAST_PROFILE");

    // FAST capacity (docs/reference/capacity-fast.md): with HBFSIM_CAPACITY=1
    // the automatic choice takes the helper where the capacity translation is
    // not built (a pool behind the HBM cache, an interleaved pool) or the
    // reference path is needed (program obligations); capacity ranges then
    // take the reference path. HBFSIM_FAST_IMPL=settle is kept.
    {
        const fi::Choice cached{true, "", true, false};
        const fi::Choice striped{true, "", false, true};
        const fi::Choice plain{true, "", false, false};
        CHECK(!fi::capacity_fallback(cached, nullptr, "1", nullptr).settle);
        CHECK(fi::capacity_fallback(cached, nullptr, "1", nullptr).reason ==
              std::string{"capacity_on_cached_pool"});
        CHECK(!fi::capacity_fallback(cached, "auto", "1", nullptr).cache);
        CHECK(fi::capacity_fallback(striped, "", "1", nullptr).reason ==
              std::string{"capacity_on_interleaved_pool"});
        CHECK(fi::capacity_fallback(cached, nullptr, nullptr, nullptr).settle);
        CHECK(fi::capacity_fallback(cached, nullptr, "0", nullptr).settle);
        CHECK(fi::capacity_fallback(cached, "settle", "1", nullptr).settle);
        CHECK(fi::capacity_fallback(cached, "settle", "1", nullptr).cache);
        CHECK(fi::capacity_fallback(plain, nullptr, "1", nullptr).settle);
        CHECK(!fi::capacity_fallback(plain, nullptr, "1", "1").settle);
        CHECK(fi::capacity_fallback(plain, nullptr, "1", "1").reason ==
              std::string{"capacity_program_obligations"});
        CHECK(fi::capacity_fallback(plain, nullptr, "1", "0").settle);
        CHECK(fi::capacity_fallback(plain, "settle", "1", "1").settle);
        const fi::Choice helper{false, "requested"};
        CHECK(fi::capacity_fallback(helper, "helper", "1", "1").reason == std::string{"requested"});
        CHECK(fi::capacity_fallback_reason("capacity_on_cached_pool"));
        CHECK(fi::capacity_fallback_reason("capacity_program_obligations"));
        CHECK(!fi::capacity_fallback_reason("hbm_cache"));
        CHECK(!fi::capacity_fallback_reason(nullptr));
        // The process's choice.
        const auto a1 = std::string(HBFSIM_SOURCE_DIR) + "/configs/profiles/arch/a1.json";
        const auto a3 = std::string(HBFSIM_SOURCE_DIR) + "/configs/profiles/arch/a3.json";
        const auto a4i = std::string(HBFSIM_SOURCE_DIR) + "/configs/profiles/arch/a4-interleaved.json";
        setenv("HBFSIM_CAPACITY", "1", 1);
        setenv("HBFSIM_FAST_PROFILE", a1.c_str(), 1);
        CHECK(!fi::choose_from_environment().settle);
        CHECK(fi::choose_from_environment().reason == std::string{"capacity_on_cached_pool"});
        setenv("HBFSIM_FAST_PROFILE", a4i.c_str(), 1);
        CHECK(fi::choose_from_environment().reason == std::string{"capacity_on_interleaved_pool"});
        setenv("HBFSIM_FAST_PROFILE", a3.c_str(), 1);
        CHECK(fi::choose_from_environment().settle);
        setenv("HBFSIM_FAST_PROFILE", a1.c_str(), 1);
        setenv("HBFSIM_FAST_IMPL", "settle", 1);
        CHECK(fi::choose_from_environment().settle && fi::choose_from_environment().cache);
        unsetenv("HBFSIM_FAST_IMPL");
        unsetenv("HBFSIM_CAPACITY");
        CHECK(fi::choose_from_environment().settle && fi::choose_from_environment().cache);
        unsetenv("HBFSIM_FAST_PROFILE");
    }
    // Profiles it does not model: no pools (the legacy single channel of the
    // flash profile), no charge filter.
    CHECK(refusal("configs/profiles/hbf-flash-application16k-2tib.json") == "no_architecture_pools");
    CHECK(refusal("configs/profiles/arch/a0.json") == "no_architecture_pools");

    // The choice: HBFSIM_FAST_IMPL=helper or settle wins; unset (or "auto")
    // means settle when HBFSIM_FAST_PROFILE names a profile settle models.
    CHECK(!fi::choose("helper", nullptr, true).settle);
    CHECK(fi::choose("helper", nullptr, true).reason == std::string{"requested"});
    // "per-access" names the same path: the device helper at every access,
    // waiting at the load (the comparison baseline of the timing modes).
    CHECK(!fi::choose("per-access", nullptr, true).settle);
    CHECK(fi::choose("per-access", nullptr, true).reason == std::string{"requested"});
    CHECK(!fi::choose("per-access", nullptr, false).settle);
    CHECK(!fi::settle_expected("per-access", "a3.json", "hbm_cache"));
    CHECK(fi::prefilter_owns_fast_area("1", fi::choose("per-access", nullptr, true)));
    CHECK(fi::choose("settle", "hbm_cache", true).settle);
    CHECK(fi::choose("settle", nullptr, false).settle);
    CHECK(fi::choose(nullptr, nullptr, true).settle);
    CHECK(fi::choose("", nullptr, true).settle);
    CHECK(fi::choose("auto", nullptr, true).settle);
    CHECK(!fi::choose(nullptr, "hbm_cache", true).settle);
    CHECK(fi::choose(nullptr, "hbm_cache", true).reason == std::string{"hbm_cache"});
    CHECK(!fi::choose("auto", "no_architecture_pools", true).settle);
    // No profile named: the helper (the launcher may run any profile or a
    // reference-timing model).
    CHECK(!fi::choose(nullptr, nullptr, false).settle);
    CHECK(fi::choose(nullptr, nullptr, false).reason == std::string{"no_fast_profile"});
    // The runtime reports a refusal when settle kernels may meet it: not
    // when the helper was requested, and not when the pass was given the
    // profile and fell back for the same profile-level reason.
    CHECK(!fi::settle_expected(nullptr, nullptr, "hbm_cache"));
    CHECK(!fi::settle_expected(nullptr, nullptr, "range_page_bytes_differ_from_pool"));
    CHECK(!fi::settle_expected("helper", nullptr, "hbm_cache"));
    CHECK(!fi::settle_expected(nullptr, "/p/a1.json", "hbm_cache"));
    CHECK(!fi::settle_expected("auto", "/p/flash.json", "no_architecture_pools"));
    CHECK(fi::settle_expected("settle", "/p/a1.json", "hbm_cache"));
    // A range-level refusal is not decided from the profile: the pass used
    // settle, so the runtime reports it.
    CHECK(fi::settle_expected(nullptr, "/p/a3.json", "range_page_bytes_differ_from_pool"));
    // One snapshot word (ControlSnapshotHead::fast_area_address), two users:
    // the runtime must hand it to the implementation the pass emitted. With
    // the profile named and HBFSIM_FAST_IMPL unset the pass emits settle
    // code, so settle owns the word even when HBFSIM_FAST_PREFILTER is set.
    CHECK(!fi::prefilter_owns_fast_area("2", fi::choose(nullptr, nullptr, true)));
    CHECK(!fi::prefilter_owns_fast_area("1", fi::choose("auto", nullptr, true)));
    CHECK(!fi::prefilter_owns_fast_area("2", fi::choose("settle", nullptr, false)));
    // The helper path with the pre-filter requested: the pre-filter owns it.
    CHECK(fi::prefilter_owns_fast_area("2", fi::choose("helper", nullptr, true)));
    CHECK(fi::prefilter_owns_fast_area("1", fi::choose(nullptr, "hbm_cache", true)));
    CHECK(fi::prefilter_owns_fast_area("2", fi::choose(nullptr, nullptr, false)));
    // No pre-filter requested (unset, empty, other values): never.
    CHECK(!fi::prefilter_owns_fast_area(nullptr, fi::choose("helper", nullptr, true)));
    CHECK(!fi::prefilter_owns_fast_area("", fi::choose("helper", nullptr, true)));
    CHECK(!fi::prefilter_owns_fast_area("0", fi::choose("helper", nullptr, true)));
    // HBFSIM_FAST_CONSUME: where page reads are charged.
    const auto unset = fi::consume_choice(nullptr), empty = fi::consume_choice("");
    CHECK(unset.wait && unset.automatic && !unset.consume && empty.wait && empty.automatic);
    const auto wait = fi::consume_choice("wait"), one = fi::consume_choice("1");
    CHECK(wait.wait && !wait.automatic && one.wait && !one.automatic);
    const auto slack = fi::consume_choice("slack");
    CHECK(slack.consume && slack.slack && !slack.wait);
    const auto settle = fi::consume_choice("settle");
    CHECK(!settle.consume && !settle.wait);
    // The page size the in-kernel wait is built for.
    unsetenv("HBFSIM_FAST_PROFILE");
    CHECK(fi::page_shift_from_environment() == 12);
    setenv("HBFSIM_FAST_PROFILE", "/nonexistent/profile.json", 1);
    CHECK(fi::page_shift_from_environment() == 12);
    unsetenv("HBFSIM_FAST_PROFILE");
    std::puts("fast_impl_choice: all checks passed");
    return 0;
}