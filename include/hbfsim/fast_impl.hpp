#pragma once

// Which FAST-path implementation a run uses (host only).
//
// settle (include/hbfsim/fast_settle.hpp) is the default: the kernel logs the
// first touch of each page and the delay is settled once per launch. The
// per-access helper (__hbfsim_resolve) remains selectable and is the fallback
// for configurations whose rule settle mode does not implement:
//   hbm_cache                  a set-associative HBM cache in front of the
//                              pool (hit or miss depends on earlier launches
//                              and on prefetches; settle has no cache state)
//   no_architecture_pools      the legacy single FAST channel (for example the
//                              flash profile): one request per warp page group,
//                              no per-launch page filter
//   no_per_launch_page_filter  pools without the per-launch page filter: every
//                              access group is a request
//   several_pools              ranges may sit on pools with different service
//                              times in one launch
// The PTX pass rewrites a module before the run's context exists and does not
// see the run's profile or timing model, so the choice is made from the
// environment:
//   HBFSIM_FAST_IMPL=helper|settle  forces the implementation;
//   unset, empty or "auto"          settle when HBFSIM_FAST_PROFILE names a
//                                   profile settle models; the helper (with the
//                                   reason in the pass manifest) when it names a
//                                   profile refused above, or when no profile is
//                                   named ("no_fast_profile": a launcher that
//                                   does not say which profile it runs, for
//                                   example a reference- or hybrid-timing run,
//                                   keeps the helper, which models every case).
// The FAST-path launchers of this repository (scripts/eval/arch/run_matrix.py
// for FAST cells, scripts/perf/run_access_cost.py, tests/gpu/
// prefetch_hit_check.py) name the profile, so settle is their default.
// A settle module that meets a configuration it cannot model at run time (for
// example a range whose page size differs from the pool's) traps at its first
// launch and the runtime prints the reason: never silently unmodeled.

#include <hbfsim/arch_pool.hpp>
#include <hbfsim/profile.hpp>

#include <cstdlib>
#include <string_view>

namespace hbfsim::fast_impl {

struct Choice {
    bool settle{true};
    const char* reason{""};  // why the helper: "requested" or a refusal
};

// Profile-level reason settle mode cannot model the profile, or nullptr.
inline const char* profile_refusal(const Profile& profile)
{
    if (profile.pools.empty()) return "no_architecture_pools";
    if (profile.pools.size() > 1) return "several_pools";
    if (profile.arch_hbm_cache.has_value() && profile.pools.front().hbm_cached) {
        return "hbm_cache";
    }
    if (profile.charge_filter != ChargeFilter::PerLaunchPage) {
        return "no_per_launch_page_filter";
    }
    return nullptr;
}

// The same reasons from the device pool table the runtime built.
inline const char* table_refusal(const arch::ArchPoolTable& table)
{
    if (table.pool_count == 0) return "no_architecture_pools";
    if (table.pool_count > 1) return "several_pools";
    if ((table.flags & arch::kTableCacheEnabled) != 0) return "hbm_cache";
    if ((table.flags & arch::kTableFilterEnabled) == 0) return "no_per_launch_page_filter";
    return nullptr;
}

// impl: HBFSIM_FAST_IMPL (may be null); refusal: the profile's refusal when
// HBFSIM_FAST_PROFILE names one (null: none or unknown).
// profile_named: HBFSIM_FAST_PROFILE is set.
inline Choice choose(const char* impl, const char* refusal, bool profile_named)
{
    const std::string_view value = impl == nullptr ? std::string_view{} : std::string_view{impl};
    if (value == "helper") return {false, "requested"};
    if (value == "settle") return {true, ""};
    if (!profile_named) return {false, "no_fast_profile"};
    if (refusal != nullptr) return {false, refusal};
    return {true, ""};
}

// Whether settle kernels may be running for a run that settle mode refuses
// with 'reason' (the runtime prints the reason then): false when the helper
// was requested, when no profile was named (the pass used the helper), or
// when the reason is one the pass decides from the named profile.
inline bool settle_expected(const char* impl, const char* fast_profile, const char* reason)
{
    const std::string_view value = impl == nullptr ? std::string_view{} : std::string_view{impl};
    if (value == "helper") return false;
    if (value == "settle") return true;
    if (fast_profile == nullptr || *fast_profile == '\0') return false;
    const std::string_view why = reason == nullptr ? std::string_view{} : std::string_view{reason};
    const bool profile_level = why == "no_architecture_pools" || why == "several_pools" ||
                               why == "hbm_cache" || why == "no_per_launch_page_filter";
    return !profile_level;
}

// Who owns ControlSnapshotHead::fast_area_address: the settle area or the
// FAST pre-filter (include/hbfsim/fast_prefilter.hpp). prefilter is
// HBFSIM_FAST_PREFILTER ("1" or "2" request it); choice is the process's
// implementation. The pass drops the pre-filter from settle modules, so the
// runtime gives the word to the pre-filter only when the helper was chosen.
inline bool prefilter_owns_fast_area(const char* prefilter, const Choice& choice)
{
    if (prefilter == nullptr || choice.settle) return false;
    const std::string_view value{prefilter};
    return value == "1" || value == "2";
}

// The choice for this process: HBFSIM_FAST_IMPL, and the refusal of the
// profile HBFSIM_FAST_PROFILE names ("fast_profile_unreadable" when it cannot
// be loaded: the helper models every profile).
inline Choice choose_from_environment()
{
    const char* impl = std::getenv("HBFSIM_FAST_IMPL");
    const char* profile = std::getenv("HBFSIM_FAST_PROFILE");
    const char* refusal = nullptr;
    if (profile != nullptr && *profile != '\0') {
        try {
            refusal = profile_refusal(load_profile(profile));
        } catch (...) {
            refusal = "fast_profile_unreadable";
        }
    }
    return choose(impl, refusal, profile != nullptr && *profile != '\0');
}

}  // namespace hbfsim::fast_impl