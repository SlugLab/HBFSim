#pragma once

// Which FAST-path implementation a run uses (host only).
//
// settle (include/hbfsim/fast_settle.hpp) is the default: the kernel logs the
// first touch of each page and the delay is settled once per launch. The
// per-access helper (__hbfsim_resolve) remains selectable and is the fallback
// for configurations whose rule settle mode does not implement. A pool behind
// the HBM cache (a1, a4-*, nvme-*) is modeled: the module is built with the
// cache claim (Choice::cache, include/hbfsim/fast_settle_cache.hpp), which
// keeps the reference path's cache tag array across launches.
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
//   HBFSIM_FAST_IMPL=helper|settle  forces the implementation; "per-access"
//                                   is another name for the helper: every
//                                   access calls it and waits at the load
//                                   (the comparison baseline in
//                                   docs/perf/fast-timing-modes.md);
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

#include <hbfsim/device_cc.hpp>

#include <cstdlib>
#include <string>
#include <string_view>

namespace hbfsim::fast_impl {

struct Choice {
    bool settle{true};
    const char* reason{""};  // why the helper: "requested" or a refusal
    // The named profile's pool is behind the HBM cache: build the settle
    // module with the cache claim (TransformRequest::fast_cache).
    bool cache{false};
    // The pool has several stacks: claims count pages per stack
    // (TransformRequest::fast_interleaved).
    bool interleaved{false};
    // Pages in HBM on those stacks are registered (pool key native_traffic).
    bool native{false};
    // The GPU's L2 cache does not keep the pool's memory (pool key l2_cached).
    bool uncached{false};
    // The HBM cache replaces pages at random: no in-kernel wait.
    bool random_cache{false};
};

// Profile-level reason settle mode cannot model the profile, or nullptr.
inline const char* profile_refusal(const Profile& profile)
{
    if (profile.pools.empty()) return "no_architecture_pools";
    if (profile.pools.size() > 1) return "several_pools";
    if (profile.charge_filter != ChargeFilter::PerLaunchPage) {
        return "no_per_launch_page_filter";
    }
    return nullptr;
}

// The profile's (one) pool is behind the HBM cache.
inline bool profile_cache(const Profile& profile)
{
    return profile.arch_hbm_cache.has_value() && profile.pools.size() == 1 &&
           profile.pools.front().hbm_cached;
}

// The same reasons from the device pool table the runtime built.
inline const char* table_refusal(const arch::ArchPoolTable& table)
{
    if (table.pool_count == 0) return "no_architecture_pools";
    if (table.pool_count > 1) return "several_pools";
    if ((table.flags & arch::kTableFilterEnabled) == 0) return "no_per_launch_page_filter";
    return nullptr;
}

// impl: HBFSIM_FAST_IMPL (may be null); refusal: the profile's refusal when
// HBFSIM_FAST_PROFILE names one (null: none or unknown).
// profile_named: HBFSIM_FAST_PROFILE is set.
inline Choice choose(const char* impl, const char* refusal, bool profile_named)
{
    const std::string_view value = impl == nullptr ? std::string_view{} : std::string_view{impl};
    if (value == "helper" || value == "per-access") return {false, "requested"};
    if (value == "settle") return {true, ""};
    if (!profile_named) return {false, "no_fast_profile"};
    if (refusal != nullptr) return {false, refusal};
    return {true, ""};
}

// Where a settle module charges a page read (HBFSIM_FAST_CONSUME):
//   unset or empty   wait in the kernel where the data is first needed, for
//                    the time the page becomes ready (TransformRequest::
//                    fast_wait; the default). A kernel or pool this wait does
//                    not cover, and a kernel that is one chain of dependent
//                    loads, gets the computed stall;
//   "1" or "wait"    the same, but what it does not cover waits with the
//                    older consume-point wait (TransformRequest::fast_consume);
//   "slack"          the computed stall: no wait in the kernel; the stall each
//                    wait point would have caused is computed and applied after
//                    the kernel (TransformRequest::fast_consume_slack);
//   "0" or "settle"  the settle rule after the kernel (no wait points).
// docs/perf/fast-timing-modes.md describes the modes and their measurements.
struct ConsumeChoice {
    bool consume{false};
    bool slack{false};
    bool wait{false};
    bool automatic{false};  // the default: nothing was requested
};
inline ConsumeChoice consume_choice(const char* value)
{
    const std::string_view v = value == nullptr ? std::string_view{} : std::string_view{value};
    if (v.empty()) return {false, false, true, true};
    if (v == "1" || v == "wait") return {false, false, true, false};
    if (v == "0" || v == "settle") return {};
    return {true, true, false, false};
}
inline ConsumeChoice consume_from_environment()
{
    return consume_choice(std::getenv("HBFSIM_FAST_CONSUME"));
}

// L2 eviction priority of HBF reads (TransformRequest::l2_priority):
// HBFSIM_HBF_L2_PRIORITY, else the profile key hbf_l2_priority, else
// "unchanged" (no hint emitted). Values: unchanged | normal | first | last;
// anything else is refused (unchanged, reason "l2_priority_unknown").
struct L2PriorityChoice {
    std::string value{"unchanged"};
    std::string reason;
};
inline L2PriorityChoice l2_priority_choice(const char* environment, std::string_view profile_value)
{
    const std::string_view v = environment != nullptr && *environment != '\0'
                                   ? std::string_view{environment}
                                   : profile_value;
    if (v.empty()) return {};
    if (v == "unchanged" || v == "normal" || v == "first" || v == "last") return {std::string(v), ""};
    return {"unchanged", "l2_priority_unknown"};
}
inline L2PriorityChoice l2_priority_from_environment()
{
    std::string from_profile;
    const char* profile = std::getenv("HBFSIM_FAST_PROFILE");
    if (profile != nullptr && *profile != '\0') {
        try {
            from_profile = load_profile(profile).hbf_l2_priority;
        } catch (...) {
        }
    }
    return l2_priority_choice(std::getenv("HBFSIM_HBF_L2_PRIORITY"), from_profile);
}

// Whether kernels with the in-kernel wait count their loads for the access
// accounting (TransformRequest::fast_access_count): HBFSIM_FAST_ACCESS_COUNT=1,
// which the vLLM launchers set for --request-accounting.
inline bool access_count_from_environment()
{
    const char* value = std::getenv("HBFSIM_FAST_ACCESS_COUNT");
    return value != nullptr && std::string_view{value} == "1";
}

// log2 of the page size of the pool that HBFSIM_FAST_PROFILE names; 12 (4 KiB)
// when there is none to read. A kernel with the in-kernel wait is built for one
// page size and traps under another.
inline std::uint32_t page_shift_from_environment()
{
    const char* profile = std::getenv("HBFSIM_FAST_PROFILE");
    if (profile != nullptr && *profile != '\0') {
        try {
            const auto loaded = load_profile(profile);
            if (loaded.pools.size() == 1 && loaded.pools.front().page_bytes != 0) {
                std::uint32_t shift = 0;
                while ((loaded.pools.front().page_bytes >> (shift + 1)) != 0) ++shift;
                return shift;
            }
        } catch (...) {
        }
    }
    return 12;
}

// Whether the pass measures request sizes (TransformRequest::request_bytes):
// the profile HBFSIM_FAST_PROFILE names has a pool with
// bandwidth_by_request_bytes (HBF profiles do not).
inline bool request_bytes_from_environment()
{
    const char* profile = std::getenv("HBFSIM_FAST_PROFILE");
    if (profile == nullptr || *profile == '\0') return false;
    try {
        for (const auto& pool : load_profile(profile).pools) {
            if (!pool.bandwidth_by_request_bytes.empty()) return true;
        }
    } catch (...) {
    }
    return false;
}

// Whether every ordinary load claims its lines again (TransformRequest::
// fast_every_read): the profile HBFSIM_FAST_PROFILE names has a pool the L2
// cache does not keep (l2_cached false) charged in units of at most 512 bytes.
inline bool every_read_from_environment()
{
    const char* profile = std::getenv("HBFSIM_FAST_PROFILE");
    if (profile == nullptr || *profile == '\0') return false;
    try {
        for (const auto& pool : load_profile(profile).pools) {
            if (!pool.l2_cached && pool.page_bytes <= 512) return true;
        }
    } catch (...) {
    }
    return false;
}

// Whether pages of one bank wait for each other (TransformRequest::fast_banks,
// fast_settle::WaitRun::banks): an HBF pool, unless HBFSIM_FAST_BANKS=0 turns it
// off or HBFSIM_FAST_FLASH=1 has bank queues of its own.
inline bool bank_queues(const Profile& profile)
{
    const auto set = [](const char* name, std::string_view text) {
        const char* value = std::getenv(name);
        return value != nullptr && std::string_view{value} == text;
    };
    return profile.pools.size() == 1 && profile.pools.front().kind == arch::PoolKind::Hbf &&
           profile.pools.front().l2_cached && !set("HBFSIM_FAST_BANKS", "0") && !set("HBFSIM_FAST_FLASH", "1");
}
// For the pass: kernels built for a pool behind the HBM cache serve the runs of
// every placement, so they have the bank queues whatever the pool's kind.
inline bool bank_queues_from_environment()
{
    const char* profile = std::getenv("HBFSIM_FAST_PROFILE");
    if (profile == nullptr || *profile == '\0') return false;
    try {
        auto loaded = load_profile(profile);
        if (profile_cache(loaded)) loaded.pools.front().kind = arch::PoolKind::Hbf;
        return bank_queues(loaded);
    } catch (...) {
        return false;
    }
}

// Whether settle kernels may be running for a run that settle mode refuses
// with 'reason' (the runtime prints the reason then): false when the helper
// was requested, when no profile was named (the pass used the helper), or
// when the reason is one the pass decides from the named profile.
inline bool settle_expected(const char* impl, const char* fast_profile, const char* reason)
{
    const std::string_view value = impl == nullptr ? std::string_view{} : std::string_view{impl};
    if (value == "helper" || value == "per-access") return false;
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

// FAST capacity (include/hbfsim/fast_capacity.hpp, docs/reference/
// capacity-fast.md): HBFSIM_CAPACITY=1 declares capacity ranges
// (hbfsim_map_file). The pass emits the capacity translation only into plain
// settle modules, and the capacity program obligations
// (HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS) exist only on the reference path. So
// when the automatic choice (HBFSIM_FAST_IMPL unset, empty or "auto") would
// build settle modules with the HBM-cache or interleaved claim, or the run
// asks for program obligations, it takes the helper instead: capacity ranges
// then take the reference path (a daemon built with MQSim). An explicit
// HBFSIM_FAST_IMPL=settle is kept; hbfsim_map_file then refuses the range
// with the same reason (fast_capacity::map_route).
// capacity: HBFSIM_CAPACITY; programs: HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS.
inline Choice capacity_fallback(Choice choice, const char* impl, const char* capacity,
                                const char* programs)
{
    const std::string_view value = impl == nullptr ? std::string_view{} : std::string_view{impl};
    const bool declared = capacity != nullptr && std::string_view{capacity} == "1";
    const bool obligations = programs != nullptr && *programs != '\0' &&
                             std::string_view{programs} != "0";
    if (!declared || !choice.settle || value == "settle") return choice;
    if (choice.cache) return {false, "capacity_on_cached_pool"};
    if (choice.interleaved) return {false, "capacity_on_interleaved_pool"};
    if (obligations) return {false, "capacity_program_obligations"};
    return choice;
}

// The helper was chosen by capacity_fallback (the runtime then does not
// report settle refusals: no settle kernel runs).
inline bool capacity_fallback_reason(const char* reason)
{
    const std::string_view why = reason == nullptr ? std::string_view{} : std::string_view{reason};
    return why == "capacity_on_cached_pool" || why == "capacity_on_interleaved_pool" ||
           why == "capacity_program_obligations";
}

// The choice for this process: HBFSIM_FAST_IMPL, and the refusal of the
// profile HBFSIM_FAST_PROFILE names ("fast_profile_unreadable" when it cannot
// be loaded: the helper models every profile), then capacity_fallback.
inline Choice choose_from_environment()
{
    // An explicit Hybrid quota requires the per-request dispatcher even if
    // the parent shell selected a settle profile for a previous Fast run.
    if (std::getenv("HBFSIM_COMPREHENSIVE_RATIO") != nullptr)
        return choose("helper", nullptr, false);
    const char* impl = std::getenv("HBFSIM_FAST_IMPL");
    const char* profile = std::getenv("HBFSIM_FAST_PROFILE");
    const char* refusal = nullptr;
    bool cache = false, interleaved = false, native = false, uncached = false, random_cache = false;
    if (profile != nullptr && *profile != '\0') {
        try {
            const auto loaded = load_profile(profile);
            refusal = profile_refusal(loaded);
            cache = profile_cache(loaded);
            // Claims count pages per stack on every pool of several stacks
            // (fast_settle::Plan::striped), with or without native traffic
            // on the stacks. FAST capacity has no such claim: a pool that
            // does not require it then keeps the even split.
            const char* capacity = std::getenv("HBFSIM_CAPACITY");
            const bool declared = capacity != nullptr && std::string_view{capacity} == "1";
            interleaved = loaded.pools.size() == 1 && !cache &&
                          (loaded.pools.front().native_tsv_utilization.has_value() ||
                           (loaded.pools.front().stacks > 1 && !declared));
            native = interleaved && loaded.pools.front().native_traffic != NativeTraffic::None;
            uncached = loaded.pools.size() == 1 && !loaded.pools.front().l2_cached;
            random_cache = cache && loaded.arch_hbm_cache &&
                           loaded.arch_hbm_cache->policy == arch::ReplacementPolicy::Random;
        } catch (...) {
            refusal = "fast_profile_unreadable";
        }
    }
    auto choice = choose(impl, refusal, profile != nullptr && *profile != '\0');
    choice.cache = choice.settle && cache;
    choice.interleaved = choice.settle && interleaved;
    choice.native = choice.settle && native;
    choice.uncached = choice.settle && uncached;
    choice.random_cache = choice.settle && random_cache;
    return capacity_fallback(choice, impl, std::getenv("HBFSIM_CAPACITY"),
                             std::getenv("HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS"));
}

}  // namespace hbfsim::fast_impl