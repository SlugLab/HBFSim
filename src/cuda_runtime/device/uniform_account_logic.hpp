#pragma once

// Warp-cohort request accounting (docs/perf/access-cost.md).
//
// The device helper used to add every accounting counter with a per-lane
// compare-and-swap loop before the warp formed its page groups. Lanes leave a
// contended CAS loop at different times, so the warp was no longer converged
// when it grouped lanes by page, and every lane became its own modeled
// request. The helper now decides each lane's accounting class first, forms
// the page groups with the lane mask taken at entry, and lets one lane per
// cohort (lanes of one class) add the cohort's total. This header holds the
// pieces that do not need a GPU, shared by hbf_device.cu and the CPU test
// tests/cpu/uniform_account_test.cpp.

#include <cstddef>
#include <cstdint>

#include "hbf_device.cuh"

#if defined(__CUDACC__)
#define HBFSIM_UNIFORM_HD __host__ __device__
#else
#define HBFSIM_UNIFORM_HD
#endif

namespace hbfsim::device::uniform_account {

// Where one lane's access ends up in AccessAccountingCounters. Every lane
// also counts in supported_accesses / supported_bytes; translation failures
// and the leader's service request are counted separately.
enum class LaneClass : std::uint32_t {
    Unclassified = 0,         // no usable control region or range table
    OverlapUnsupported = 1,   // starts before a range and reaches into it
    NativeOutOfRange = 2,     // outside every registered range
    UnsupportedPreissue = 3,  // in range, not modeled (unsupported access)
    FailedPreissue = 4,       // in range, not issued (state lost)
    ModeledCompleted = 5,     // in range, issued, Ready
    ModeledFailed = 6,        // in range, issued, failed
};

inline constexpr std::uint32_t kNoField = UINT32_MAX;

// Counter field indices (64-bit words of AccessAccountingCounters).
#define HBFSIM_ACCOUNT_FIELD(name) \
    static_cast<std::uint32_t>(offsetof(AccessAccountingCounters, name) / 8U)

struct ClassFields {
    // Up to three (accesses, bytes) field pairs. byte_value_is_access_bytes:
    // the byte fields take the access size; otherwise the bytes of the access
    // that fall inside the range.
    std::uint32_t access_fields[3];
    std::uint32_t byte_fields[3];
    bool byte_value_is_access_bytes;
};

HBFSIM_UNIFORM_HD constexpr ClassFields class_fields(LaneClass lane_class)
{
    switch (lane_class) {
    case LaneClass::Unclassified:
        return {{HBFSIM_ACCOUNT_FIELD(unclassified_accesses), kNoField, kNoField},
                {HBFSIM_ACCOUNT_FIELD(unclassified_bytes), kNoField, kNoField},
                true};
    case LaneClass::OverlapUnsupported:
    case LaneClass::UnsupportedPreissue:
        return {{HBFSIM_ACCOUNT_FIELD(in_range_accesses),
                 HBFSIM_ACCOUNT_FIELD(unsupported_preissue_accesses), kNoField},
                {HBFSIM_ACCOUNT_FIELD(in_range_intersection_bytes),
                 HBFSIM_ACCOUNT_FIELD(unsupported_preissue_bytes), kNoField},
                false};
    case LaneClass::NativeOutOfRange:
        return {{HBFSIM_ACCOUNT_FIELD(native_out_of_range_accesses), kNoField, kNoField},
                {HBFSIM_ACCOUNT_FIELD(native_out_of_range_bytes), kNoField, kNoField},
                true};
    case LaneClass::FailedPreissue:
        return {{HBFSIM_ACCOUNT_FIELD(in_range_accesses),
                 HBFSIM_ACCOUNT_FIELD(failed_preissue_accesses), kNoField},
                {HBFSIM_ACCOUNT_FIELD(in_range_intersection_bytes),
                 HBFSIM_ACCOUNT_FIELD(failed_preissue_bytes), kNoField},
                false};
    case LaneClass::ModeledCompleted:
        return {{HBFSIM_ACCOUNT_FIELD(in_range_accesses),
                 HBFSIM_ACCOUNT_FIELD(modeled_admitted_accesses),
                 HBFSIM_ACCOUNT_FIELD(service_completed_accesses)},
                {HBFSIM_ACCOUNT_FIELD(in_range_intersection_bytes),
                 HBFSIM_ACCOUNT_FIELD(modeled_admitted_bytes),
                 HBFSIM_ACCOUNT_FIELD(service_completed_bytes)},
                false};
    case LaneClass::ModeledFailed:
        return {{HBFSIM_ACCOUNT_FIELD(in_range_accesses),
                 HBFSIM_ACCOUNT_FIELD(modeled_admitted_accesses),
                 HBFSIM_ACCOUNT_FIELD(failed_after_issue_accesses)},
                {HBFSIM_ACCOUNT_FIELD(in_range_intersection_bytes),
                 HBFSIM_ACCOUNT_FIELD(modeled_admitted_bytes),
                 HBFSIM_ACCOUNT_FIELD(failed_after_issue_bytes)},
                false};
    }
    return {{kNoField, kNoField, kNoField}, {kNoField, kNoField, kNoField}, true};
}

inline constexpr std::uint32_t kOverflowField = HBFSIM_ACCOUNT_FIELD(counter_overflow);
inline constexpr std::uint32_t kSupportedAccessesField =
    HBFSIM_ACCOUNT_FIELD(supported_accesses);
inline constexpr std::uint32_t kSupportedBytesField = HBFSIM_ACCOUNT_FIELD(supported_bytes);
inline constexpr std::uint32_t kServiceRequestsField = HBFSIM_ACCOUNT_FIELD(service_requests);
inline constexpr std::uint32_t kTranslationFailedAccessesField =
    HBFSIM_ACCOUNT_FIELD(translation_failed_accesses);
inline constexpr std::uint32_t kTranslationFailedBytesField =
    HBFSIM_ACCOUNT_FIELD(translation_failed_bytes);
#undef HBFSIM_ACCOUNT_FIELD

// A cohort is at most 32 lanes of 32-bit values, so its sum is below 2^37
// and never wraps.
HBFSIM_UNIFORM_HD constexpr std::uint64_t cohort_sum(const std::uint32_t* values,
                                                     std::uint32_t mask)
{
    std::uint64_t sum = 0;
    for (std::uint32_t lane = 0; lane < 32; ++lane) {
        if ((mask >> lane) & 1U) {
            sum += values[lane];
        }
    }
    return sum;
}

// Far below saturation a cohort total is added with a single fetch_add: a
// counter at or below kFetchAddLimit cannot pass UINT64_MAX before the add
// lands, since fewer than 2^25 adds of at most 2^37 are ever in flight.
inline constexpr std::uint64_t kFetchAddLimit = 1ULL << 62;
HBFSIM_UNIFORM_HD constexpr bool can_fetch_add(std::uint64_t observed, std::uint64_t sum)
{
    return observed <= kFetchAddLimit && sum <= (1ULL << 37);
}

enum class Commit : std::uint32_t { Committed = 0, Fallback = 1 };

// One atomic add of a cohort total. When the total would saturate the
// counter, nothing is written and the caller replays the cohort lane by lane
// (scalar_add), which keeps the per-lane saturation and overflow count of the
// scalar path exactly. Atomic: load() and cas(expected&, desired).
template <class Atomic>
HBFSIM_UNIFORM_HD Commit try_commit(Atomic& atomic, std::uint64_t sum)
{
    if (sum == 0) {
        return Commit::Committed;
    }
    auto observed = atomic.load();
    for (;;) {
        if (sum > UINT64_MAX - observed) {
            return Commit::Fallback;
        }
        auto expected = observed;
        if (atomic.cas(expected, observed + sum)) {
            return Commit::Committed;
        }
        observed = expected;
    }
}

// The scalar rule of one lane: saturate at UINT64_MAX and report whether the
// add overflowed (the caller then counts one counter_overflow).
template <class Atomic>
HBFSIM_UNIFORM_HD bool scalar_add(Atomic& atomic, std::uint64_t value)
{
    if (value == 0) {
        return false;
    }
    auto observed = atomic.load();
    for (;;) {
        const bool overflow = value > UINT64_MAX - observed;
        const auto desired = overflow ? UINT64_MAX : observed + value;
        auto expected = observed;
        if (atomic.cas(expected, desired)) {
            return overflow;
        }
        observed = expected;
    }
}

}  // namespace hbfsim::device::uniform_account

#undef HBFSIM_UNIFORM_HD