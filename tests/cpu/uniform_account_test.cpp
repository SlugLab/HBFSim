// CPU test of the warp-cohort accounting logic (uniform_account_logic.hpp).
//
// Reference: what the old helper did, one lane at a time, written here from
// the account_add call sequence of each path of __hbfsim_resolve (not from
// class_fields). The lanes of a warp add in no defined order on the GPU, and
// near saturation the overflow count depends on that order, so the oracle
// fixes one: supported counters in lane order, then the class counters class
// by class in lane order, then requests, then translation failures. Candidate: lanes grouped by class, one try_commit of the
// cohort total per field, lane-by-lane replay when the total would saturate.
// Both must leave identical counters, including saturation and
// counter_overflow, for random warps and for counters close to UINT64_MAX.
#include "uniform_account_logic.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using hbfsim::device::AccessAccountingCounters;
using namespace hbfsim::device::uniform_account;

int checks = 0;
int failures = 0;
void check(bool value, const char* what, int line)
{
    ++checks;
    if (!value) {
        ++failures;
        std::fprintf(stderr, "uniform_account CHECK failed at line %d: %s\n", line, what);
    }
}
#define CHECK(x) check((x), #x, __LINE__)

constexpr std::size_t kFields = sizeof(AccessAccountingCounters) / 8;
using Ledger = std::vector<std::uint64_t>;

struct Atomic {
    std::uint64_t* word;
    std::vector<std::uint64_t> interference{};  // values written by "other warps"
    unsigned attempts = 0;
    std::uint64_t load() const { return *word; }
    bool cas(std::uint64_t& expected, std::uint64_t desired)
    {
        ++attempts;
        if (!interference.empty()) {
            *word = interference.front();
            interference.erase(interference.begin());
        }
        if (*word != expected) {
            expected = *word;
            return false;
        }
        *word = desired;
        return true;
    }
};

std::size_t field(std::uint64_t AccessAccountingCounters::*member)
{
    AccessAccountingCounters c{};
    return static_cast<std::size_t>(&(c.*member) - &c.supported_accesses);
}

void scalar(Ledger& l, std::size_t f, std::uint64_t value)
{
    Atomic a{&l[f]};
    if (scalar_add(a, value)) {
        Atomic o{&l[field(&AccessAccountingCounters::counter_overflow)]};
        (void)scalar_add(o, 1);
    }
}

struct Lane {
    bool active;
    LaneClass lane_class;
    std::uint32_t bytes;
    std::uint32_t intersection;
    bool request;
    bool translation_failed;
};

// The old per-lane order (hbf_device.cu before the cohort change).
void reference_lane(Ledger& l, const Lane& x)
{
    using C = AccessAccountingCounters;
    switch (x.lane_class) {
    case LaneClass::Unclassified:
        scalar(l, field(&C::unclassified_accesses), 1);
        scalar(l, field(&C::unclassified_bytes), x.bytes);
        break;
    case LaneClass::OverlapUnsupported:
    case LaneClass::UnsupportedPreissue:
        scalar(l, field(&C::in_range_accesses), 1);
        scalar(l, field(&C::in_range_intersection_bytes), x.intersection);
        scalar(l, field(&C::unsupported_preissue_accesses), 1);
        scalar(l, field(&C::unsupported_preissue_bytes), x.intersection);
        break;
    case LaneClass::NativeOutOfRange:
        scalar(l, field(&C::native_out_of_range_accesses), 1);
        scalar(l, field(&C::native_out_of_range_bytes), x.bytes);
        break;
    case LaneClass::FailedPreissue:
        scalar(l, field(&C::in_range_accesses), 1);
        scalar(l, field(&C::in_range_intersection_bytes), x.intersection);
        scalar(l, field(&C::failed_preissue_accesses), 1);
        scalar(l, field(&C::failed_preissue_bytes), x.intersection);
        break;
    case LaneClass::ModeledCompleted:
        scalar(l, field(&C::in_range_accesses), 1);
        scalar(l, field(&C::in_range_intersection_bytes), x.intersection);
        scalar(l, field(&C::modeled_admitted_accesses), 1);
        scalar(l, field(&C::modeled_admitted_bytes), x.intersection);
        scalar(l, field(&C::service_completed_accesses), 1);
        scalar(l, field(&C::service_completed_bytes), x.intersection);
        break;
    case LaneClass::ModeledFailed:
        scalar(l, field(&C::in_range_accesses), 1);
        scalar(l, field(&C::in_range_intersection_bytes), x.intersection);
        scalar(l, field(&C::modeled_admitted_accesses), 1);
        scalar(l, field(&C::modeled_admitted_bytes), x.intersection);
        scalar(l, field(&C::failed_after_issue_accesses), 1);
        scalar(l, field(&C::failed_after_issue_bytes), x.intersection);
        break;
    }
}

// What the device does per cohort: total, one commit, replay on saturation.
unsigned cohort_commits = 0;
void cohort(Ledger& l, std::uint32_t f, std::uint32_t mask, const std::uint32_t* values)
{
    if (f == kNoField || mask == 0) return;
    const auto sum = cohort_sum(values, mask);
    Atomic a{&l[f]};
    if (try_commit(a, sum) == Commit::Fallback) {
        for (std::uint32_t lane = 0; lane < 32; ++lane)
            if ((mask >> lane) & 1U) scalar(l, f, values[lane]);
    } else if (sum != 0) {
        ++cohort_commits;
    }
}

void candidate_warp(Ledger& l, const Lane (&lanes)[32])
{
    std::uint32_t entry = 0, ones[32], bytes[32], inter[32];
    for (std::uint32_t i = 0; i < 32; ++i) {
        entry |= lanes[i].active ? 1U << i : 0U;
        ones[i] = 1;
        bytes[i] = lanes[i].bytes;
        inter[i] = lanes[i].intersection;
    }
    cohort(l, kSupportedAccessesField, entry, ones);
    cohort(l, kSupportedBytesField, entry, bytes);
    for (std::uint32_t c = 0; c <= static_cast<std::uint32_t>(LaneClass::ModeledFailed); ++c) {
        std::uint32_t mask = 0;
        for (std::uint32_t i = 0; i < 32; ++i)
            if (lanes[i].active && static_cast<std::uint32_t>(lanes[i].lane_class) == c)
                mask |= 1U << i;
        const auto fields = class_fields(static_cast<LaneClass>(c));
        for (int k = 0; k < 3; ++k) {
            cohort(l, fields.access_fields[k], mask, ones);
            cohort(l, fields.byte_fields[k], mask,
                   fields.byte_value_is_access_bytes ? bytes : inter);
        }
    }
    std::uint32_t requests = 0, translation = 0;
    for (std::uint32_t i = 0; i < 32; ++i) {
        if (lanes[i].active && lanes[i].request) requests |= 1U << i;
        if (lanes[i].active && lanes[i].translation_failed) translation |= 1U << i;
    }
    cohort(l, kServiceRequestsField, requests, ones);
    cohort(l, kTranslationFailedAccessesField, translation, ones);
    cohort(l, kTranslationFailedBytesField, translation, inter);
}

void reference_warp(Ledger& l, const Lane (&lanes)[32])
{
    using C = AccessAccountingCounters;
    for (const auto& lane : lanes)
        if (lane.active) scalar(l, field(&C::supported_accesses), 1);
    for (const auto& lane : lanes)
        if (lane.active) scalar(l, field(&C::supported_bytes), lane.bytes);
    for (std::uint32_t c = 0; c <= 6; ++c)
        for (const auto& lane : lanes)
            if (lane.active && static_cast<std::uint32_t>(lane.lane_class) == c)
                reference_lane(l, lane);
    for (const auto& lane : lanes)
        if (lane.active && lane.request) scalar(l, field(&C::service_requests), 1);
    for (const auto& lane : lanes)
        if (lane.active && lane.translation_failed)
            scalar(l, field(&C::translation_failed_accesses), 1);
    for (const auto& lane : lanes)
        if (lane.active && lane.translation_failed)
            scalar(l, field(&C::translation_failed_bytes), lane.intersection);
}

void random_warps()
{
    std::mt19937_64 random(20261218);
    for (int trial = 0; trial < 20000; ++trial) {
        Lane lanes[32];
        const bool uniform_class = trial % 3 == 0;
        const auto shared = static_cast<LaneClass>(random() % 7);
        for (auto& lane : lanes) {
            lane.active = trial % 5 == 0 ? (random() & 1) != 0 : true;
            lane.lane_class = uniform_class ? shared : static_cast<LaneClass>(random() % 7);
            const std::uint32_t sizes[] = {1, 2, 4, 8, 16, 4096, 0xffffffffU};
            lane.bytes = sizes[random() % 7];
            lane.intersection = static_cast<std::uint32_t>(random() % (std::uint64_t{lane.bytes} + 1));
            lane.request = (random() % 4) == 0;
            lane.translation_failed = (random() % 16) == 0;
        }
        Ledger reference(kFields, 0), candidate(kFields, 0);
        // Start some trials near saturation so the replay path runs.
        if (trial % 7 == 0) {
            for (std::size_t f = 0; f + 1 < kFields; ++f) {
                const std::uint64_t gaps[] = {0, 1, 5, 31, 4096, 1ULL << 33};
                reference[f] = candidate[f] = UINT64_MAX - gaps[random() % 6];
            }
        }
        reference_warp(reference, lanes);
        candidate_warp(candidate, lanes);
        bool same = true;
        for (std::size_t f = 0; f < kFields; ++f) same = same && reference[f] == candidate[f];
        CHECK(same);
        if (!same) {
            for (std::size_t f = 0; f < kFields; ++f)
                if (reference[f] != candidate[f])
                    std::fprintf(stderr, "  trial %d field %zu: reference %llu candidate %llu\n",
                                 trial, f, (unsigned long long)reference[f],
                                 (unsigned long long)candidate[f]);
            return;
        }
    }
}

// A full warp on one page: one commit per field instead of 32 adds, and the
// totals are 32 x the per-lane value.
void one_page_warp()
{
    Lane lanes[32];
    for (auto& lane : lanes)
        lane = {true, LaneClass::ModeledCompleted, 4, 4, false, false};
    lanes[0].request = true;  // the group leader issues the one request
    Ledger l(kFields, 0);
    cohort_commits = 0;
    candidate_warp(l, lanes);
    using C = AccessAccountingCounters;
    CHECK(l[field(&C::supported_accesses)] == 32);
    CHECK(l[field(&C::supported_bytes)] == 128);
    CHECK(l[field(&C::in_range_accesses)] == 32);
    CHECK(l[field(&C::service_completed_bytes)] == 128);
    CHECK(l[field(&C::service_requests)] == 1);
    CHECK(l[field(&C::counter_overflow)] == 0);
    // supported x2, in_range x2, admitted x2, completed x2, request x1
    CHECK(cohort_commits == 9);
}

void commit_under_interference()
{
    std::uint64_t word = 0;
    Atomic a{&word, {5, 9}};
    CHECK(try_commit(a, 8) == Commit::Committed);
    CHECK(word == 17);
    CHECK(a.attempts == 3);
    std::uint64_t full = UINT64_MAX - 3;
    Atomic b{&full};
    CHECK(try_commit(b, 4) == Commit::Fallback);
    CHECK(full == UINT64_MAX - 3);  // nothing written on fallback
    std::uint64_t zero = 23;
    Atomic z{&zero};
    CHECK(try_commit(z, 0) == Commit::Committed);
    CHECK(z.attempts == 0);
}

// Far from saturation a cohort total is added with one fetch_add (no
// compare-and-swap loop for the warps to retry): the counter cannot reach
// UINT64_MAX before the add lands, because fewer than 2^25 adds of at most
// 2^37 can be in flight at once.
void plain_add_bound()
{
    CHECK(can_fetch_add(0, 1));
    CHECK(can_fetch_add(kFetchAddLimit, 1ULL << 37));
    CHECK(!can_fetch_add(kFetchAddLimit + 1, 1));
    CHECK(!can_fetch_add(0, (1ULL << 37) + 1));
    CHECK(can_fetch_add(0, 32ULL * 0xffffffffULL));  // largest cohort total
    // The margin covers more concurrent adds than a GPU has threads.
    CHECK(UINT64_MAX - kFetchAddLimit > (1ULL << 25) * (1ULL << 37));
}

void field_map()
{
    using C = AccessAccountingCounters;
    CHECK(kOverflowField == field(&C::counter_overflow));
    CHECK(kServiceRequestsField == field(&C::service_requests));
    for (std::uint32_t c = 0; c <= 6; ++c) {
        const auto f = class_fields(static_cast<LaneClass>(c));
        for (int k = 0; k < 3; ++k) {
            CHECK(f.access_fields[k] != kOverflowField);
            CHECK((f.access_fields[k] == kNoField) == (f.byte_fields[k] == kNoField));
        }
    }
}
}  // namespace

int main()
{
    field_map();
    plain_add_bound();
    commit_under_interference();
    one_page_warp();
    random_warps();
    if (failures != 0) {
        std::printf("{\"status\":\"FAIL\",\"checks\":%d,\"failures\":%d}\n", checks, failures);
        return 1;
    }
    std::printf("{\"status\":\"PASS\",\"checks\":%d}\n", checks);
    return 0;
}