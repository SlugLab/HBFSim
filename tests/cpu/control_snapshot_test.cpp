// CPU test of the device range-table snapshot (control_snapshot.cuh).
//
// A snapshot built from a sorted range table must answer every lookup the
// way the table itself does (same range index, same successor overlap), for
// 10,000 random addresses per table plus every range edge and the envelope
// edges; any mismatch of alias, generation, magic, or an odd / zero / moved
// sequence must make the snapshot unusable so the helper falls back to the
// host-mapped table; and an access the envelope test calls "outside" must
// touch no range.
#include "control_snapshot.cuh"
#include "../../host_service/control_layout.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

namespace {
using hbfsim::device::ControlSnapshot;
using hbfsim::device::SharedRangeRecord;
namespace cs = hbfsim::device::control_snapshot;

int checks = 0, failures = 0;
void check(bool value, const char* what, int line)
{
    ++checks;
    if (!value) {
        ++failures;
        if (failures < 20)
            std::fprintf(stderr, "control_snapshot CHECK failed at line %d: %s\n", line, what);
    }
}
#define CHECK(x) check((x), #x, __LINE__)

static_assert(sizeof(hbfsim::device::ControlSnapshot) ==
              sizeof(hbfsim::host_service::ControlSnapshot));
static_assert(hbfsim::device::kDeviceStateBytes ==
              hbfsim::host_service::kDeviceStateBytes);
static_assert(hbfsim::device::kControlSnapshotMagic ==
              hbfsim::host_service::kControlSnapshotMagic);

std::vector<SharedRangeRecord> random_table(std::mt19937_64& random, std::uint32_t count)
{
    std::vector<SharedRangeRecord> table;
    std::uint64_t cursor = 0x7f0000000000ULL + (random() % 4096) * 4096;
    for (std::uint32_t i = 0; i < count; ++i) {
        cursor += (random() % 3) * 4096 * (1 + random() % 64);  // gaps, sometimes none
        SharedRangeRecord record{};
        record.base = cursor;
        record.length = 4096 * (1 + random() % 256) - (random() % 2) * 7;
        record.range_id = i + 1;
        record.mode = 1;
        record.permissions = 1;
        record.page_bytes = 4096;
        table.push_back(record);
        cursor += record.length;
    }
    return table;
}

void same_answers(const std::vector<SharedRangeRecord>& table, const ControlSnapshot& snapshot,
                  std::uint64_t address, std::uint32_t bytes, const cs::View& view)
{
    const auto count = static_cast<std::uint32_t>(table.size());
    const auto expected = hbfsim::device::find_range_index(table.data(), count, address);
    const auto actual = hbfsim::device::find_range_index(view.ranges, view.count, address);
    CHECK(expected == actual);
    if (expected != count && actual == expected) {
        CHECK(view.ranges[actual].base == table[expected].base &&
              view.ranges[actual].length == table[expected].length &&
              view.ranges[actual].range_id == table[expected].range_id);
    }
    const bool touches =
        hbfsim::device::span_touches_any_range(table.data(), count, address, bytes);
    CHECK(touches == hbfsim::device::span_touches_any_range(view.ranges, view.count,
                                                            address, bytes));
    if (cs::outside_envelope(view, address, bytes)) CHECK(!touches);
    (void)snapshot;
}

void lookups_match_the_table()
{
    std::mt19937_64 random(1218);
    for (std::uint32_t count : {0U, 1U, 2U, 7U, 64U, 1000U}) {
        const auto table = random_table(random, count);
        auto snapshot = std::make_unique<ControlSnapshot>();
        cs::build(*snapshot, table.data(), count, 0x1000, 9, 4);
        const auto view = cs::open(snapshot->head, *snapshot, 0x1000, 9);
        CHECK(view.usable);
        CHECK(view.count == count);
        CHECK(view.sequence == 4);
        if (count != 0) {
            CHECK(view.envelope_begin == table.front().base);
            CHECK(view.envelope_end == table.back().base + table.back().length);
        }
        std::vector<std::uint64_t> addresses;
        for (const auto& r : table) {
            for (std::uint64_t a : {r.base - 1, r.base, r.base + 1, r.base + r.length - 1,
                                    r.base + r.length, r.base + r.length + 1})
                addresses.push_back(a);
        }
        addresses.push_back(0);
        addresses.push_back(UINT64_MAX - 3);
        if (count != 0) {
            addresses.push_back(view.envelope_begin - 16);
            addresses.push_back(view.envelope_end);
        }
        const std::uint64_t low = count ? table.front().base - 65536 : 0;
        const std::uint64_t high = count ? table.back().base + table.back().length + 65536 : 1 << 20;
        for (int i = 0; i < 10000; ++i) addresses.push_back(low + random() % (high - low));
        for (auto address : addresses) {
            for (std::uint32_t bytes : {1U, 4U, 16U, 8192U})
                same_answers(table, *snapshot, address, bytes, view);
        }
    }
}

void mismatches_select_the_fallback()
{
    std::mt19937_64 random(7);
    const auto table = random_table(random, 5);
    auto s = std::make_unique<ControlSnapshot>();
    cs::build(*s, table.data(), 5, 0x2000, 3, 2);
    CHECK(cs::open(s->head, *s, 0x2000, 3).usable);
    CHECK(!cs::open(s->head, *s, 0x2040, 3).usable);   // other control region
    CHECK(!cs::open(s->head, *s, 0x2000, 4).usable);   // other generation
    CHECK(!cs::open(s->head, *s, 0x2000, 0).usable);   // unbound
    auto head = s->head;
    head.sequence = 3;                                  // writer in progress
    CHECK(!cs::open(head, *s, 0x2000, 3).usable);
    head.sequence = 0;                                  // never written
    CHECK(!cs::open(head, *s, 0x2000, 3).usable);
    head = s->head;
    head.magic = 0;
    CHECK(!cs::open(head, *s, 0x2000, 3).usable);
    head = s->head;
    head.range_count = hbfsim::device::kRangeCapacity + 1;
    CHECK(!cs::open(head, *s, 0x2000, 3).usable);
    // A zeroed allocation (fresh cudaMalloc + memset) is unusable.
    auto zero = std::make_unique<ControlSnapshot>();
    *zero = {};
    CHECK(!cs::open(zero->head, *zero, 0, 0).usable);
    // The read is kept only if the sequence did not move.
    const auto view = cs::open(s->head, *s, 0x2000, 3);
    CHECK(cs::still_valid(view, 2));
    CHECK(!cs::still_valid(view, 3));
    CHECK(!cs::still_valid(view, 4));
}

// The copy carries the control header's fixed fields, so the helper's
// per-request reads (latencies, bandwidth, time scale, flags, model) need
// not go to host memory.
void header_copy_travels_with_the_table()
{
    std::mt19937_64 random(17);
    const auto table = random_table(random, 3);
    hbfsim::device::SharedControlHeader header{};
    header.read_latency_ns = 12345;
    header.aggregate_bandwidth_bytes_per_s = 777;
    header.time_scale = 3;
    header.timing_model = 1;
    header.reserved0 = 5;
    auto s = std::make_unique<ControlSnapshot>();
    cs::build(*s, table.data(), 3, 0x80, 2, 6, &header);
    const auto view = cs::open(s->head, *s, 0x80, 2);
    CHECK(view.usable && view.header != nullptr);
    CHECK(view.header->read_latency_ns == 12345 && view.header->time_scale == 3 &&
          view.header->aggregate_bandwidth_bytes_per_s == 777 &&
          view.header->timing_model == 1 && view.header->reserved0 == 5);
    CHECK(view.header == &s->header);
}

void envelope_is_conservative()
{
    std::mt19937_64 random(99);
    for (int t = 0; t < 200; ++t) {
        const auto table = random_table(random, 1 + random() % 20);
        auto s = std::make_unique<ControlSnapshot>();
        cs::build(*s, table.data(), static_cast<std::uint32_t>(table.size()), 0x40, 1, 2);
        const auto view = cs::open(s->head, *s, 0x40, 1);
        for (int i = 0; i < 500; ++i) {
            const std::uint64_t address = view.envelope_begin - 100000 + random() % (view.envelope_end - view.envelope_begin + 200000);
            const std::uint32_t bytes = 1 + random() % 8192;
            if (cs::outside_envelope(view, address, bytes))
                CHECK(!hbfsim::device::span_touches_any_range(table.data(), static_cast<std::uint32_t>(table.size()), address, bytes));
        }
        // Edges: one byte below the first base and the end of the last range.
        CHECK(cs::outside_envelope(view, view.envelope_begin - 1, 1));
        CHECK(!cs::outside_envelope(view, view.envelope_begin - 1, 2));
        CHECK(cs::outside_envelope(view, view.envelope_end, 4));
        CHECK(!cs::outside_envelope(view, view.envelope_end - 1, 4));
    }
    // An empty table: every access is outside.
    auto s = std::make_unique<ControlSnapshot>();
    cs::build(*s, nullptr, 0, 0x40, 1, 2);
    CHECK(cs::outside_envelope(cs::open(s->head, *s, 0x40, 1), 12345, 4));
}
}  // namespace

int main()
{
    lookups_match_the_table();
    mismatches_select_the_fallback();
    envelope_is_conservative();
    header_copy_travels_with_the_table();
    if (failures) {
        std::printf("{\"status\":\"FAIL\",\"checks\":%d,\"failures\":%d}\n", checks, failures);
        return 1;
    }
    std::printf("{\"status\":\"PASS\",\"checks\":%d}\n", checks);
    return 0;
}