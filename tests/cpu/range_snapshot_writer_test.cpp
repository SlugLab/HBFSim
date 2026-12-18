// CPU test of the range table's device-copy writer (D2 of the device-helper
// fix). The device copy may be used only while it equals the shared table:
// every change must first mark it as being rewritten (stable == false),
// before the shared table moves, and then publish the table as it is now;
// a change whose marking fails must not happen at all.
#include <hbfsim/api.h>

#include "../../src/cuda_runtime/range_table.hpp"
#include "../../src/host_service/control_layout.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
int failures = 0;
#define CHECK(x)                                                                 \
    do {                                                                         \
        if (!(x)) {                                                              \
            ++failures;                                                          \
            std::fprintf(stderr, "range snapshot CHECK failed at line %d: %s\n", \
                         __LINE__, #x);                                          \
        }                                                                        \
    } while (false)

using hbfsim::host_service::SharedRangeRecord;

struct Event {
    bool stable;
    std::uint32_t shared_count;  // range_count of the shared table at the call
    std::vector<std::uint64_t> bases;  // records handed over (stable only)
};

struct Writer {
    hbfsim::host_service::ControlView* control;
    std::vector<Event> events;
    bool fail_begin{false};
    bool fail_publish{false};
};

bool write(void* opaque, const SharedRangeRecord* records, std::uint32_t count,
           bool stable) noexcept
{
    auto& w = *static_cast<Writer*>(opaque);
    Event e{stable, w.control->header()->range_count, {}};
    for (std::uint32_t i = 0; stable && i < count; ++i) e.bases.push_back(records[i].base);
    w.events.push_back(e);
    return stable ? !w.fail_publish : !w.fail_begin;
}

int commit(const SharedRangeRecord&, hbfsim::runtime::PublishRange publish, void* state,
           void*) noexcept
{
    publish(state);
    return HBFSIM_OK;
}

int reject(const SharedRangeRecord&, hbfsim::runtime::PublishRange, void*, void*) noexcept
{
    return HBFSIM_IO_ERROR;
}

hbfsim_range_options timing()
{
    return {.mode = HBFSIM_RANGE_MODE_TIMING,
            .permissions = HBFSIM_RANGE_READ_WRITE,
            .cache_policy = HBFSIM_CACHE_POLICY_NONE,
            .stream_id = 0};
}
}  // namespace

int main()
{
    constexpr std::uint32_t ring = 8;
    const auto bytes = hbfsim::host_service::control_region_bytes(ring);
    void* storage = nullptr;
    if (::posix_memalign(&storage, 64, bytes) != 0) return 1;
    hbfsim::host_service::ControlView control(storage, bytes);
    if (!control.initialize(ring)) return 1;
    hbfsim::runtime::RangeTable ranges(control, 4096, 1ULL << 30);
    Writer w{&control};

    // Installing the writer publishes the current (empty) table.
    CHECK(ranges.set_snapshot_writer(write, &w));
    CHECK(w.events.size() == 2 && !w.events[0].stable && w.events[1].stable &&
          w.events[1].bases.empty());

    // add: mark before the shared table changes, publish the new table after.
    w.events.clear();
    CHECK(ranges.add(0x3000, 0x1000, timing(), commit, nullptr) == HBFSIM_OK);
    CHECK(ranges.add(0x1000, 0x1000, timing(), commit, nullptr) == HBFSIM_OK);
    CHECK(w.events.size() == 4);
    CHECK(!w.events[0].stable && w.events[0].shared_count == 0);
    CHECK(w.events[1].stable && w.events[1].shared_count == 1 &&
          w.events[1].bases == std::vector<std::uint64_t>{0x3000});
    CHECK(!w.events[2].stable && w.events[2].shared_count == 1);
    CHECK(w.events[3].stable && w.events[3].shared_count == 2 &&
          (w.events[3].bases == std::vector<std::uint64_t>{0x1000, 0x3000}));

    // A rejected add republishes the unchanged table.
    w.events.clear();
    CHECK(ranges.add(0x5000, 0x1000, timing(), reject, nullptr) != HBFSIM_OK);
    CHECK(w.events.size() == 2 && w.events[1].stable && w.events[1].bases.size() == 2);

    // If the copy cannot be marked, the table must not change.
    w.events.clear();
    w.fail_begin = true;
    CHECK(ranges.add(0x7000, 0x1000, timing(), commit, nullptr) == HBFSIM_CUDA_ERROR);
    CHECK(ranges.size() == 2 && control.header()->range_count == 2);
    CHECK(ranges.remove(0x1000, commit, nullptr) == HBFSIM_CUDA_ERROR);
    CHECK(ranges.size() == 2);
    w.fail_begin = false;

    // remove: same order.
    w.events.clear();
    CHECK(ranges.remove(0x1000, commit, nullptr) == HBFSIM_OK);
    CHECK(w.events.size() == 2);
    CHECK(!w.events[0].stable && w.events[0].shared_count == 2);
    CHECK(w.events[1].stable && w.events[1].shared_count == 1 &&
          w.events[1].bases == std::vector<std::uint64_t>{0x3000});

    // A failed publish does not fail the change (the copy stays marked and the
    // helper uses the shared table).
    w.fail_publish = true;
    CHECK(ranges.add(0x9000, 0x1000, timing(), commit, nullptr) == HBFSIM_OK);
    CHECK(ranges.size() == 2);

    std::free(storage);
    if (failures) {
        std::printf("{\"status\":\"FAIL\",\"failures\":%d}\n", failures);
        return 1;
    }
    std::puts("{\"status\":\"PASS\"}");
    return 0;
}
