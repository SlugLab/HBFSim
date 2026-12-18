#pragma once

// Device-memory copy of the range table (D2 of the device-helper fix,
// docs/perf/access-cost.md). The host builds it whenever the range table
// changes (src/cuda_runtime/context.cpp); the helper opens it with
// device-scope loads and uses it only while its sequence is even, unchanged
// over the read, and its control alias and generation match the module's.
// Everything else falls back to the host-mapped control region.

#include "hbf_device.cuh"

#include <cstdint>

#if defined(__CUDACC__)
#define HBFSIM_SNAPSHOT_HD __host__ __device__
#else
#define HBFSIM_SNAPSHOT_HD
#endif

namespace hbfsim::device::control_snapshot {

struct View {
    bool usable{false};
    std::uint64_t sequence{0};
    std::uint32_t count{0};
    const SharedRangeRecord* ranges{nullptr};
    const SharedControlHeader* header{nullptr};
    std::uint64_t envelope_begin{0};
    std::uint64_t envelope_end{0};
};

// Host side: a stable image of count sorted records and the control header
// with the given sequence (even, non-zero).
HBFSIM_SNAPSHOT_HD inline void build(ControlSnapshot& snapshot,
                                     const SharedRangeRecord* records,
                                     std::uint32_t count,
                                     std::uint64_t control_address,
                                     std::uint64_t generation,
                                     std::uint64_t sequence,
                                     const SharedControlHeader* header = nullptr)
{
    snapshot.head = {};
    snapshot.header = header != nullptr ? *header : SharedControlHeader{};
    snapshot.head.magic = kControlSnapshotMagic;
    snapshot.head.sequence = sequence;
    snapshot.head.control_address = control_address;
    snapshot.head.generation = generation;
    snapshot.head.range_count = count;
    std::uint64_t end = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
        snapshot.ranges[i] = records[i];
        const auto record_end = records[i].length > UINT64_MAX - records[i].base
                                    ? UINT64_MAX
                                    : records[i].base + records[i].length;
        end = record_end > end ? record_end : end;
    }
    snapshot.head.envelope_begin = count == 0 ? UINT64_MAX : records[0].base;
    snapshot.head.envelope_end = count == 0 ? 0 : end;
}

// head is the reader's copy of snapshot.head (sequence read first).
HBFSIM_SNAPSHOT_HD inline View open(const ControlSnapshotHead& head,
                                    const ControlSnapshot& snapshot,
                                    std::uint64_t control_address,
                                    std::uint64_t generation)
{
    View view{};
    if (head.magic != kControlSnapshotMagic || head.sequence == 0 ||
        (head.sequence & 1U) != 0 || control_address == 0 || generation == 0 ||
        head.control_address != control_address || head.generation != generation ||
        head.range_count > kRangeCapacity) {
        return view;
    }
    view.usable = true;
    view.sequence = head.sequence;
    view.count = head.range_count;
    view.ranges = snapshot.ranges;
    view.header = &snapshot.header;
    view.envelope_begin = head.envelope_begin;
    view.envelope_end = head.envelope_end;
    return view;
}

// The reader keeps what it read only if the sequence did not move.
HBFSIM_SNAPSHOT_HD inline bool still_valid(const View& view, std::uint64_t sequence_now)
{
    return view.usable && sequence_now == view.sequence;
}

// True when [address, address + bytes) cannot touch any range: it starts at
// or after the highest range end, or ends at or before the lowest base.
HBFSIM_SNAPSHOT_HD inline bool outside_envelope(const View& view,
                                                std::uint64_t address,
                                                std::uint32_t bytes)
{
    if (!view.usable) return false;
    if (view.count == 0) return true;
    if (address >= view.envelope_end) return true;
    const auto end = bytes > UINT64_MAX - address ? UINT64_MAX : address + bytes;
    return end <= view.envelope_begin;
}

}  // namespace hbfsim::device::control_snapshot

#undef HBFSIM_SNAPSHOT_HD