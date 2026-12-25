#pragma once

#include "../host_service/control_layout.hpp"

#include <hbfsim/api.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace hbfsim::runtime {

enum class RangeLookupKind { Outside, Matched, CrossesBoundary };

struct RangeLookup {
    RangeLookupKind kind{RangeLookupKind::Outside};
    const host_service::SharedRangeRecord* record{nullptr};
};

using PublishRange = void (*)(void* state) noexcept;

// Keeps a copy of the table in device memory (the device helper's snapshot,
// src/cuda_runtime/device/control_snapshot.cuh). stable == false marks the
// copy as being rewritten, so the helper stops using it; stable == true
// writes records[0, count) and marks it current. Returns false on failure.
using SnapshotWriter = bool (*)(void* state,
                                const host_service::SharedRangeRecord* records,
                                std::uint32_t count, bool stable) noexcept;
using RangePublishTransaction = int (*)(
    const host_service::SharedRangeRecord& record, PublishRange publish,
    void* publish_state, void* transaction_state) noexcept;

class RangeTable {
  public:
    RangeTable(host_service::ControlView control,
               std::uint32_t page_bytes,
               std::uint64_t media_capacity_bytes,
               std::uint32_t media_page_bytes = 0) noexcept;  // 0: page_bytes

    int add(std::uintptr_t base, std::size_t length,
            const hbfsim_range_options& options,
            RangePublishTransaction transaction,
            void* transaction_state) noexcept;

    int remove(std::uintptr_t base, RangePublishTransaction transaction,
               void* transaction_state) noexcept;

    // Installs the writer and publishes the current table through it.
    bool set_snapshot_writer(SnapshotWriter writer, void* state) noexcept;

    [[nodiscard]] RangeLookup lookup(std::uintptr_t address,
                                     std::uint32_t bytes) const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;

  private:
    host_service::ControlView control_;
    std::uint32_t page_bytes_;        // one read request
    std::uint32_t media_page_bytes_;  // ranges start on a page of the media
    std::uint64_t media_capacity_bytes_;
    std::uint64_t next_file_offset_{0};
    std::uint32_t next_range_id_{1};
    std::size_t count_{0};
    mutable std::mutex mutex_;
    std::vector<host_service::SharedRangeRecord> records_;
    SnapshotWriter snapshot_writer_{nullptr};
    void* snapshot_state_{nullptr};

    // Before the shared table changes: the device copy must stop being used.
    bool snapshot_begin_change() noexcept;
    // After it changed (or did not): publish the table as it is now.
    void snapshot_publish() noexcept;
};

}  // namespace hbfsim::runtime