#pragma once

#include "backing_store.hpp"
#include "capacity_backing_router.hpp"
#include "control_layout.hpp"
#include "capacity_program_obligations.hpp"

#include "../cuda_runtime/hbm_cache.hpp"

#include <hbfsim/protocol.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace hbfsim::host_service {

struct CapacityFrameIo {
    std::function<bool(std::uint64_t, std::span<const std::byte>)>
        host_to_frame;
    std::function<bool(std::uint64_t, std::span<std::byte>)>
        frame_to_host;
};

struct CapacityResolveResult {
    RequestStatus status{RequestStatus::IoError};
    std::uint64_t frame_address{0};
    CapacityMediaPlan media;
    std::optional<ProgramObligationKey> obligation;
};

// These counters cover CapacityPageService host resolution only. Device
// resident fast paths may bypass this service and are deliberately not
// inferred from total device loads.
struct CapacityPageServiceStats {
    std::uint64_t service_resolve_calls{0};
    std::uint64_t service_resident_hits{0};
    std::uint64_t service_reclaimed_hits{0};
    std::uint64_t service_misses{0};
    std::uint64_t successful_backing_read_pages{0};
    std::uint64_t successful_backing_read_bytes{0};
    std::uint64_t successful_h2d_fill_pages{0};
    std::uint64_t successful_h2d_fill_bytes{0};
    std::uint64_t successful_resolve_evictions{0};
    std::uint64_t service_ready_results{0};
    std::uint64_t successful_d2h_readback_pages{0};
    std::uint64_t successful_d2h_readback_bytes{0};
    std::uint64_t successful_backing_write_pages{0};
    std::uint64_t successful_backing_write_bytes{0};
};

struct CapacityBackingIo {
    std::function<RoutedPage(std::uint64_t, std::size_t)> read_page;
    std::function<RequestStatus(std::uint64_t, std::size_t,
                                std::span<const std::byte>)>
        write_page;
    std::function<RequestStatus()> flush;
};

class CapacityPageService {
  public:
    using ModelProgram =
        std::function<RequestStatus(std::uint32_t, std::uint64_t)>;

    CapacityPageService(CapacityBackingIo backing, runtime::HbmCache& cache,
                        std::size_t page_bytes, CapacityFrameIo frame_io,
                        bool enable_stats = false,
                        CapacityProgramObligationTable* obligations = nullptr);
    CapacityPageService(BackingStore& backing, runtime::HbmCache& cache,
                        std::size_t page_bytes, CapacityFrameIo frame_io,
                        bool enable_stats = false);

    CapacityResolveResult resolve(std::uint64_t logical_page,
                                  std::uint32_t operation);
    CapacityResolveResult resolve(std::uint64_t logical_page,
                                  std::uint32_t operation,
                                  const ResolveOrigin& origin);
    CapacityProgramObligationTable* obligations() const noexcept { return obligations_; }
    RequestStatus flush();
    RequestStatus flush(
        const ModelProgram& model_program,
        std::optional<std::uint32_t> range_id = std::nullopt);
    RequestStatus flush(std::uint64_t first_page,
                        std::uint64_t page_count);
    [[nodiscard]] CapacityPageServiceStats stats();

  private:
    CapacityResolveResult resolve_impl(std::uint64_t logical_page,
        std::uint32_t operation, const ResolveOrigin* origin);
    RequestStatus writeback(const runtime::CacheEviction& eviction);
    RequestStatus flush_range(std::uint64_t first_page,
                              std::uint64_t page_count);

    CapacityBackingIo backing_;
    runtime::HbmCache& cache_;
    std::size_t page_bytes_;
    CapacityFrameIo frame_io_;
    bool stats_enabled_{false};
    std::unordered_map<std::uint64_t, std::uint32_t> resident_range_ids_;
    CapacityPageServiceStats stats_;
    std::mutex mutex_;
    CapacityProgramObligationTable* obligations_{nullptr};
    // Programs of dirty evictions whose backing write succeeded but whose
    // request then failed before it could hand the Program on (a failed
    // fill, copy or publish).  The next result that carries no Program of
    // its own takes one, and a modeling flush takes the rest, so the modeled
    // NAND time of the write-back is not lost.  Unused with an obligation
    // table, which records such Programs itself.
    struct CarriedProgram {
        std::uint32_t range_id{0};
        std::uint64_t page{0};
    };
    std::vector<CarriedProgram> carried_programs_;
    void attach_carried_program(CapacityMediaPlan& media);
};

}  // namespace hbfsim::host_service
