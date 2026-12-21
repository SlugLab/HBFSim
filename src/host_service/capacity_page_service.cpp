#include "capacity_page_service.hpp"

#include <limits>
#include <utility>
#include <vector>

namespace hbfsim::host_service {

// HBFSIM_FIX_CAPACITY_PROGRAM_CARRY in CMake; 0 reproduces the accounting in
// which a failed fill after a dirty eviction drops that eviction's Program.
#ifndef HBFSIM_CAPACITY_PROGRAM_CARRY
#define HBFSIM_CAPACITY_PROGRAM_CARRY 1
#endif

namespace {

constexpr bool kCarryPrograms = HBFSIM_CAPACITY_PROGRAM_CARRY != 0;

RequestStatus checked_status(RequestStatus status)
{
    return status == RequestStatus::Pending ||
                   status > RequestStatus::DaemonLost
               ? RequestStatus::IoError
               : status;
}

}  // namespace

CapacityPageService::CapacityPageService(CapacityBackingIo backing,
                                         runtime::HbmCache& cache,
                                         std::size_t page_bytes,
                                         CapacityFrameIo frame_io,
                                         bool enable_stats,
                                         CapacityProgramObligationTable* obligations)
    : backing_(std::move(backing)), cache_(cache), page_bytes_(page_bytes),
      frame_io_(std::move(frame_io)), stats_enabled_(enable_stats),
      obligations_(obligations)
{
    if (page_bytes_ == 0 || !backing_.read_page || !backing_.write_page ||
        !backing_.flush || !frame_io_.host_to_frame ||
        !frame_io_.frame_to_host) {
        throw std::invalid_argument(
            "invalid capacity page service configuration");
    }
}

CapacityPageService::CapacityPageService(BackingStore& backing,
                                         runtime::HbmCache& cache,
                                         std::size_t page_bytes,
                                         CapacityFrameIo frame_io,
                                         bool enable_stats)
    : CapacityPageService(
          {
              .read_page = [&backing](std::uint64_t page,
                                      std::size_t bytes) {
                  return RoutedPage{.status = RequestStatus::Ready,
                                    .range_id = 1,
                                    .bytes = backing.read_page(page, bytes)};
              },
              .write_page = [&backing](std::uint64_t page,
                                       std::size_t bytes,
                                       std::span<const std::byte> data) {
                  backing.write_page(
                      page, bytes,
                      std::vector<std::byte>(data.begin(), data.end()));
                  return RequestStatus::Ready;
              },
              .flush = [&backing] {
                  backing.flush();
                  return RequestStatus::Ready;
              },
          },
          cache, page_bytes, std::move(frame_io), enable_stats)
{}

RequestStatus CapacityPageService::writeback(
    const runtime::CacheEviction& eviction)
{
    std::vector<std::byte> page;
    try {
        page.resize(page_bytes_);
    } catch (...) {
        return RequestStatus::IoError;
    }
    try {
        if (!frame_io_.frame_to_host(eviction.frame_address, page)) {
            return RequestStatus::CopyError;
        }
        if (stats_enabled_) ++stats_.successful_d2h_readback_pages;
        if (stats_enabled_) stats_.successful_d2h_readback_bytes += page_bytes_;
    } catch (...) {
        return RequestStatus::CopyError;
    }
    try {
        const auto status = checked_status(
            backing_.write_page(eviction.logical_page, page_bytes_, page));
        if (status == RequestStatus::Ready) {
            if (stats_enabled_) ++stats_.successful_backing_write_pages;
            if (stats_enabled_) stats_.successful_backing_write_bytes += page_bytes_;
        }
        return status;
    } catch (...) {
        return RequestStatus::IoError;
    }
}

void CapacityPageService::attach_carried_program(CapacityMediaPlan& media)
{
    if (carried_programs_.empty() ||
        (media.flags & CapacityMediaProgram) != 0) {
        return;
    }
    const auto carried = carried_programs_.front();
    carried_programs_.erase(carried_programs_.begin());
    media.flags |= CapacityMediaProgram;
    media.program_page = carried.page;
    media.program_range_id = carried.range_id;
}

CapacityResolveResult CapacityPageService::resolve(
    std::uint64_t logical_page, std::uint32_t operation)
{
    return resolve_impl(logical_page, operation, nullptr);
}

CapacityResolveResult CapacityPageService::resolve(
    std::uint64_t logical_page, std::uint32_t operation,
    const ResolveOrigin& origin)
{
    return resolve_impl(logical_page, operation, &origin);
}

CapacityResolveResult CapacityPageService::resolve_impl(
    std::uint64_t logical_page, std::uint32_t operation,
    const ResolveOrigin* origin)
{
    std::lock_guard lock(mutex_);
    if (obligations_ && (!origin || obligations_->header()->fault.load())) {
        return {.status = RequestStatus::IoError};
    }
    std::optional<ProgramObligationKey> obligation;
    struct ProducerExit {
        CapacityProgramObligationTable* table;
        std::optional<ProgramObligationKey>& key;
        ~ProducerExit() { if (table && key) table->producer_done(*key); }
    } producer_exit{obligations_, obligation};
    if (stats_enabled_) ++stats_.service_resolve_calls;
    if (operation > 1) {
        return {.status = RequestStatus::Unsupported};
    }
    if (const auto resident = cache_.resolve(logical_page); resident) {
        if (stats_enabled_) ++stats_.service_resident_hits;
        if (operation == 1 && !cache_.mark_dirty(logical_page)) {
            return {.status = RequestStatus::IoError};
        }
        if (stats_enabled_) ++stats_.service_ready_results;
        CapacityMediaPlan carried{};
        attach_carried_program(carried);
        return {.status = RequestStatus::Ready,
                .frame_address = *resident,
                .media = carried};
    }
    if (const auto reclaimed = cache_.reclaim_eviction(logical_page);
        reclaimed) {
        if (stats_enabled_) ++stats_.service_reclaimed_hits;
        if (operation == 1 && !cache_.mark_dirty(logical_page)) {
            return {.status = RequestStatus::IoError};
        }
        if (stats_enabled_) ++stats_.service_ready_results;
        CapacityMediaPlan carried{};
        attach_carried_program(carried);
        return {.status = RequestStatus::Ready,
                .frame_address = *reclaimed,
                .media = carried};
    }

    if (stats_enabled_) ++stats_.service_misses;
    CapacityMediaPlan media{.flags = CapacityMediaRead};
    // Once a dirty victim has been written back, every return below either
    // hands its Program on in the result or leaves it to carried_programs_.
    struct ProgramCarry {
        std::vector<CarriedProgram>& carried;
        CapacityMediaPlan& media;
        bool armed{false};
        ~ProgramCarry()
        {
            if (!armed) return;
            try {
                carried.push_back({.range_id = media.program_range_id,
                                   .page = media.program_page});
            } catch (...) {
            }
        }
    } program_carry{carried_programs_, media};
    auto frame = cache_.free_frame();
    if (!frame.has_value()) {
        auto eviction = cache_.begin_eviction();
        if (!eviction.has_value()) {
            return {.status = RequestStatus::IoError};
        }
        if (eviction->dirty) {
            const auto victim_range =
                resident_range_ids_.find(eviction->logical_page);
            if (victim_range == resident_range_ids_.end() ||
                victim_range->second == 0) {
                (void)cache_.cancel_eviction(*eviction);
                return {.status = RequestStatus::IoError};
            }
            if (obligations_) {
                obligation = obligations_->reserve(*origin, victim_range->second,
                    eviction->logical_page, static_cast<std::uint32_t>(page_bytes_));
                if (!obligation) {
                    (void)cache_.cancel_eviction(*eviction);
                    return {.status = RequestStatus::IoError};
                }
            }
            const auto status = writeback(*eviction);
            if (status != RequestStatus::Ready) {
                if (obligation) {
                    (void)obligations_->cancel_reserved(*obligation);
                    obligation.reset();
                }
                (void)cache_.cancel_eviction(*eviction);
                return {.status = status};
            }
            // The independent record owns the origin after reserve. A reused
            // handoff must never veto this commit after backing success.
            if (obligation && !obligations_->commit(*obligation)) {
                obligations_->mark_unknown(*obligation, ProgramFailure::Identity);
                return {.status = RequestStatus::IoError};
            }
            media.flags |= CapacityMediaProgram;
            media.program_page = eviction->logical_page;
            media.program_range_id = victim_range->second;
            program_carry.armed = kCarryPrograms && !obligations_;
        }
        if (!cache_.complete_eviction(*eviction)) {
            return {.status = RequestStatus::IoError};
        }
        if (stats_enabled_) {
            ++stats_.successful_resolve_evictions;
        }
        resident_range_ids_.erase(eviction->logical_page);
        frame = eviction->frame_address;
    }

    std::vector<std::byte> page;
    std::uint32_t range_id = 0;
    try {
        auto routed = backing_.read_page(logical_page, page_bytes_);
        if (routed.status != RequestStatus::Ready) {
            return {.status = checked_status(routed.status)};
        }
        if (routed.bytes.size() != page_bytes_) {
            return {.status = RequestStatus::IoError};
        }
        if (routed.range_id == 0) {
            return {.status = RequestStatus::IoError};
        }
        range_id = routed.range_id;
        page = std::move(routed.bytes);
        if (stats_enabled_) ++stats_.successful_backing_read_pages;
        if (stats_enabled_) stats_.successful_backing_read_bytes += page_bytes_;
    } catch (...) {
        return {.status = RequestStatus::IoError};
    }
    try {
        if (!frame_io_.host_to_frame(*frame, page)) {
            return {.status = RequestStatus::CopyError};
        }
        if (stats_enabled_) ++stats_.successful_h2d_fill_pages;
        if (stats_enabled_) stats_.successful_h2d_fill_bytes += page_bytes_;
    } catch (...) {
        return {.status = RequestStatus::CopyError};
    }
    try {
        const auto [entry, inserted] =
            resident_range_ids_.emplace(logical_page, range_id);
        (void)entry;
        if (!inserted) {
            return {.status = RequestStatus::IoError};
        }
    } catch (...) {
        return {.status = RequestStatus::IoError};
    }
    if (!cache_.publish(logical_page, *frame)) {
        resident_range_ids_.erase(logical_page);
        return {.status = RequestStatus::IoError};
    }
    if (operation == 1 && !cache_.mark_dirty(logical_page)) {
        return {.status = RequestStatus::IoError};
    }
    if (stats_enabled_) ++stats_.service_ready_results;
    program_carry.armed = false;
    if (!obligations_) attach_carried_program(media);
    return {.status = RequestStatus::Ready,
            .frame_address = *frame,
            .media = media,
            .obligation = obligation};
}

CapacityPageServiceStats CapacityPageService::stats()
{
    std::lock_guard lock(mutex_);
    return stats_;
}

RequestStatus CapacityPageService::flush()
{
    std::lock_guard lock(mutex_);
    bool synchronized = false;
    while (cache_.dirty_pages() != 0) {
        auto eviction = cache_.begin_eviction();
        if (!eviction.has_value()) {
            return RequestStatus::IoError;
        }
        if (eviction->dirty) {
            const auto status = writeback(*eviction);
            if (status != RequestStatus::Ready) {
                (void)cache_.cancel_eviction(*eviction);
                return status;
            }
            try {
                const auto status = checked_status(backing_.flush());
                if (status != RequestStatus::Ready) {
                    (void)cache_.cancel_eviction(*eviction);
                    return status;
                }
                synchronized = true;
            } catch (...) {
                (void)cache_.cancel_eviction(*eviction);
                return RequestStatus::IoError;
            }
        }
        if (!cache_.complete_eviction(*eviction)) {
            return RequestStatus::IoError;
        }
        resident_range_ids_.erase(eviction->logical_page);
    }
    try {
        if (!synchronized) {
            return checked_status(backing_.flush());
        }
        return RequestStatus::Ready;
    } catch (...) {
        return RequestStatus::IoError;
    }
}

RequestStatus CapacityPageService::flush(
    const ModelProgram& model_program,
    std::optional<std::uint32_t> range_id)
{
    if (!model_program || (range_id.has_value() && *range_id == 0)) {
        return RequestStatus::IoError;
    }
    std::unique_lock lock(mutex_);
    std::vector<std::uint64_t> candidates;
    try {
        candidates.reserve(resident_range_ids_.size());
        for (const auto& [page, resident_range] : resident_range_ids_) {
            if (!range_id.has_value() || resident_range == *range_id) {
                candidates.push_back(page);
            }
        }
    } catch (...) {
        return RequestStatus::IoError;
    }

    bool synchronized = false;
    // Only dirty pages are written back. With none, every
    // begin_eviction_in_range below would return nothing after scanning the
    // whole clock (it skips clean frames before any other check, so the scan
    // changes nothing), which costs resident pages x frames steps: hours for
    // a full pool of 524,288 frames.
    if (cache_.dirty_pages() == 0) {
        candidates.clear();
    }
    for (const auto page : candidates) {
        auto eviction = cache_.begin_eviction_in_range(page, 1, true);
        if (!eviction.has_value()) {
            continue;
        }
        const auto resident = resident_range_ids_.find(page);
        if (resident == resident_range_ids_.end() || resident->second == 0) {
            (void)cache_.cancel_eviction(*eviction);
            return RequestStatus::IoError;
        }
        const auto resident_range = resident->second;
        auto status = writeback(*eviction);
        if (status != RequestStatus::Ready) {
            (void)cache_.cancel_eviction(*eviction);
            return status;
        }
        lock.unlock();
        try {
            status = checked_status(model_program(resident_range, page));
        } catch (...) {
            status = RequestStatus::IoError;
        }
        lock.lock();
        if (status != RequestStatus::Ready) {
            (void)cache_.cancel_eviction(*eviction);
            return status;
        }
        try {
            status = checked_status(backing_.flush());
        } catch (...) {
            status = RequestStatus::IoError;
        }
        if (status != RequestStatus::Ready) {
            (void)cache_.cancel_eviction(*eviction);
            return status;
        }
        const auto current_resident = resident_range_ids_.find(page);
        if (current_resident == resident_range_ids_.end() ||
            current_resident->second != resident_range) {
            (void)cache_.cancel_eviction(*eviction);
            return RequestStatus::IoError;
        }
        if (!cache_.complete_eviction(*eviction)) {
            return RequestStatus::IoError;
        }
        resident_range_ids_.erase(current_resident);
        synchronized = true;
    }
    // Programs carried from failed requests: their pages already reached the
    // backing store, so only the modeled Program is left to hand on.
    std::vector<CarriedProgram> carried;
    try {
        for (auto it = carried_programs_.begin(); it != carried_programs_.end();) {
            if (!range_id.has_value() || it->range_id == *range_id) {
                carried.push_back(*it);
                it = carried_programs_.erase(it);
            } else {
                ++it;
            }
        }
    } catch (...) {
        carried_programs_.insert(carried_programs_.begin(), carried.begin(),
                                 carried.end());
        return RequestStatus::IoError;
    }
    for (std::size_t index = 0; index < carried.size(); ++index) {
        lock.unlock();
        RequestStatus status = RequestStatus::IoError;
        try {
            status = checked_status(
                model_program(carried[index].range_id, carried[index].page));
        } catch (...) {
        }
        lock.lock();
        if (status != RequestStatus::Ready) {
            try {
                carried_programs_.insert(carried_programs_.begin(),
                                         carried.begin() + index, carried.end());
            } catch (...) {
            }
            return status;
        }
    }
    if (synchronized) {
        return RequestStatus::Ready;
    }
    try {
        return checked_status(backing_.flush());
    } catch (...) {
        return RequestStatus::IoError;
    }
}

RequestStatus CapacityPageService::flush(std::uint64_t first_page,
                                         std::uint64_t page_count)
{
    if (page_count == 0 ||
        first_page > std::numeric_limits<std::uint64_t>::max() - page_count) {
        return RequestStatus::IoError;
    }
    std::lock_guard lock(mutex_);
    return flush_range(first_page, page_count);
}

RequestStatus CapacityPageService::flush_range(std::uint64_t first_page,
                                               std::uint64_t page_count)
{
    bool synchronized = false;
    for (;;) {
        auto eviction =
            cache_.begin_eviction_in_range(first_page, page_count, true);
        if (!eviction.has_value()) {
            break;
        }
        const auto status = writeback(*eviction);
        if (status != RequestStatus::Ready) {
            (void)cache_.cancel_eviction(*eviction);
            return status;
        }
        try {
            const auto flush_status = checked_status(backing_.flush());
            if (flush_status != RequestStatus::Ready) {
                (void)cache_.cancel_eviction(*eviction);
                return flush_status;
            }
            synchronized = true;
        } catch (...) {
            (void)cache_.cancel_eviction(*eviction);
            return RequestStatus::IoError;
        }
        if (!cache_.complete_eviction(*eviction)) {
            return RequestStatus::IoError;
        }
        resident_range_ids_.erase(eviction->logical_page);
    }
    if (synchronized) {
        return RequestStatus::Ready;
    }
    try {
        return checked_status(backing_.flush());
    } catch (...) {
        return RequestStatus::IoError;
    }
}

}  // namespace hbfsim::host_service