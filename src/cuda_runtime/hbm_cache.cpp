#include "hbm_cache.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace hbfsim::runtime {

HbmCache::HbmCache(std::vector<std::uint64_t> frame_addresses)
{
    frames_.reserve(frame_addresses.size());
    for (const auto address : frame_addresses) {
        if (address == 0 || address_to_frame_.contains(address)) {
            throw std::invalid_argument(
                "HBM cache frames must be nonzero and unique");
        }
        address_to_frame_.emplace(address, frames_.size());
        frames_.push_back(Frame{.address = address});
    }
    free_frames_ = frames_.size();
}

bool HbmCache::publish(std::uint64_t logical_page,
                       std::uint64_t frame_address)
{
    std::lock_guard lock(mutex_);
    const auto frame = address_to_frame_.find(frame_address);
    if (frame == address_to_frame_.end() ||
        frames_[frame->second].logical_page.has_value() ||
        frames_[frame->second].evicting ||
        page_to_frame_.contains(logical_page) ||
        evicting_pages_.contains(logical_page)) {
        return false;
    }
    auto& state = frames_[frame->second];
    state.logical_page = logical_page;
    state.referenced = true;
    state.dirty = false;
    page_to_frame_.emplace(logical_page, frame->second);
    --free_frames_;
    if (frame->second == free_hint_) {
        // The frame free_frame returned last (a reuse publishes into the
        // frame an eviction just freed): keep the scan from restarting there.
        ++free_hint_;
    }
    return true;
}

std::optional<std::uint64_t> HbmCache::resolve(
    std::uint64_t logical_page)
{
    std::lock_guard lock(mutex_);
    const auto found = page_to_frame_.find(logical_page);
    if (found == page_to_frame_.end()) {
        return std::nullopt;
    }
    auto& frame = frames_[found->second];
    frame.referenced = true;
    return frame.address;
}

std::optional<std::uint64_t> HbmCache::reclaim_eviction(
    std::uint64_t logical_page)
{
    std::lock_guard lock(mutex_);
    const auto evicting = evicting_pages_.find(logical_page);
    if (evicting == evicting_pages_.end() ||
        evicting->second >= frames_.size() ||
        page_to_frame_.contains(logical_page)) {
        return std::nullopt;
    }
    auto& frame = frames_[evicting->second];
    if (!frame.evicting || !frame.logical_page.has_value() ||
        *frame.logical_page != logical_page) {
        return std::nullopt;
    }
    const auto [resident, inserted] =
        page_to_frame_.emplace(logical_page, evicting->second);
    (void)resident;
    if (!inserted) {
        return std::nullopt;
    }
    evicting_pages_.erase(evicting);
    frame.evicting = false;
    frame.referenced = true;
    return frame.address;
}

bool HbmCache::mark_dirty(std::uint64_t logical_page)
{
    std::lock_guard lock(mutex_);
    const auto found = page_to_frame_.find(logical_page);
    if (found == page_to_frame_.end()) {
        return false;
    }
    auto& frame = frames_[found->second];
    frame.referenced = true;
    if (!frame.dirty) {
        frame.dirty = true;
        ++dirty_pages_;
    }
    return true;
}

std::size_t HbmCache::dirty_pages() const
{
    std::lock_guard lock(mutex_);
    return dirty_pages_;
}

std::optional<std::uint64_t> HbmCache::free_frame() const
{
    // The lowest free frame, as a scan from frame 0 finds it; frames below
    // free_hint_ are all in use, so the scan starts there (a fill of N frames
    // costs O(N) in total instead of O(N^2), and a full cache O(1) a call).
    std::lock_guard lock(mutex_);
    if (free_frames_ == 0) {
        return std::nullopt;  // a full pool: no scan
    }
    for (auto index = free_hint_; index < frames_.size(); ++index) {
        const auto& frame = frames_[index];
        if (!frame.logical_page.has_value() && !frame.evicting) {
            free_hint_ = index;
            return frame.address;
        }
    }
    free_hint_ = frames_.size();
    return std::nullopt;
}

std::optional<CacheEviction> HbmCache::begin_eviction()
{
    std::lock_guard lock(mutex_);
    return begin_eviction_locked(false, 0, 0, false);
}

std::optional<CacheEviction> HbmCache::begin_eviction_in_range(
    std::uint64_t first_page, std::uint64_t page_count, bool dirty_only)
{
    if (page_count == 0 ||
        first_page > std::numeric_limits<std::uint64_t>::max() - page_count) {
        return std::nullopt;
    }
    std::lock_guard lock(mutex_);
    return begin_eviction_locked(true, first_page, page_count, dirty_only);
}

std::optional<CacheEviction> HbmCache::begin_eviction_locked(
    bool range_limited, std::uint64_t first_page,
    std::uint64_t page_count, bool dirty_only)
{
    if (frames_.empty() || page_to_frame_.empty()) {
        return std::nullopt;
    }
    const auto last_page = first_page + page_count;
    const auto limit = frames_.size() * 2;
    for (std::size_t scanned = 0; scanned < limit; ++scanned) {
        const auto index = clock_hand_;
        clock_hand_ = (clock_hand_ + 1) % frames_.size();
        auto& frame = frames_[index];
        if (!frame.logical_page.has_value() || frame.evicting) {
            continue;
        }
        if ((range_limited &&
             (*frame.logical_page < first_page ||
              *frame.logical_page >= last_page)) ||
            (dirty_only && !frame.dirty)) {
            continue;
        }
        if (frame.referenced) {
            frame.referenced = false;
            continue;
        }
        if (evictable_ && !evictable_(*frame.logical_page, frame.address)) {
            continue;
        }
        const CacheEviction result{
            .logical_page = *frame.logical_page,
            .frame_address = frame.address,
            .generation = frame.generation,
            .dirty = frame.dirty,
        };
        const auto [reservation, inserted] =
            evicting_pages_.emplace(*frame.logical_page, index);
        (void)reservation;
        if (!inserted) {
            continue;
        }
        page_to_frame_.erase(*frame.logical_page);
        frame.evicting = true;
        frame.referenced = false;
        return result;
    }
    return std::nullopt;
}

void HbmCache::set_evictable(std::function<bool(std::uint64_t, std::uint64_t)> evictable)
{
    std::lock_guard lock(mutex_);
    evictable_ = std::move(evictable);
}

bool HbmCache::cancel_eviction(const CacheEviction& eviction)
{
    std::lock_guard lock(mutex_);
    const auto found = address_to_frame_.find(eviction.frame_address);
    if (found == address_to_frame_.end()) {
        return false;
    }
    auto& frame = frames_[found->second];
    if (!frame.evicting || frame.generation != eviction.generation ||
        !frame.logical_page.has_value() ||
        *frame.logical_page != eviction.logical_page ||
        frame.dirty != eviction.dirty ||
        evicting_pages_.find(eviction.logical_page) ==
            evicting_pages_.end() ||
        evicting_pages_.at(eviction.logical_page) != found->second ||
        page_to_frame_.contains(eviction.logical_page)) {
        return false;
    }
    const auto [resident, inserted] =
        page_to_frame_.emplace(eviction.logical_page, found->second);
    (void)resident;
    if (!inserted) {
        return false;
    }
    evicting_pages_.erase(eviction.logical_page);
    frame.evicting = false;
    frame.referenced = true;
    return true;
}

bool HbmCache::complete_eviction(const CacheEviction& eviction)
{
    std::lock_guard lock(mutex_);
    const auto found = address_to_frame_.find(eviction.frame_address);
    if (found == address_to_frame_.end()) {
        return false;
    }
    auto& frame = frames_[found->second];
    if (!frame.evicting || frame.generation != eviction.generation ||
        !frame.logical_page.has_value() ||
        *frame.logical_page != eviction.logical_page ||
        frame.dirty != eviction.dirty ||
        evicting_pages_.find(eviction.logical_page) ==
            evicting_pages_.end() ||
        evicting_pages_.at(eviction.logical_page) != found->second) {
        return false;
    }
    evicting_pages_.erase(eviction.logical_page);
    if (frame.dirty) {
        --dirty_pages_;
    }
    frame.logical_page.reset();
    frame.referenced = false;
    frame.dirty = false;
    frame.evicting = false;
    free_hint_ = std::min(free_hint_, found->second);
    ++free_frames_;
    ++frame.generation;
    if (frame.generation == 0) {
        ++frame.generation;
    }
    return true;
}

}  // namespace hbfsim::runtime