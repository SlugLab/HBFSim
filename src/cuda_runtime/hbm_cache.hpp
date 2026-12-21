#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hbfsim::runtime {

struct CacheEviction {
    std::uint64_t logical_page;
    std::uint64_t frame_address;
    std::uint64_t generation;
    bool dirty;
};

class HbmCache {
  public:
    explicit HbmCache(std::vector<std::uint64_t> frame_addresses);

    bool publish(std::uint64_t logical_page,
                 std::uint64_t frame_address);
    [[nodiscard]] std::optional<std::uint64_t> resolve(
        std::uint64_t logical_page);
    [[nodiscard]] std::optional<std::uint64_t> reclaim_eviction(
        std::uint64_t logical_page);
    bool mark_dirty(std::uint64_t logical_page);
    [[nodiscard]] std::size_t dirty_pages() const;
    [[nodiscard]] std::optional<std::uint64_t> free_frame() const;
    [[nodiscard]] std::optional<CacheEviction> begin_eviction();
    [[nodiscard]] std::optional<CacheEviction> begin_eviction_in_range(
        std::uint64_t first_page, std::uint64_t page_count,
        bool dirty_only);
    bool cancel_eviction(const CacheEviction& eviction);
    bool complete_eviction(const CacheEviction& eviction);
    // Optional veto of a victim (FAST capacity, src/cuda_runtime/capacity_fast.cpp):
    // called with the page and its frame before the frame is chosen; false
    // keeps the page resident and the clock moves on. Unset: every
    // unreferenced frame may be chosen. Called with the cache lock held.
    void set_evictable(std::function<bool(std::uint64_t, std::uint64_t)> evictable);

  private:
    struct Frame {
        std::uint64_t address;
        std::optional<std::uint64_t> logical_page;
        bool referenced{false};
        bool dirty{false};
        bool evicting{false};
        std::uint64_t generation{1};
    };

    [[nodiscard]] std::optional<CacheEviction> begin_eviction_locked(
        bool range_limited, std::uint64_t first_page,
        std::uint64_t page_count, bool dirty_only);

    mutable std::mutex mutex_;
    std::vector<Frame> frames_;
    std::unordered_map<std::uint64_t, std::size_t> page_to_frame_;
    std::unordered_map<std::uint64_t, std::size_t> evicting_pages_;
    std::unordered_map<std::uint64_t, std::size_t> address_to_frame_;
    std::size_t clock_hand_{0};
    std::size_t dirty_pages_{0};
    // Every frame below this index is in use (free_frame starts there), and
    // the number of free frames (neither holding a page nor evicting).
    mutable std::size_t free_hint_{0};
    std::size_t free_frames_{0};
    std::function<bool(std::uint64_t, std::uint64_t)> evictable_;
};

// A veto registered for the lifetime of this object: the destructor (or
// reset()) clears it, so the veto never calls into an owner that died first.
// The FAST capacity engine's veto lives in one of these, destroyed (and reset
// in release_context) before the engine (src/cuda_runtime/context.cpp).
// After the clear returns no veto call is running (set_evictable takes the
// cache lock, under which the veto is called).
class ScopedEvictionVeto {
  public:
    ScopedEvictionVeto() = default;
    ScopedEvictionVeto(HbmCache& cache,
                       std::function<bool(std::uint64_t, std::uint64_t)> veto)
        : cache_(&cache)
    {
        cache.set_evictable(std::move(veto));
    }
    ScopedEvictionVeto(const ScopedEvictionVeto&) = delete;
    ScopedEvictionVeto& operator=(const ScopedEvictionVeto&) = delete;
    ScopedEvictionVeto(ScopedEvictionVeto&& other) noexcept
        : cache_(std::exchange(other.cache_, nullptr))
    {
    }
    ScopedEvictionVeto& operator=(ScopedEvictionVeto&& other) noexcept
    {
        if (this != &other) {
            reset();
            cache_ = std::exchange(other.cache_, nullptr);
        }
        return *this;
    }
    ~ScopedEvictionVeto() { reset(); }
    void reset() noexcept
    {
        if (cache_ == nullptr) return;
        try {
            cache_->set_evictable({});
        } catch (...) {
        }
        cache_ = nullptr;
    }
    [[nodiscard]] bool active() const noexcept { return cache_ != nullptr; }

  private:
    HbmCache* cache_{nullptr};
};

}  // namespace hbfsim::runtime