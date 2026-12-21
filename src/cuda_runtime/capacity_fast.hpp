#pragma once

// FAST capacity, host engine (include/hbfsim/fast_capacity.hpp): owns the
// capacity area, the device page table and touch words, and the host-mapped
// miss mailbox; a thread answers misses through a resolver (the capacity page
// service) and the engine vetoes frame reuse while any launch may still hold the frame.

#include <hbfsim/fast_capacity.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>
#include <vector>

namespace hbfsim::runtime {

struct FastCapacityStats {
    std::uint64_t requests{0};       // mailbox requests answered
    std::uint64_t failures{0};       // answered without a frame (the kernel traps)
    std::uint64_t invalidations{0};  // entries cleared for a frame reuse
    std::uint64_t vetoes{0};         // frame reuses refused (page in use)
    std::uint64_t device_misses{0};  // __hbfsim_capacity_miss calls (device counter)
    std::uint64_t hull_pages{0};
    std::uint64_t shadow_reuses{0};    // reuses allowed without a device access (entry known empty)
    std::uint64_t prefill_retries{0};  // prefill resolves repeated after an invalidation
    std::uint64_t gap_answers{0};      // misses of a page between capacity ranges (address kept)
};

class FastCapacity {
  public:
    // Frame address of a global logical page (the page is resident after the
    // call), none on failure. Called on the engine's thread.
    using Resolve = std::function<std::optional<std::uint64_t>(std::uint64_t)>;
    struct Options {
        std::uintptr_t cuda_context{0};  // CUcontext the engine's thread uses
        std::uint64_t page_bytes{0};
        std::uint64_t timeout_ns{0};     // a device miss traps after this long
        std::uint32_t slots{fast_capacity::kMailboxSlots};
    };

    // nullptr when CUDA is unavailable or an allocation fails.
    static std::unique_ptr<FastCapacity> create(const Options& options, Resolve resolve);
    ~FastCapacity();
    FastCapacity(const FastCapacity&) = delete;
    FastCapacity& operator=(const FastCapacity&) = delete;

    // The context's capacity ranges changed (or the settle area was rebuilt):
    // rebuild the hull when the ranges differ (new page table and touch words,
    // all entries empty; frames stay resident and are found again on the
    // first miss). Returns zero with no ranges, nullopt on failure.
    std::optional<std::uintptr_t> publish(const std::vector<fast_capacity::Range>& ranges,
                                          std::uintptr_t settle_area);

    // HbmCache eviction veto (HbmCache::set_evictable): true when the frame
    // of logical_page may be reused now; its page-table entry is then empty.
    // Known-empty entries need no device access. Other entries require
    // invalidation and a touch read, plus a reader snapshot for an unproven
    // tag. Restore the entry on a veto.
    bool evictable(std::uint64_t logical_page, std::uint64_t frame);

    // Fills the entries of [address, address + bytes) of a capacity range
    // before a launch (pages are resolved and their entries written), so the
    // launch's first touches do not wait for the host. An entry is written
    // only if its page was not invalidated since the resolve began
    // (fast_capacity::InstallGuard); otherwise the page is resolved again.
    // Pages between capacity ranges need no fill and are skipped. false on a
    // failure or an address outside the capacity hull.
    bool prefill(std::uint64_t address, std::uint64_t bytes);

    FastCapacityStats stats();

  private:
    FastCapacity(const Options& options, Resolve resolve);
    void run(std::stop_token stop);
    std::uint64_t answer(std::uint64_t hull_page);
    bool read_device(void* host, std::uint64_t address, std::size_t bytes);
    bool write_device(std::uint64_t address, const void* host, std::size_t bytes);
    // Invalidate before checking the touch and any outstanding readers.
    bool clear_and_check_readers(std::uint64_t entry, std::uint64_t touch);

    Options options_;
    Resolve resolve_;
    std::recursive_mutex mutex_;
    std::uintptr_t stream_{0};
    std::uint64_t area_{0};
    fast_capacity::MissSlot* mailbox_{nullptr};
    std::uint64_t mailbox_device_{0};
    std::uint64_t cursor_{0};
    void* staging_{nullptr};  // pinned, for small transfers
    std::size_t staging_bytes_{0};
    std::vector<fast_capacity::Range> ranges_;
    fast_capacity::Hull hull_{};
    std::uint64_t page_table_{0};
    std::uint64_t touch_{0};
    std::vector<std::uint64_t> retired_;
    // Per hull page: the entry may be valid on the device (answered, filled
    // or put back since its last invalidation or the hull's build).
    std::vector<bool> maybe_valid_;
    fast_capacity::InstallGuard installs_;
    bool failure_reported_{false};
    std::uint64_t closed_{0};  // high-water mark published to future readers
    std::uint64_t safe_{0};    // closed tags with no possible live reader
    FastCapacityStats stats_{};
    bool started_{false};
    std::jthread thread_;
};

}  // namespace hbfsim::runtime