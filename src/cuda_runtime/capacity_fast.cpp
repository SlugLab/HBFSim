#include "capacity_fast.hpp"

#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
#include <cuda.h>
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace hbfsim::runtime {
namespace {

namespace fc = hbfsim::fast_capacity;
namespace fs = hbfsim::fast_settle;

constexpr std::size_t kReaderBytes = sizeof(fc::Readers);
constexpr std::size_t kScratchBytes = sizeof(fc::CapacityArea);  // includes zeroing reader slots
constexpr int kPrefillAttempts = 4;  // resolves of one page before prefill gives up

[[maybe_unused]] bool same_hull(const fast_capacity::Hull& a, const fast_capacity::Hull& b)
{
    return a.ok == b.ok && a.begin == b.begin && a.pages == b.pages && a.shift == b.shift;
}

bool same_ranges(const std::vector<fc::Range>& a, const std::vector<fc::Range>& b)
{
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].base != b[i].base || a[i].length != b[i].length ||
            a[i].file_offset != b[i].file_offset || a[i].range_id != b[i].range_id) {
            return false;
        }
    }
    return true;
}

std::uint32_t power_of_two_slots(std::uint32_t slots)
{
    std::uint32_t n = 4;
    while (n < slots && n < (1U << 16)) n <<= 1;
    return n;
}

}  // namespace

#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)

std::unique_ptr<FastCapacity> FastCapacity::create(const Options& options, Resolve resolve)
{
    if (options.cuda_context == 0 || options.page_bytes == 0 ||
        (options.page_bytes & (options.page_bytes - 1)) != 0 || !resolve) {
        return nullptr;
    }
    try {
        return std::unique_ptr<FastCapacity>(new FastCapacity(options, std::move(resolve)));
    } catch (...) {
        return nullptr;
    }
}

FastCapacity::FastCapacity(const Options& options, Resolve resolve)
    : options_(options), resolve_(std::move(resolve))
{
    options_.slots = power_of_two_slots(options_.slots);
    cudaStream_t stream = nullptr;
    if (::cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        throw std::runtime_error("capacity stream");
    }
    stream_ = reinterpret_cast<std::uintptr_t>(stream);
    staging_bytes_ = kReaderBytes + kScratchBytes;
    void* area = nullptr;
    void* mailbox = nullptr;
    void* mailbox_device = nullptr;
    if (::cudaHostAlloc(&staging_, staging_bytes_, cudaHostAllocDefault) != cudaSuccess ||
        ::cudaMalloc(&area, sizeof(fc::CapacityArea)) != cudaSuccess) {
        throw std::runtime_error("capacity area");
    }
    area_ = reinterpret_cast<std::uint64_t>(area);
    const auto mailbox_bytes = std::size_t{options_.slots} * sizeof(fc::MissSlot);
    if (::cudaHostAlloc(&mailbox, mailbox_bytes, cudaHostAllocMapped | cudaHostAllocPortable) !=
        cudaSuccess) {
        throw std::runtime_error("capacity mailbox");
    }
    mailbox_ = static_cast<fc::MissSlot*>(mailbox);
    fc::init_mailbox(mailbox_, options_.slots);
    if (::cudaHostGetDevicePointer(&mailbox_device, mailbox, 0) != cudaSuccess) {
        throw std::runtime_error("capacity mailbox address");
    }
    mailbox_device_ = reinterpret_cast<std::uint64_t>(mailbox_device);
    fc::CapacityArea image{};
    image.magic = fc::kAreaMagic;
    image.mailbox = mailbox_device_;
    image.mailbox_mask = options_.slots - 1;
    image.timeout_ns = options_.timeout_ns;
    if (!write_device(area_, &image, sizeof(image))) {
        throw std::runtime_error("capacity area write");
    }
    started_ = true;
    thread_ = std::jthread([this](std::stop_token stop) { run(stop); });
}

FastCapacity::~FastCapacity()
{
    if (thread_.joinable()) {
        thread_.request_stop();
        thread_.join();
    }
    const auto free_device = [](std::uint64_t p) {
        if (p) (void)::cudaFree(reinterpret_cast<void*>(p));
    };
    for (const auto p : retired_) free_device(p);
    free_device(page_table_);
    free_device(touch_);
    free_device(area_);
    if (mailbox_) (void)::cudaFreeHost(mailbox_);
    if (staging_) (void)::cudaFreeHost(staging_);
    if (stream_) (void)::cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream_));
}

bool FastCapacity::read_device(void* host, std::uint64_t address, std::size_t bytes)
{
    // Non-blocking stream: never ordered behind a kernel that waits for us.
    auto* scratch = static_cast<std::byte*>(staging_) + kReaderBytes;
    if (bytes > kScratchBytes) return false;
    const auto stream = reinterpret_cast<cudaStream_t>(stream_);
    if (::cudaMemcpyAsync(scratch, reinterpret_cast<const void*>(address), bytes,
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        ::cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }
    std::memcpy(host, scratch, bytes);
    return true;
}

bool FastCapacity::clear_and_check_readers(std::uint64_t entry, std::uint64_t touch)
{
    std::uint64_t value = 0;
    // Stream order: the read of the touch word starts after the write of the
    // entry completed, as with a synchronization between them (the host half
    // of the store-buffering pair whose device half is red.max touch;
    // fence.sc.gpu; ld entry), at the cost of one synchronization.
    auto* scratch = static_cast<std::byte*>(staging_) + kReaderBytes;
    const std::uint64_t empty = 0;
    std::memcpy(scratch, &empty, sizeof(empty));
    const auto stream = reinterpret_cast<cudaStream_t>(stream_);
    if (::cudaMemcpyAsync(reinterpret_cast<void*>(entry), scratch, sizeof(empty),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        ::cudaMemcpyAsync(scratch + 64, reinterpret_cast<const void*>(touch), sizeof(value),
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        ::cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }
    std::memcpy(&value, scratch + 64, sizeof(value));
    if (value <= safe_) return true;

    // Close this prefix before sampling readers. A launch that had not
    // registered yet can only publish touches above closed_, even if its
    // grid number is smaller. Keep the prefix closed on a failed veto.
    closed_ = std::max(closed_, value);
    std::memcpy(scratch, &closed_, sizeof(closed_));
    if (::cudaMemcpyAsync(reinterpret_cast<void*>(area_ + offsetof(fc::CapacityArea, closed)),
                          scratch, sizeof(closed_), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        ::cudaMemcpyAsync(staging_, reinterpret_cast<const void*>(
                                       area_ + offsetof(fc::CapacityArea, readers)),
                          kReaderBytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        ::cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }
    if (!fc::reclaim_allowed(value, *static_cast<const fc::Readers*>(staging_))) return false;
    safe_ = value;
    return true;
}

bool FastCapacity::write_device(std::uint64_t address, const void* host, std::size_t bytes)
{
    auto* scratch = static_cast<std::byte*>(staging_) + kReaderBytes;
    if (bytes > kScratchBytes) return false;
    std::memcpy(scratch, host, bytes);
    const auto stream = reinterpret_cast<cudaStream_t>(stream_);
    return ::cudaMemcpyAsync(reinterpret_cast<void*>(address), scratch, bytes,
                             cudaMemcpyHostToDevice, stream) == cudaSuccess &&
           ::cudaStreamSynchronize(stream) == cudaSuccess;
}

std::optional<std::uintptr_t> FastCapacity::publish(const std::vector<fc::Range>& ranges,
                                                    std::uintptr_t /*settle_area*/)
{
    std::lock_guard lock(mutex_);
    if (ranges.empty()) {
        return std::uintptr_t{0};
    }
    if (hull_.ok && same_ranges(ranges, ranges_)) {
        return static_cast<std::uintptr_t>(area_);
    }
    const auto hull = fc::plan_hull(ranges, options_.page_bytes);
    if (!hull.ok || hull.pages > fs::kMaxStatePages) {
        return std::nullopt;
    }
    void* table_pointer = nullptr;
    void* touch_pointer = nullptr;
    const auto stream = reinterpret_cast<cudaStream_t>(stream_);
    if (::cudaMalloc(&table_pointer, hull.pages * sizeof(std::uint64_t)) != cudaSuccess) {
        return std::nullopt;
    }
    if (::cudaMalloc(&touch_pointer, hull.pages * sizeof(std::uint64_t)) != cudaSuccess ||
        ::cudaMemsetAsync(table_pointer, 0, hull.pages * sizeof(std::uint64_t), stream) !=
            cudaSuccess ||
        ::cudaMemsetAsync(touch_pointer, 0, hull.pages * sizeof(std::uint64_t), stream) !=
            cudaSuccess ||
        ::cudaStreamSynchronize(stream) != cudaSuccess) {
        (void)::cudaFree(table_pointer);
        if (touch_pointer) (void)::cudaFree(touch_pointer);
        return std::nullopt;
    }
    const auto table = reinterpret_cast<std::uint64_t>(table_pointer);
    const auto touch = reinterpret_cast<std::uint64_t>(touch_pointer);
    fc::CapacityArea image{};
    image.magic = fc::kAreaMagic;
    image.page_shift = hull.shift;
    image.hull_begin = hull.begin;
    image.hull_span = hull.pages << hull.shift;
    image.page_table = table;
    image.touch = touch;
    image.page_mask = options_.page_bytes - 1;
    image.mailbox = mailbox_device_;
    image.mailbox_mask = options_.slots - 1;
    image.timeout_ns = options_.timeout_ns;
    // The ticket counter and the miss counter (from kTailOffset on) keep
    // counting: the host's cursor follows the tickets.
    if (!write_device(area_, &image, fc::kTailOffset)) {
        (void)::cudaFree(table_pointer);
        (void)::cudaFree(touch_pointer);
        return std::nullopt;
    }
    // A launch may still read the previous arrays: kept until destruction.
    if (page_table_) retired_.push_back(page_table_);
    if (touch_) retired_.push_back(touch_);
    page_table_ = table;
    touch_ = touch;
    hull_ = hull;
    ranges_ = ranges;
    maybe_valid_.assign(hull.pages, false);  // every entry of the new table is empty
    installs_ = fc::InstallGuard{};
    stats_.hull_pages = hull.pages;
    return static_cast<std::uintptr_t>(area_);
}

bool FastCapacity::evictable(std::uint64_t logical_page, std::uint64_t frame)
{
    std::lock_guard lock(mutex_);
    if (!hull_.ok) return true;
    const auto page = fc::hull_page_of(ranges_, hull_, logical_page);
    if (!page) return true;  // not mapped in this hull: no entry points at it
    if (*page >= maybe_valid_.size() || !maybe_valid_[*page]) {
        // No answer, fill or put-back since the entry was last emptied (or
        // the table built): no launch can hold this frame for the page. The
        // flag is set before every resolve that hands the frame out.
        installs_.invalidate(*page);
        ++stats_.shadow_reuses;
        return true;
    }
    // Empty the entry, then read the touch word: a launch that recorded its
    // touch before our write may hold the frame (it read the entry after its
    // fence) and we see its tag; one that records later finds the entry
    // empty and asks for the page again.
    const auto touch = touch_ + *page * sizeof(std::uint64_t);
    const auto entry = page_table_ + *page * sizeof(std::uint64_t);
    if (!clear_and_check_readers(entry, touch)) {
        const auto restored = fc::pte_entry(frame);
        (void)write_device(entry, &restored, sizeof(restored));
        ++stats_.vetoes;
        return false;
    }
    maybe_valid_[*page] = false;
    installs_.invalidate(*page);
    ++stats_.invalidations;
    return true;
}

std::uint64_t FastCapacity::answer(std::uint64_t hull_page)
{
    std::optional<std::uint64_t> logical;
    {
        std::lock_guard lock(mutex_);
        logical = fc::logical_page_of(ranges_, hull_, hull_page);
        if (!logical) {
            // Between capacity ranges: not capacity memory; the load keeps
            // its address (fast_capacity::gap_entry).
            if (const auto gap = fc::gap_entry(ranges_, hull_, hull_page)) {
                ++stats_.requests;
                ++stats_.gap_answers;
                return *gap;
            }
        } else if (hull_page < maybe_valid_.size()) {
            // Before the resolve hands a frame out: a reuse of the frame from
            // here on reads the touch word.
            maybe_valid_[hull_page] = true;
        }
    }
    // No lock across the resolver: it takes the page service's lock, and a
    // frame reuse inside it calls evictable(), which takes ours.
    std::optional<std::uint64_t> frame;
    if (logical) {
        try {
            frame = resolve_(*logical);
        } catch (...) {
            frame.reset();
        }
    }
    std::lock_guard lock(mutex_);
    ++stats_.requests;
    if (!frame || *frame == 0 || (*frame & fc::kPteValid) != 0) {
        ++stats_.failures;
        if (!failure_reported_) {
            failure_reported_ = true;
            std::fprintf(stderr,
                         "HBFSim: FAST capacity: no frame for hull page %llu: no safe frame to "
                         "reuse while capacity readers are active, or the "
                         "backing read failed; the kernel that asked traps\n",
                         static_cast<unsigned long long>(hull_page));
        }
        return 0;
    }
    return fc::pte_entry(*frame);
}

void FastCapacity::run(std::stop_token stop)
{
    if (::cuCtxSetCurrent(reinterpret_cast<CUcontext>(options_.cuda_context)) != CUDA_SUCCESS) {
        return;
    }
    const auto mask = std::uint64_t{options_.slots} - 1;
    std::uint32_t idle = 0;
    while (!stop.stop_requested()) {
        std::uint64_t page = 0;
        if (fc::host_take(mailbox_, mask, cursor_, page)) {
            const auto result = answer(page);
            fc::host_complete(mailbox_, mask, cursor_, result);
            idle = 0;
            continue;
        }
        if (++idle < 256) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    }
    (void)::cuCtxSetCurrent(nullptr);
}

bool FastCapacity::prefill(std::uint64_t address, std::uint64_t bytes)
{
    std::vector<fc::Range> ranges;
    fc::Hull hull{};
    {
        std::lock_guard lock(mutex_);
        ranges = ranges_;
        hull = hull_;
    }
    if (!hull.ok || bytes == 0 || address < hull.begin ||
        address - hull.begin >= (hull.pages << hull.shift) ||
        bytes > (hull.pages << hull.shift) - (address - hull.begin)) {
        return false;
    }
    const auto first = (address - hull.begin) >> hull.shift;
    const auto last = (address - hull.begin + bytes - 1) >> hull.shift;
    for (auto page = first; page <= last; ++page) {
        const auto logical = fc::logical_page_of(ranges, hull, page);
        if (!logical) continue;  // between ranges: the load keeps its address
        bool installed = false;
        for (int attempt = 0; attempt < kPrefillAttempts && !installed; ++attempt) {
            std::uint64_t token = 0;
            {
                std::lock_guard lock(mutex_);
                if (!same_hull(hull_, hull)) return false;
                token = installs_.begin(page);
                maybe_valid_[page] = true;  // before the resolve hands a frame out
            }
            std::optional<std::uint64_t> frame;
            try {
                frame = resolve_(*logical);
            } catch (...) {
            }
            // The check and the write under one hold of the lock, which the
            // eviction veto also takes: no reuse between them.
            std::lock_guard lock(mutex_);
            const bool current = installs_.finish(page, token);
            if (!frame || *frame == 0 || (*frame & fc::kPteValid) != 0 || !same_hull(hull_, hull)) {
                return false;
            }
            if (!current) {
                ++stats_.prefill_retries;  // the frame went to another page
                continue;
            }
            const auto entry = fc::pte_entry(*frame);
            if (!write_device(page_table_ + page * sizeof(std::uint64_t), &entry, sizeof(entry))) {
                return false;
            }
            installed = true;
        }
        if (!installed) return false;
    }
    return true;
}

FastCapacityStats FastCapacity::stats()
{
    std::lock_guard lock(mutex_);
    auto result = stats_;
    std::uint64_t misses = 0;
    if (area_ && read_device(&misses, area_ + fc::kMissesOffset, sizeof(misses))) {
        result.device_misses = misses;
    }
    return result;
}

#else

std::unique_ptr<FastCapacity> FastCapacity::create(const Options&, Resolve)
{
    return nullptr;
}
FastCapacity::~FastCapacity() = default;
std::optional<std::uintptr_t> FastCapacity::publish(const std::vector<fc::Range>&, std::uintptr_t)
{
    return std::nullopt;
}
bool FastCapacity::evictable(std::uint64_t, std::uint64_t)
{
    return true;
}
bool FastCapacity::prefill(std::uint64_t, std::uint64_t)
{
    return false;
}
FastCapacityStats FastCapacity::stats()
{
    return {};
}

#endif

}  // namespace hbfsim::runtime