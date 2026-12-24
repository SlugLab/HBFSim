#include "resident_space.hpp"

#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
#include <cuda.h>
#endif

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace hbfsim::runtime {
namespace {

struct Registered {
    std::uintptr_t begin{0};
    std::uintptr_t end{0};
};
std::mutex registry_mutex;
std::array<Registered, 16> registry;

#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
constexpr std::uint32_t kSlotsPerThread = 2;

std::uint64_t now_ns()
{
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
}

bool read_all(int fd, void* target, std::uint64_t bytes, std::uint64_t offset)
{
    auto* p = static_cast<std::byte*>(target);
    while (bytes != 0) {
        const auto n = ::pread(fd, p, bytes, static_cast<off_t>(offset));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        offset += static_cast<std::uint64_t>(n);
        bytes -= static_cast<std::uint64_t>(n);
    }
    return true;
}

void check(CUresult result, const char* step)
{
    if (result != CUDA_SUCCESS) {
        throw std::runtime_error(std::string{step} + " failed (" +
                                 std::to_string(static_cast<int>(result)) + ")");
    }
}
#endif

}  // namespace

bool in_resident_space(std::uintptr_t address, std::size_t bytes) noexcept
{
    std::lock_guard lock(registry_mutex);
    return std::any_of(registry.begin(), registry.end(), [&](const Registered& r) {
        return r.end != 0 && bytes != 0 && address >= r.begin && address < r.end &&
               bytes <= r.end - address;
    });
}

#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)

ResidentSpace::ResidentSpace(const char* path, std::uint64_t file_offset, std::uint64_t bytes,
                             const hbfsim_space_options& options)
    : file_offset_(file_offset), bytes_(bytes), chunk_bytes_(options.chunk_bytes),
      threads_(std::clamp<std::uint32_t>(options.io_threads == 0 ? 16 : options.io_threads, 1, 64))
{
    try {
        CUcontext context = nullptr;
        CUdevice device = 0;
        check(::cuCtxGetCurrent(&context), "current CUDA context");
        if (context == nullptr) throw std::runtime_error("no current CUDA context");
        check(::cuCtxGetDevice(&device), "current CUDA device");
        context_ = reinterpret_cast<std::uintptr_t>(context);
        device_ = static_cast<int>(device);
        fd_ = ::open(path, O_RDONLY | O_CLOEXEC);
        struct stat info {};
        if (fd_ < 0 || ::fstat(fd_, &info) != 0 || !S_ISREG(info.st_mode) ||
            file_offset > static_cast<std::uint64_t>(info.st_size) ||
            bytes > static_cast<std::uint64_t>(info.st_size) - file_offset) {
            throw std::runtime_error("backing file is missing or shorter than the space");
        }
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;
        std::size_t granularity = 0;
        check(::cuMemGetAllocationGranularity(&granularity, &prop,
                                              CU_MEM_ALLOC_GRANULARITY_MINIMUM),
              "allocation granularity");
        if (chunk_bytes_ == 0) chunk_bytes_ = granularity;
        const auto frames = options.frame_bytes / chunk_bytes_;
        const auto chunks = (bytes + chunk_bytes_ - 1) / chunk_bytes_;
        if (chunk_bytes_ % granularity != 0 || frames == 0 || frames >= resident_space::kNone ||
            chunks >= resident_space::kNone) {
            throw std::runtime_error("chunk size or frame pool");
        }
        reserved_ = chunks * chunk_bytes_;
        frame_reserved_ = frames * chunk_bytes_;
        CUdeviceptr address = 0;
        check(::cuMemAddressReserve(&address, reserved_, 0, 0, 0), "logical address reservation");
        base_ = static_cast<std::uintptr_t>(address);
        check(::cuMemAddressReserve(&address, frame_reserved_, 0, 0, 0), "frame reservation");
        frame_base_ = static_cast<std::uintptr_t>(address);
        handles_.reserve(frames);
        for (std::uint64_t f = 0; f < frames; ++f) {
            CUmemGenericAllocationHandle handle = 0;
            check(::cuMemCreate(&handle, chunk_bytes_, &prop, 0), "frame allocation");
            handles_.push_back(static_cast<std::uint64_t>(handle));
            check(::cuMemMap(frame_base_ + f * chunk_bytes_, chunk_bytes_, 0, handle, 0),
                  "frame mapping");
            ++frames_mapped_;
        }
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        check(::cuMemSetAccess(frame_base_, frame_reserved_, &access, 1), "frame access");
        // Logical addresses are mapped read-only where the driver supports it:
        // a store to the weights then faults.
        check(::cuMemMap(base_, chunk_bytes_, 0, handles_[0], 0), "logical mapping probe");
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
        read_only_ = ::cuMemSetAccess(base_, chunk_bytes_, &access, 1) == CUDA_SUCCESS;
        check(::cuMemUnmap(base_, chunk_bytes_), "logical unmap probe");
        check(::cuMemHostAlloc(&staging_, threads_ * kSlotsPerThread * chunk_bytes_, 0),
              "staging buffers");
        for (std::uint32_t t = 0; t < threads_; ++t) {
            CUstream stream = nullptr;
            check(::cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "copy stream");
            streams_.push_back(reinterpret_cast<std::uintptr_t>(stream));
        }
        table_ = std::make_unique<resident_space::ChunkTable>(static_cast<std::uint32_t>(chunks),
                                                              static_cast<std::uint32_t>(frames));
        mapped_.assign(chunks, 0);
        stats_.struct_size = sizeof(stats_);
        stats_.read_only = read_only_ ? 1 : 0;
        stats_.chunk_bytes = chunk_bytes_;
        stats_.logical_bytes = bytes_;
        stats_.frames = frames;
        std::lock_guard lock(registry_mutex);
        for (std::size_t i = 0; i < registry.size(); ++i) {
            if (registry[i].end == 0) {
                registry[i] = {base_, base_ + reserved_};
                registry_slot_ = i;
                break;
            }
        }
        if (registry_slot_ == SIZE_MAX) throw std::runtime_error("too many open spaces");
    } catch (...) {
        release();
        throw;
    }
}

ResidentSpace::~ResidentSpace() { release(); }

void ResidentSpace::release() noexcept
{
    if (registry_slot_ != SIZE_MAX) {
        std::lock_guard lock(registry_mutex);
        registry[registry_slot_] = {};
        registry_slot_ = SIZE_MAX;
    }
    if (context_ != 0) {
        (void)::cuCtxPushCurrent(reinterpret_cast<CUcontext>(context_));
        (void)::cuCtxSynchronize();
        for (std::uint64_t c = 0; c < mapped_.size(); ++c) {
            if (mapped_[c]) (void)::cuMemUnmap(base_ + c * chunk_bytes_, chunk_bytes_);
        }
        for (std::uint64_t f = 0; f < frames_mapped_; ++f) {
            (void)::cuMemUnmap(frame_base_ + f * chunk_bytes_, chunk_bytes_);
        }
        for (const auto handle : handles_) {
            (void)::cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handle));
        }
        if (base_) (void)::cuMemAddressFree(base_, reserved_);
        if (frame_base_) (void)::cuMemAddressFree(frame_base_, frame_reserved_);
        for (const auto stream : streams_) {
            (void)::cuStreamDestroy(reinterpret_cast<CUstream>(stream));
        }
        if (staging_) (void)::cuMemFreeHost(staging_);
        CUcontext previous = nullptr;
        (void)::cuCtxPopCurrent(&previous);
    }
    if (fd_ >= 0) (void)::close(fd_);
    fd_ = -1;
    context_ = 0;
    mapped_.clear();
    handles_.clear();
    streams_.clear();
}

bool ResidentSpace::fill(const std::vector<resident_space::Fill>& fills,
                         std::vector<std::uint8_t>& filled)
{
    std::atomic<std::size_t> next{0};
    std::atomic<bool> good{true};
    std::atomic<std::uint64_t> read{0};
    const auto work = [&](std::uint32_t t) {
        if (::cuCtxSetCurrent(reinterpret_cast<CUcontext>(context_)) != CUDA_SUCCESS) {
            good = false;
            return;
        }
        const auto stream = reinterpret_cast<CUstream>(streams_[t]);
        std::array<CUevent, kSlotsPerThread> done{};
        for (auto& e : done) {
            if (::cuEventCreate(&e, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) good = false;
        }
        for (std::uint32_t slot = 0; good; slot = (slot + 1) % kSlotsPerThread) {
            const auto i = next.fetch_add(1);
            if (i >= fills.size()) break;
            // The previous copy out of this slot has finished (an event never
            // recorded counts as finished).
            auto* buffer = static_cast<std::byte*>(staging_) +
                           (std::uint64_t{t} * kSlotsPerThread + slot) * chunk_bytes_;
            const auto at = std::uint64_t{fills[i].chunk} * chunk_bytes_;
            const auto bytes = std::min(chunk_bytes_, bytes_ - at);
            if (::cuEventSynchronize(done[slot]) != CUDA_SUCCESS ||
                !read_all(fd_, buffer, bytes, file_offset_ + at) ||
                ::cuMemcpyHtoDAsync(frame_base_ + std::uint64_t{fills[i].frame} * chunk_bytes_,
                                    buffer, bytes, stream) != CUDA_SUCCESS ||
                ::cuEventRecord(done[slot], stream) != CUDA_SUCCESS) {
                good = false;
                break;
            }
            read += bytes;
            filled[i] = 1;
        }
        if (::cuStreamSynchronize(stream) != CUDA_SUCCESS) good = false;
        for (auto& e : done) {
            if (e) (void)::cuEventDestroy(e);
        }
    };
    {
        std::vector<std::jthread> threads;
        const auto n = std::min<std::size_t>(threads_, fills.size());
        for (std::uint32_t t = 1; t < n; ++t) threads.emplace_back(work, t);
        work(0);
    }
    stats_.bytes_read += read;
    return good;
}

bool ResidentSpace::unmap_logical(const std::vector<std::uint32_t>& chunks)
{
    for (std::size_t i = 0; i < chunks.size();) {
        std::size_t j = i + 1;
        while (j < chunks.size() && chunks[j] == chunks[j - 1] + 1) ++j;
        if (::cuMemUnmap(base_ + std::uint64_t{chunks[i]} * chunk_bytes_, (j - i) * chunk_bytes_) !=
            CUDA_SUCCESS) {
            return false;
        }
        for (; i < j; ++i) mapped_[chunks[i]] = 0;
    }
    return true;
}

bool ResidentSpace::map_logical(const std::vector<resident_space::Fill>& fills)
{
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device_;
    access.flags = read_only_ ? CU_MEM_ACCESS_FLAGS_PROT_READ : CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    for (std::size_t i = 0; i < fills.size();) {
        std::size_t j = i;
        do {
            if (::cuMemMap(base_ + std::uint64_t{fills[j].chunk} * chunk_bytes_, chunk_bytes_, 0,
                           static_cast<CUmemGenericAllocationHandle>(handles_[fills[j].frame]),
                           0) != CUDA_SUCCESS) {
                return false;
            }
            mapped_[fills[j].chunk] = 1;
            ++j;
        } while (j < fills.size() && fills[j].chunk == fills[j - 1].chunk + 1);
        if (::cuMemSetAccess(base_ + std::uint64_t{fills[i].chunk} * chunk_bytes_,
                             (j - i) * chunk_bytes_, &access, 1) != CUDA_SUCCESS) {
            return false;
        }
        i = j;
    }
    return true;
}

int ResidentSpace::ensure(const hbfsim_span* spans, std::size_t count, std::uint32_t flags)
{
    std::lock_guard lock(mutex_);
    const auto start = now_ns();
    CUcontext current = nullptr;
    if (::cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
        reinterpret_cast<std::uintptr_t>(current) != context_) {
        return HBFSIM_CUDA_ERROR;
    }
    std::vector<resident_space::Span> request(count);
    for (std::size_t i = 0; i < count; ++i) request[i] = {spans[i].offset, spans[i].bytes};
    const auto chunks = resident_space::chunks_of(request.data(), count, bytes_, chunk_bytes_);
    if (!chunks) return HBFSIM_INVALID_ARGUMENT;
    const auto plan = table_->request(*chunks);
    if (!plan.ok) return HBFSIM_UNSUPPORTED;  // more chunks than frames: nothing changed
    ++stats_.calls;
    stats_.chunk_requests += plan.requested;
    stats_.chunk_hits += plan.hits;
    std::vector<std::uint32_t> victims;
    for (const auto& f : plan.fills) {
        if (f.victim != resident_space::kNone) victims.push_back(f.victim);
    }
    std::sort(victims.begin(), victims.end());
    // A running kernel may still read a victim: let the context drain unless
    // the caller has.
    bool good = victims.empty() || (flags & HBFSIM_SPACE_DRAINED) != 0 ||
                ::cuCtxSynchronize() == CUDA_SUCCESS;
    const auto drained = now_ns();
    std::vector<std::uint8_t> filled(plan.fills.size(), 0);
    good = good && unmap_logical(victims);
    const auto unmapped = now_ns();
    good = good && fill(plan.fills, filled);
    const auto copied = now_ns();
    good = good && map_logical(plan.fills);
    const auto end = now_ns();
    if (!good) {
        // Leave no chunk that claims bytes it may not hold.
        std::vector<std::uint32_t> bad;
        for (const auto& f : plan.fills) {
            if (mapped_[f.chunk]) bad.push_back(f.chunk);
            table_->drop(f.chunk);
        }
        (void)unmap_logical(bad);
        ++stats_.failures;
        return HBFSIM_IO_ERROR;
    }
    stats_.chunk_fills += plan.fills.size();
    stats_.evictions += victims.size();
    stats_.resident_chunks = table_->resident();
    stats_.drain_ns += drained - start;
    stats_.fill_ns += copied - unmapped;
    stats_.map_ns += (unmapped - drained) + (end - copied);
    stats_.total_ns += end - start;
    return HBFSIM_OK;
}

hbfsim_space_stats ResidentSpace::stats()
{
    std::lock_guard lock(mutex_);
    return stats_;
}

#else

ResidentSpace::ResidentSpace(const char*, std::uint64_t, std::uint64_t, const hbfsim_space_options&)
{
    throw std::runtime_error("built without the CUDA runtime");
}
ResidentSpace::~ResidentSpace() = default;
int ResidentSpace::ensure(const hbfsim_span*, std::size_t, std::uint32_t) { return HBFSIM_UNSUPPORTED; }
hbfsim_space_stats ResidentSpace::stats() { return stats_; }

#endif

}  // namespace hbfsim::runtime

struct hbfsim_space {
    hbfsim::runtime::ResidentSpace engine;
};

extern "C" int hbfsim_space_open(const char* path, uint64_t file_offset, uint64_t bytes,
                                 const hbfsim_space_options* options, hbfsim_space** out,
                                 void** device_base_out)
{
    if (out != nullptr) *out = nullptr;
    if (device_base_out != nullptr) *device_base_out = nullptr;
    if (path == nullptr || bytes == 0 || options == nullptr ||
        options->struct_size != sizeof(hbfsim_space_options) || out == nullptr ||
        device_base_out == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
#if !defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    return HBFSIM_UNSUPPORTED;
#else
    try {
        auto* space = new hbfsim_space{{path, file_offset, bytes, *options}};
        *out = space;
        *device_base_out = reinterpret_cast<void*>(space->engine.base());
        return HBFSIM_OK;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "HBFSim: hbfsim_space_open: %s\n", error.what());
        return HBFSIM_CUDA_ERROR;
    }
#endif
}

extern "C" int hbfsim_space_ensure(hbfsim_space* space, const hbfsim_span* spans, size_t count,
                                   uint32_t flags)
{
    if (space == nullptr || (spans == nullptr && count != 0) ||
        (flags & ~static_cast<uint32_t>(HBFSIM_SPACE_DRAINED)) != 0) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    try {
        return space->engine.ensure(spans, count, flags);
    } catch (...) {
        return HBFSIM_IO_ERROR;
    }
}

extern "C" int hbfsim_space_get_stats(hbfsim_space* space, hbfsim_space_stats* out)
{
    if (space == nullptr || out == nullptr || out->struct_size != sizeof(hbfsim_space_stats)) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    *out = space->engine.stats();
    return HBFSIM_OK;
}

extern "C" void hbfsim_space_close(hbfsim_space* space) { delete space; }
