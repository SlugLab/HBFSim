#pragma once

// Engine of the resident capacity space (include/hbfsim/resident_space.hpp):
// reserved device addresses for the whole file, a pool of HBM frames mapped
// at the logical addresses the caller asks for, and threads that read the
// missing chunks from the file and copy them into the frames.

#include <hbfsim/api.h>
#include <hbfsim/resident_space.hpp>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace hbfsim::runtime {

// True when [address, address + bytes) lies inside an open space.
// hbfsim_register_device accepts such a range although only part of it is
// mapped: a launch reads it after the caller made its chunks resident.
bool in_resident_space(std::uintptr_t address, std::size_t bytes) noexcept;

class ResidentSpace {
  public:
    // Throws std::runtime_error with the failed step.
    ResidentSpace(const char* path, std::uint64_t file_offset, std::uint64_t bytes,
                  const hbfsim_space_options& options);
    ~ResidentSpace();
    ResidentSpace(const ResidentSpace&) = delete;
    ResidentSpace& operator=(const ResidentSpace&) = delete;

    int ensure(const hbfsim_span* spans, std::size_t count, std::uint32_t flags);
    [[nodiscard]] hbfsim_space_stats stats();
    [[nodiscard]] std::uintptr_t base() const noexcept { return base_; }

  private:
    void release() noexcept;
    bool fill(const std::vector<resident_space::Fill>& fills, std::vector<std::uint8_t>& filled);
    bool map_logical(const std::vector<resident_space::Fill>& fills);
    bool unmap_logical(const std::vector<std::uint32_t>& chunks);

    std::mutex mutex_;
    int fd_{-1};
    std::uint64_t file_offset_{0};
    std::uint64_t bytes_{0};
    std::uint64_t chunk_bytes_{0};
    std::uint32_t threads_{0};
    int device_{0};
    std::uintptr_t context_{0};
    std::uintptr_t base_{0};          // logical addresses
    std::uint64_t reserved_{0};
    std::uintptr_t frame_base_{0};    // every frame, always mapped read-write
    std::uint64_t frame_reserved_{0};
    std::vector<std::uint64_t> handles_;
    std::uint32_t frames_mapped_{0};
    bool read_only_{false};
    void* staging_{nullptr};
    std::vector<std::uintptr_t> streams_;
    std::unique_ptr<resident_space::ChunkTable> table_;
    std::vector<std::uint8_t> mapped_;  // per chunk: the logical address is mapped
    hbfsim_space_stats stats_{};
    std::size_t registry_slot_{SIZE_MAX};
};

}  // namespace hbfsim::runtime
