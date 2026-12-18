#pragma once

// Process-shared TensorMap table: a header followed by kTensorMapCapacity
// immutable slots. The host publishes a slot per fenced TensorMap descriptor
// generation; the device looks slots up by descriptor SHA-256 and generation.
// The slot layout mirrors hbfsim::device::SharedTensorMapSlot
// (src/cuda_runtime/device/hbf_tma_common.cuh); device_tensormap.cpp checks
// that the two layouts agree field by field.

#include "control_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace hbfsim::host_service {

inline constexpr std::uint32_t kTensorMapCapacity = 256;

struct alignas(64) SharedTensorMapTableHeader {
    std::uint32_t tensormap_capacity;
    alignas(4) std::uint32_t tensormap_count;
    alignas(8) std::uint64_t tensormap_publication_generation;
};

struct alignas(64) SharedTensorMapSlot {
    alignas(8) std::uint64_t publication_generation;
    std::uint64_t descriptor_generation;
    std::byte descriptor_sha256[32];
    std::byte descriptor[128];
    std::uint64_t base_address;
    std::uint64_t global_dim[5];
    std::uint64_t global_stride[5];
    std::uint32_t box_dim[5];
    std::uint32_t element_stride[5];
    std::int32_t lower_corner[5];
    std::int32_t upper_corner[5];
    std::uint32_t channels_per_pixel;
    std::uint32_t pixels_per_column;
    std::uint32_t wide_mode;
    std::uint32_t rank;
    std::uint32_t mode;
    std::uint32_t element_type;
    std::uint32_t interleave;
    std::uint32_t swizzle;
    std::uint32_t swizzle_atomicity;
    std::uint32_t l2_promotion;
    std::uint32_t oob_fill;
    std::uint32_t fenced;
};

static_assert(std::is_trivially_copyable_v<SharedTensorMapTableHeader>);
static_assert(std::is_trivially_copyable_v<SharedTensorMapSlot>);
static_assert(sizeof(SharedTensorMapTableHeader) == 64);
static_assert(sizeof(SharedTensorMapSlot) == 448);

inline constexpr std::size_t tensormap_table_bytes() noexcept
{
    return sizeof(SharedTensorMapTableHeader) +
           sizeof(SharedTensorMapSlot) * kTensorMapCapacity;
}

class TensorMapTableView {
public:
    TensorMapTableView() = default;
    TensorMapTableView(void* address, std::size_t bytes) noexcept
        : base_(static_cast<std::byte*>(address)), bytes_(bytes)
    {
    }

    [[nodiscard]] SharedTensorMapTableHeader* header() const noexcept
    {
        return reinterpret_cast<SharedTensorMapTableHeader*>(base_);
    }

    [[nodiscard]] SharedTensorMapSlot* tensormap_slots() const noexcept
    {
        return reinterpret_cast<SharedTensorMapSlot*>(
            base_ + sizeof(SharedTensorMapTableHeader));
    }

    [[nodiscard]] bool valid() const noexcept
    {
        return base_ != nullptr && bytes_ == tensormap_table_bytes() &&
               reinterpret_cast<std::uintptr_t>(base_) % 64 == 0 &&
               header()->tensormap_capacity == kTensorMapCapacity;
    }

    bool initialize() noexcept
    {
        if (base_ == nullptr || bytes_ != tensormap_table_bytes() ||
            reinterpret_cast<std::uintptr_t>(base_) % 64 != 0) {
            return false;
        }
        std::memset(base_, 0, bytes_);
        header()->tensormap_capacity = kTensorMapCapacity;
        return true;
    }

private:
    std::byte* base_{nullptr};
    std::size_t bytes_{0};
};

}  // namespace hbfsim::host_service
