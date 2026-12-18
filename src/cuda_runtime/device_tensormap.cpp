#include "device_tensormap.hpp"

#include "device/hbf_tma_common.cuh"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>

namespace hbfsim::runtime {
namespace {

// The device reads the slots the host publishes, so both layouts must match.
using HostSlot = host_service::SharedTensorMapSlot;
using DeviceSlot = device::SharedTensorMapSlot;
static_assert(sizeof(HostSlot) == sizeof(DeviceSlot));
static_assert(alignof(HostSlot) == alignof(DeviceSlot));
static_assert(host_service::kTensorMapCapacity == device::kTensorMapCapacity);
static_assert(offsetof(HostSlot, publication_generation) == offsetof(DeviceSlot, publication_generation));
static_assert(offsetof(HostSlot, descriptor_generation) == offsetof(DeviceSlot, descriptor_generation));
static_assert(offsetof(HostSlot, descriptor_sha256) == offsetof(DeviceSlot, descriptor_sha256));
static_assert(offsetof(HostSlot, descriptor) == offsetof(DeviceSlot, descriptor));
static_assert(offsetof(HostSlot, base_address) == offsetof(DeviceSlot, base_address));
static_assert(offsetof(HostSlot, global_dim) == offsetof(DeviceSlot, global_dim));
static_assert(offsetof(HostSlot, global_stride) == offsetof(DeviceSlot, global_stride));
static_assert(offsetof(HostSlot, box_dim) == offsetof(DeviceSlot, box_dim));
static_assert(offsetof(HostSlot, element_stride) == offsetof(DeviceSlot, element_stride));
static_assert(offsetof(HostSlot, lower_corner) == offsetof(DeviceSlot, lower_corner));
static_assert(offsetof(HostSlot, upper_corner) == offsetof(DeviceSlot, upper_corner));
static_assert(offsetof(HostSlot, channels_per_pixel) == offsetof(DeviceSlot, channels_per_pixel));
static_assert(offsetof(HostSlot, pixels_per_column) == offsetof(DeviceSlot, pixels_per_column));
static_assert(offsetof(HostSlot, wide_mode) == offsetof(DeviceSlot, wide_mode));
static_assert(offsetof(HostSlot, rank) == offsetof(DeviceSlot, rank));
static_assert(offsetof(HostSlot, mode) == offsetof(DeviceSlot, mode));
static_assert(offsetof(HostSlot, element_type) == offsetof(DeviceSlot, element_type));
static_assert(offsetof(HostSlot, interleave) == offsetof(DeviceSlot, interleave));
static_assert(offsetof(HostSlot, swizzle) == offsetof(DeviceSlot, swizzle));
static_assert(offsetof(HostSlot, swizzle_atomicity) == offsetof(DeviceSlot, swizzle_atomicity));
static_assert(offsetof(HostSlot, l2_promotion) == offsetof(DeviceSlot, l2_promotion));
static_assert(offsetof(HostSlot, oob_fill) == offsetof(DeviceSlot, oob_fill));
static_assert(offsetof(HostSlot, fenced) == offsetof(DeviceSlot, fenced));

struct Domain {
    std::uintptr_t context{0};
    int device{-1};
    bool operator<(const Domain& other) const noexcept
    {
        return context < other.context ||
               (context == other.context && device < other.device);
    }
};

std::mutex& domains_mutex()
{
    static std::mutex mutex;
    return mutex;
}

std::map<Domain, host_service::TensorMapTableView>& domains()
{
    static std::map<Domain, host_service::TensorMapTableView> value;
    return value;
}

}  // namespace

DeviceTensorMapTable::DeviceTensorMapTable(
    host_service::TensorMapTableView control) noexcept
    : control_(control)
{
}

bool DeviceTensorMapTable::publish(const TensorMapRecord& record) noexcept
{
    if (!control_.valid() || record.generation == 0 ||
        record.base_address == 0 || record.shape.rank == 0 ||
        record.shape.rank > 5) {
        return false;
    }
    auto* header = control_.header();
    const auto count = host_service::atomic_load(
        header->tensormap_count, std::memory_order_acquire);
    if (count >= host_service::kTensorMapCapacity) return false;
    auto generation = host_service::atomic_load(
        header->tensormap_publication_generation,
        std::memory_order_relaxed);
    if (generation == UINT64_MAX) return false;
    ++generation;
    auto& slot = control_.tensormap_slots()[count];
    slot.publication_generation = 0;
    slot.descriptor_generation = record.generation;
    std::copy(record.descriptor_sha256.begin(),
              record.descriptor_sha256.end(), slot.descriptor_sha256);
    std::copy(record.descriptor.begin(), record.descriptor.end(),
              slot.descriptor);
    slot.base_address = record.base_address;
    std::copy(record.shape.global_dim.begin(), record.shape.global_dim.end(),
              slot.global_dim);
    std::copy(record.shape.global_stride.begin(),
              record.shape.global_stride.end(), slot.global_stride);
    std::copy(record.shape.box_dim.begin(), record.shape.box_dim.end(),
              slot.box_dim);
    std::copy(record.shape.element_stride.begin(),
              record.shape.element_stride.end(), slot.element_stride);
    std::copy(record.shape.lower_corner.begin(),
              record.shape.lower_corner.end(), slot.lower_corner);
    std::copy(record.shape.upper_corner.begin(),
              record.shape.upper_corner.end(), slot.upper_corner);
    slot.channels_per_pixel = record.shape.channels_per_pixel;
    slot.pixels_per_column = record.shape.pixels_per_column;
    slot.wide_mode = record.shape.wide_mode;
    slot.rank = record.shape.rank;
    slot.mode = static_cast<std::uint32_t>(record.mode);
    slot.element_type = record.element_type;
    slot.interleave = record.interleave;
    slot.swizzle = record.swizzle;
    slot.swizzle_atomicity = record.swizzle_atomicity;
    slot.l2_promotion = record.l2_promotion;
    slot.oob_fill = record.oob_fill;
    slot.fenced = record.fenced ? 1U : 0U;
    host_service::atomic_store(slot.publication_generation, generation,
                               std::memory_order_release);
    host_service::atomic_store(header->tensormap_publication_generation,
                               generation, std::memory_order_release);
    host_service::atomic_store(header->tensormap_count, count + 1,
                               std::memory_order_release);
    return true;
}

std::optional<host_service::SharedTensorMapSlot> DeviceTensorMapTable::lookup(
    const std::array<std::byte, 32>& sha,
    std::uint64_t descriptor_generation) const noexcept
{
    if (!control_.valid() || descriptor_generation == 0) return std::nullopt;
    const auto count = host_service::atomic_load(
        control_.header()->tensormap_count, std::memory_order_acquire);
    if (count > host_service::kTensorMapCapacity) return std::nullopt;
    for (std::uint32_t index = count; index != 0; --index) {
        const auto& slot = control_.tensormap_slots()[index - 1];
        if (host_service::atomic_load(slot.publication_generation,
                                      std::memory_order_acquire) == 0 ||
            slot.descriptor_generation != descriptor_generation ||
            !std::equal(sha.begin(), sha.end(), slot.descriptor_sha256)) {
            continue;
        }
        return slot;
    }
    return std::nullopt;
}

void DeviceTensorMapTable::invalidate() noexcept
{
    if (!control_.valid()) return;
    auto* header = control_.header();
    const auto count = std::min(
        host_service::atomic_load(header->tensormap_count,
                                  std::memory_order_acquire),
        host_service::kTensorMapCapacity);
    for (std::uint32_t index = 0; index < count; ++index) {
        host_service::atomic_store(
            control_.tensormap_slots()[index].publication_generation, 0,
            std::memory_order_release);
    }
    host_service::atomic_store(header->tensormap_count, 0,
                               std::memory_order_release);
}

bool bind_device_tensormap_domain(std::uintptr_t context, int device,
                                  host_service::TensorMapTableView control) noexcept
{
    if (context == 0 || device < 0 || !control.valid()) return false;
    std::lock_guard lock(domains_mutex());
    return domains().emplace(Domain{context, device}, control).second;
}

void unbind_device_tensormap_domain(std::uintptr_t context, int device) noexcept
{
    std::lock_guard lock(domains_mutex());
    const auto found = domains().find({context, device});
    if (found != domains().end()) {
        DeviceTensorMapTable(found->second).invalidate();
        domains().erase(found);
    }
}

}  // namespace hbfsim::runtime

extern "C" int hbfsim_publish_tensormap_device_v1(
    std::uintptr_t context, int device,
    const hbfsim::TensorMapRecord* record) noexcept
{
    if (record == nullptr) return -1;
    std::lock_guard lock(hbfsim::runtime::domains_mutex());
    const auto found = hbfsim::runtime::domains().find({context, device});
    if (found == hbfsim::runtime::domains().end()) return -1;
    return hbfsim::runtime::DeviceTensorMapTable(found->second).publish(*record)
               ? 0
               : -1;
}