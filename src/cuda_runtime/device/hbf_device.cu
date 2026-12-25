#include "hbf_device.cuh"
#include "control_snapshot.cuh"
#include "uniform_account_logic.hpp"

#include <hbfsim/arch_pool.hpp>
#include <hbfsim/control_flags.hpp>
#include <hbfsim/fast_settle.hpp>
#include <hbfsim/fast_settle_cache.hpp>
#include <hbfsim/fast_prefilter.hpp>
#include <hbfsim/graph_launches.hpp>

static_assert(sizeof(hbfsim::device::DeviceTimingState) +
                  sizeof(hbfsim::device::DeviceWaitTrack) +
                  offsetof(hbfsim::device::ControlSnapshotHead, fast_area_address) ==
              hbfsim::fast_prefilter::kStatePrefilterAddressOffset);

#include <cuda/atomic>
#include <cuda_runtime.h>

extern "C" __device__ unsigned long long __hbfsim_control = 0;
extern "C" __device__ unsigned long long __hbfsim_control_generation = 0;
// Written by the helper itself: the device timing state found for
// (control alias, generation), so later calls need not read the host-mapped
// header to find it. Keyed by the generation, which is unique per
// activation, and checked against the state's own magic and generation.
extern "C" __device__ unsigned long long __hbfsim_device_state_cache[3] = {};
// In-kernel wait: the run's fast_settle::WaitView, written by the host while
// no launch of the module runs. Empty in a module that is not bound.
extern "C" __constant__ __align__(64) unsigned long long
    __hbfsim_wait_view[sizeof(hbfsim::fast_settle::WaitView) / 8] = {};
// Where kernels that run from a CUDA graph find the number of their launch:
// hbfsim::graph_launches::View, written by the host when a graph is made.
extern "C" __constant__ __align__(16) unsigned long long
    __hbfsim_graph_launches[sizeof(hbfsim::graph_launches::View) / 8] = {};
extern "C" __device__ hbfsim::device::EvalDelayConfig
    __hbfsim_eval_delay_config = {};
extern "C" __device__ hbfsim::device::EvalDelayCounters
    __hbfsim_eval_delay_counters = {};
extern "C" __device__ hbfsim::device::AccessAccountingConfig
    __hbfsim_access_accounting_config = {};
extern "C" __device__ hbfsim::device::AccessAccountingCounters
    __hbfsim_access_accounting_counters = {};
extern "C" __device__ __align__(128) hbfsim::fast_settle::AccessBySm
    __hbfsim_access_accounting_by_sm[hbfsim::fast_settle::kWaitSms] = {};
extern "C" __device__ hbfsim::device::FirstFaultConfig
    __hbfsim_first_fault_config = {};
extern "C" __device__ unsigned int __hbfsim_first_fault_claimed = 0;
#if defined(HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC
extern "C" __device__ hbfsim::device::EvalChainDiagnosticConfig
    __hbfsim_eval_chain_diagnostic_config = {};
#endif
extern "C" __device__ __constant__ unsigned int
    __hbfsim_device_helper_marker = 0x48424632U;

namespace {

using hbfsim::device::RequestStatus;
using hbfsim::device::ResolveResult;
using hbfsim::device::SharedControlHeader;
using hbfsim::device::SharedCompletionSlot;
using hbfsim::device::SharedRangeRecord;
using hbfsim::device::SharedRequestSlot;

template <typename T>
__device__ T system_acquire(const T* address)
{
    cuda::atomic_ref<T, cuda::thread_scope_system> value(
        *const_cast<T*>(address));
    return value.load(cuda::memory_order_acquire);
}

template <typename T>
__device__ void system_release(T* address, T desired)
{
    cuda::atomic_ref<T, cuda::thread_scope_system> value(*address);
    value.store(desired, cuda::memory_order_release);
}

__device__ bool system_compare_exchange(std::uint64_t* address,
                                        std::uint64_t& expected,
                                        std::uint64_t desired)
{
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system> value(*address);
    return value.compare_exchange_weak(expected, desired,
                                       cuda::memory_order_relaxed,
                                       cuda::memory_order_relaxed);
}

__device__ std::uint64_t system_fetch_add(std::uint64_t* address,
                                          std::uint64_t increment)
{
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system> value(*address);
    return value.fetch_add(increment, cuda::memory_order_relaxed);
}

__device__ void system_fetch_sub_release(std::uint64_t* address,
                                         std::uint64_t decrement)
{
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system> value(*address);
    (void)value.fetch_sub(decrement, cuda::memory_order_release);
}

__device__ std::uint64_t device_acquire(const std::uint64_t* address)
{
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> value(
        *const_cast<std::uint64_t*>(address));
    return value.load(cuda::memory_order_acquire);
}

__device__ bool device_compare_exchange(std::uint64_t* address,
                                        std::uint64_t& expected,
                                        std::uint64_t desired)
{
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> value(*address);
    return value.compare_exchange_weak(expected, desired,
                                       cuda::memory_order_relaxed,
                                       cuda::memory_order_relaxed);
}

__device__ std::uint64_t device_fetch_add(std::uint64_t* address,
                                          std::uint64_t increment)
{
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> value(*address);
    return value.fetch_add(increment, cuda::memory_order_relaxed);
}

__device__ void device_fetch_sub_release(std::uint64_t* address,
                                         std::uint64_t decrement)
{
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> value(*address);
    (void)value.fetch_sub(decrement, cuda::memory_order_release);
}

__device__ hbfsim::device::DeviceTimingState* device_timing_state(
    SharedControlHeader* header, std::uint64_t expected_generation);

// device_timing_state through __hbfsim_device_state_cache: no host read
// when the cache holds this alias and generation.
__device__ hbfsim::device::DeviceTimingState* cached_timing_state(
    std::uint64_t control_address, std::uint64_t expected_generation)
{
    auto* cache = reinterpret_cast<volatile unsigned long long*>(
        __hbfsim_device_state_cache);
    if (cache[0] == control_address && cache[1] == expected_generation &&
        cache[2] != 0) {
        auto* state =
            reinterpret_cast<hbfsim::device::DeviceTimingState*>(cache[2]);
        const auto* fields = reinterpret_cast<volatile const std::uint64_t*>(state);
        if (fields[0] == hbfsim::device::kDeviceTimingStateMagic &&
            fields[1] == expected_generation &&
            device_acquire(&state->poisoned) == 0) {
            return state;
        }
    }
    auto* header = reinterpret_cast<SharedControlHeader*>(control_address);
    if (header->producer_mode != hbfsim::device::kProducerModeGpuExclusive) {
        return nullptr;
    }
    auto* state = device_timing_state(header, expected_generation);
    if (state != nullptr) {
        cache[2] = reinterpret_cast<std::uintptr_t>(state);
        cache[1] = expected_generation;
        cache[0] = control_address;
    }
    return state;
}

__device__ hbfsim::device::DeviceTimingState* device_timing_state(
    SharedControlHeader* header, std::uint64_t expected_generation)
{
    if (header->producer_mode != hbfsim::device::kProducerModeGpuExclusive ||
        header->device_state_bytes != hbfsim::device::kDeviceStateBytes ||
        header->device_state_address == 0 ||
        header->device_state_generation != expected_generation) {
        return nullptr;
    }
    auto* state = reinterpret_cast<hbfsim::device::DeviceTimingState*>(
        header->device_state_address);
    return device_acquire(&state->magic) ==
                   hbfsim::device::kDeviceTimingStateMagic &&
               device_acquire(&state->generation) == expected_generation &&
               device_acquire(&state->poisoned) == 0
           ? state
           : nullptr;
}

__device__ std::uint64_t gpu_time_ns()
{
    std::uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

// The number of this launch within the CUDA context: %gridid, or for a replay of
// a CUDA graph the number it was given (hbfsim/graph_launches.hpp). It keys the
// per-launch charge filter (one charge per page per launch).
__device__ std::uint64_t grid_epoch()
{
    namespace gl = hbfsim::graph_launches;
    std::uint64_t id;
    asm volatile("mov.u64 %0, %%gridid;" : "=l"(id));
    return gl::launch_number(id, __hbfsim_graph_launches[offsetof(gl::View, last) / 8], [](std::uint32_t i) {
        // The entry does not change while the graph runs.
        return reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(__hbfsim_graph_launches[0]))[i];
    });
}

struct ArchPoolLookup {
    hbfsim::arch::ArchPoolTable* table;
    hbfsim::arch::TableState state;
};

// Both header slots zero: no pools, the single-channel path runs unchanged.
// A malformed or stale table is Invalid and the access must be rejected.
__device__ ArchPoolLookup arch_pool_lookup(const SharedControlHeader* header)
{
    const auto address =
        header->reserved_device_state[hbfsim::arch::kHeaderTableAddressSlot];
    const auto bytes =
        header->reserved_device_state[hbfsim::arch::kHeaderTableBytesSlot];
    auto* table = reinterpret_cast<hbfsim::arch::ArchPoolTable*>(
        static_cast<std::uintptr_t>(address));
    const auto state = hbfsim::arch::classify_table(
        address, bytes,
        address != 0 && bytes == sizeof(hbfsim::arch::ArchPoolTable) ? table
                                                                      : nullptr,
        header->control_generation);
    return {state == hbfsim::arch::TableState::Valid ? table : nullptr, state};
}

struct FirstFaultObservation {
    hbfsim::device::FirstFaultReason reason{
        hbfsim::device::FirstFaultReason::Other};
    hbfsim::device::FirstFaultPhase phase{
        hbfsim::device::FirstFaultPhase::FaultTrap};
    RequestStatus status{RequestStatus::IoError};
    std::uint64_t valid_bits{0};
    std::uint64_t arrival_ns{0}, deadline_ns{0}, target_ns{0};
    std::uint64_t heartbeat_value{0}, heartbeat_observed_ns{0};
    std::uint64_t ticket{0}, position{0}, slot_index{0};
    std::uint64_t request_slot_sequence{0}, completion_slot_sequence{0};
    std::uint64_t completion_request_id{0}, completion_modeled_ns{0};
    std::uint32_t completion_status{0};
};

__device__ void first_fault_record(const SharedControlHeader* header,
                                   const hbfsim::device::DeviceTimingState* state,
                                   std::uint64_t expected_generation,
                                   const FirstFaultObservation& observation)
{
    const auto config = __hbfsim_first_fault_config;
    if (config.magic != hbfsim::device::kFirstFaultConfigMagic ||
        config.schema_version != hbfsim::device::kFirstFaultSchemaVersion ||
        config.struct_bytes != sizeof(config) || config.enabled != 1 ||
        config.epoch == 0 || config.compact_address == 0 ||
        config.record_address == 0) return;
    const auto reason = static_cast<std::uint32_t>(observation.reason);
    const auto phase = static_cast<std::uint32_t>(observation.phase);
    const auto status = static_cast<std::uint32_t>(observation.status);
    if (config.compact_address != 0 && reason >= 1 && reason <= 5 &&
        phase >= 1 && phase <= 5 && status >= 2 && status <= 7) {
        constexpr std::uint64_t compact_magic = 0x4846ULL;
        constexpr std::uint64_t compact_schema = 2ULL;
        const std::uint64_t compact = (compact_magic << 48) |
            (compact_schema << 44) |
            (static_cast<std::uint64_t>(reason) << 40) |
            (static_cast<std::uint64_t>(phase) << 36) |
            (static_cast<std::uint64_t>(status) << 28) |
            (config.epoch & 0x0fffffffULL);
        system_release(reinterpret_cast<std::uint64_t*>(
            config.compact_address), compact);
    }
    // This CAS targets a CUDA module global.  It never touches mapped host
    // memory and therefore remains valid when HostNativeAtomicSupported == 0.
    if (atomicCAS(&__hbfsim_first_fault_claimed, 0U, 1U) != 0U) return;
    auto* record = reinterpret_cast<hbfsim::device::FirstFaultRecord*>(
        config.record_address);
    record->schema_version = config.schema_version;
    record->epoch = config.epoch;
    for (unsigned i = 0; i != 4; ++i)
        record->module_identity[i] = config.module_identity[i];
    record->status = static_cast<std::uint32_t>(observation.status);
    record->reason = static_cast<std::uint32_t>(observation.reason);
    record->phase = static_cast<std::uint32_t>(observation.phase);
    record->reserved0 = 0;
    record->valid_bits = observation.valid_bits;
    record->gpu_now_ns = gpu_time_ns();
    record->arrival_ns = observation.arrival_ns;
    record->deadline_ns = observation.deadline_ns;
    record->target_ns = observation.target_ns;
    record->heartbeat_value = observation.heartbeat_value;
    record->heartbeat_observed_ns = observation.heartbeat_observed_ns;
    record->heartbeat_current =
        header != nullptr ? system_acquire(&header->heartbeat_ns) : 0;
    record->shutdown = header != nullptr ? system_acquire(&header->shutdown) : 0;
    record->fault = header != nullptr ? system_acquire(&header->fault) : 0;
    record->expected_generation = expected_generation;
    record->header_generation =
        header != nullptr ? system_acquire(&header->control_generation) : 0;
    if (state != nullptr) {
        record->sidecar_generation = device_acquire(&state->generation);
        record->sidecar_poisoned = device_acquire(&state->poisoned);
        record->valid_bits |= hbfsim::device::FirstFaultHasSidecar;
    } else {
        record->sidecar_generation = 0;
        record->sidecar_poisoned = 0;
    }
    record->ticket = observation.ticket;
    record->position = observation.position;
    record->slot_index = observation.slot_index;
    record->ring_capacity = header != nullptr ? header->ring_capacity : 0;
    record->request_slot_sequence = observation.request_slot_sequence;
    record->completion_slot_sequence = observation.completion_slot_sequence;
    record->device_request_producer =
        state != nullptr ? device_acquire(&state->request_producer) : 0;
    record->device_completion_consumer =
        state != nullptr ? device_acquire(&state->completion_consumer) : 0;
    record->host_request_consumer =
        header != nullptr ? system_acquire(&header->request_consumer) : 0;
    record->host_completion_producer =
        header != nullptr ? system_acquire(&header->completion_producer) : 0;
    record->admission_count = state != nullptr
        ? device_acquire(&state->admission_count)
        : (header != nullptr ? system_acquire(&header->admission_state) : 0);
    record->completion_request_id = observation.completion_request_id;
    record->completion_modeled_ns = observation.completion_modeled_ns;
    record->completion_status = observation.completion_status;
    record->block_x = blockIdx.x;
    record->block_y = blockIdx.y;
    record->block_z = blockIdx.z;
    record->thread_x = threadIdx.x;
    record->thread_y = threadIdx.y;
    record->thread_z = threadIdx.z;
    std::uint32_t diagnostic_lane;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(diagnostic_lane));
    record->lane = diagnostic_lane;
    record->reserved1 = 0;
    system_release(&record->ready, hbfsim::device::kFirstFaultReadyMagic);
}

struct EvalDelayClock {
    __device__ __forceinline__ std::uint64_t operator()() const
    {
        std::uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) : : "memory");
        return now;
    }
};

// Keep a separately inspectable PTX boundary: no mapped host-control loads,
// memory operations or liveness polling may enter the measured clock interval.
__device__ __noinline__ hbfsim::device::EvalDelayInterval eval_delay_clock_wait(
    std::uint64_t delay_ns, std::uint64_t timeout_ns)
{
    return hbfsim::device::eval_delay_clock_interval(
        delay_ns, timeout_ns, EvalDelayClock{});
}

__device__ bool eval_delay_control_ready(
    const SharedControlHeader* header, std::uint64_t expected_generation)
{
    return system_acquire(&header->shutdown) == 0 &&
           system_acquire(&header->fault) == 0 &&
           system_acquire(&header->heartbeat_ns) != 0 &&
           system_acquire(&header->control_generation) == expected_generation;
}

#if defined(HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC
__device__ bool eval_chain_record(
    const hbfsim::device::EvalChainDiagnosticConfig& config,
    const hbfsim::device::EvalChainProducer& producer,
    hbfsim::device::EvalChainEventClass event_class, std::uint64_t address,
    std::uint32_t bytes, std::uint32_t operation, std::uint64_t begin_ns,
    std::uint64_t end_ns, RequestStatus status)
{
    const auto storage = hbfsim::device::eval_chain_storage(config,
                                                            producer.row);
    if (producer.valid == 0 || storage.valid == 0) return false;
    auto* row = reinterpret_cast<hbfsim::device::EvalChainRow*>(
        static_cast<std::uintptr_t>(storage.row_address));
    // One validated producer owns each row and the host reads only after the
    // launch completes, so these row-local updates need no shared atomics.
    const auto writer_observed = row->writer_observed;
    if (writer_observed == 0) {
        row->launch_epoch = config.launch_epoch;
        row->writer_thread_id = producer.thread_id;
        row->writer_observed = 1;
    } else if (writer_observed != 1 ||
               row->launch_epoch != config.launch_epoch ||
               row->writer_thread_id != producer.thread_id) {
        return false;
    }

    const auto index = row->event_count++;
    switch (event_class) {
        case hbfsim::device::EvalChainEventClass::CoveredLoad:
            ++row->counters.covered_accesses;
            row->counters.covered_bytes += bytes;
            break;
        case hbfsim::device::EvalChainEventClass::ChainOutputStore:
        case hbfsim::device::EvalChainEventClass::BlockOutputStore:
            ++row->counters.bypass_accesses;
            row->counters.bypass_bytes += bytes;
            break;
        case hbfsim::device::EvalChainEventClass::Rejected:
            ++row->counters.rejected_accesses;
            break;
        default:
            return false;
    }
    const auto slot = hbfsim::device::eval_chain_slot(config, producer.row,
                                                       index);
    if (slot.valid == 0) {
        ++row->counters.trace_overflow;
        return false;
    }
    auto* event = reinterpret_cast<hbfsim::device::EvalChainEvent*>(
        static_cast<std::uintptr_t>(slot.address));
    *event = {producer.thread_id, address, index, begin_ns, end_ns, bytes,
              operation, static_cast<std::uint32_t>(event_class),
              static_cast<std::uint32_t>(status)};
    return true;
}
#endif

// Caps for the clamped wait sleeps. The backoff cap matches the ceiling the
// old doubling schedule reached, and the PTX ISA caps one nanosleep at about
// 1 ms anyway. Below the spin floor a nanosleep costs more than it saves, and
// spinning the tail is what absorbs the ISA's [0, 2*t] approximation.
constexpr std::uint32_t kWaitBackoffCapNs = 1048576U;
constexpr std::uint32_t kWaitSpinFloorNs = 64U;
// FAST-path waits nap at most kWaitLivenessNapCapNs at a time, so a shutdown
// or fault is seen at most about one liveness-poll interval plus one nap after
// it is raised.
using hbfsim::device::kWaitLivenessNapCapNs;

__device__ void bounded_sleep(std::uint32_t& delay_ns)
{
    __nanosleep(delay_ns);
    delay_ns = delay_ns < 524288U ? delay_ns * 2U : 1048576U;
}

__device__ std::uint32_t lane_id()
{
    std::uint32_t lane;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
}

__device__ ResolveResult fail(std::uint64_t address,
                              RequestStatus status)
{
    return {.address = address,
            .status = static_cast<std::uint32_t>(status),
            .reserved = 0};
}

__device__ const SharedRangeRecord* find_range(
    const SharedRangeRecord* ranges, std::uint32_t count,
    std::uint64_t address)
{
    const auto index = hbfsim::device::find_range_index(
        ranges, count, address);
    return index == count ? nullptr : &ranges[index];
}

struct WaitState {
    std::uint64_t deadline_ns;
    std::uint64_t heartbeat_value;
    std::uint64_t heartbeat_observed_ns;
    std::uint32_t sleep_ns{64};
    std::uint32_t scaled_nap_ns{0};  // longest nap for a slowed device, 0: none
};

struct CompletionResult {
    RequestStatus status{RequestStatus::IoError};
    std::uint64_t frame_address{0};
    std::uint32_t admitted{0};
    // FAST path only: max(0, target - arrival) and the GPU-clock time spent
    // waiting for it (0 under zero-injected wait).
    std::uint64_t charged_wait_ns{0};
    std::uint64_t realized_wait_ns{0};
    // 1 when the page went through the per-launch charge filter, so every
    // later access of it in this launch has the same outcome (FAST
    // pre-filter, include/hbfsim/fast_prefilter.hpp).
    std::uint32_t launch_filtered{0};
};

__device__ bool access_accounting_enabled()
{
    const auto config = __hbfsim_access_accounting_config;
    return config.magic == hbfsim::device::kAccessAccountingMagic &&
           config.version == hbfsim::device::kAccessAccountingVersion &&
           config.struct_bytes == sizeof(config) && config.enabled == 1;
}

// Module globals written by the host only while no launch of the module is
// running (binding, activation, invalidation after quiesce); a launch sees
// them as constants, so a plain load is enough.
__device__ std::uint64_t module_constant(const unsigned long long* address)
{
    return *reinterpret_cast<const volatile unsigned long long*>(address);
}

// The static checks of the host-mapped control header the helper relies on,
// and the live generation.
__device__ bool control_header_valid(const SharedControlHeader* header,
                                     std::uint64_t expected_generation)
{
    const auto capacity = header->ring_capacity;
    const auto expected_range_offset = sizeof(SharedControlHeader);
    const auto expected_request_offset =
        expected_range_offset +
        sizeof(SharedRangeRecord) * hbfsim::device::kRangeCapacity;
    const auto expected_completion_offset =
        expected_request_offset + sizeof(SharedRequestSlot) * capacity;
    const auto expected_page_offset =
        expected_completion_offset + sizeof(SharedCompletionSlot) * capacity;
    const auto expected_region_bytes =
        expected_page_offset + sizeof(hbfsim::device::PageEntry) * capacity;
    return header->magic == hbfsim::device::kControlMagic &&
           header->abi_version == hbfsim::device::kControlAbiVersion &&
           header->header_bytes == sizeof(SharedControlHeader) &&
           header->range_capacity == hbfsim::device::kRangeCapacity &&
           hbfsim::device::valid_ring_capacity(capacity) &&
           header->page_capacity == capacity &&
           header->range_offset == expected_range_offset &&
           header->request_offset == expected_request_offset &&
           header->completion_offset == expected_completion_offset &&
           header->page_offset == expected_page_offset &&
           header->region_bytes == expected_region_bytes &&
           header->timing_model <= 2 && header->read_latency_ns != 0 &&
           header->program_latency_ns != 0 &&
           header->aggregate_bandwidth_bytes_per_s != 0 &&
           system_acquire(&header->control_generation) == expected_generation;
}

// The range a lane's access starts in (if any) and, for an access that starts
// outside every range, the next range above it; both copied out of the table
// so a later change of the table cannot change them under the lane.
struct RangeFind {
    bool inside{false};
    bool overlap{false};
    SharedRangeRecord record{};
    SharedRangeRecord next{};
};

__device__ RangeFind find_in_table(const SharedRangeRecord* ranges,
                                   std::uint32_t count, std::uint64_t address,
                                   std::uint32_t bytes)
{
    RangeFind found{};
    const auto index = hbfsim::device::find_range_index(ranges, count, address);
    if (index != count) {
        found.record = ranges[index];
        found.inside = address >= found.record.base &&
                       address - found.record.base < found.record.length;
    }
    if (!found.inside) {
        // find_range keys on the START address only; see the overlap check
        // in __hbfsim_resolve.
        const auto successor = index == count ? 0U : index + 1U;
        if (successor < count) {
            found.next = ranges[successor];
            found.overlap = hbfsim::device::range_overlaps(found.next, address, bytes);
        }
    }
    return found;
}

__device__ const hbfsim::device::ControlSnapshot* control_snapshot_of(
    const hbfsim::device::DeviceTimingState* state)
{
    return reinterpret_cast<const hbfsim::device::ControlSnapshot*>(
        reinterpret_cast<const std::byte*>(state) +
        sizeof(hbfsim::device::DeviceTimingState) +
        sizeof(hbfsim::device::DeviceWaitTrack));
}

// Opens the device copy of the range table (control_snapshot.cuh): sequence
// first, with acquire, then the rest of the head.
__device__ hbfsim::device::control_snapshot::View open_control_snapshot(
    const hbfsim::device::ControlSnapshot* snapshot,
    std::uint64_t control_address, std::uint64_t expected_generation)
{
    hbfsim::device::ControlSnapshotHead head{};
    head.sequence = device_acquire(&snapshot->head.sequence);
    head.magic = snapshot->head.magic;
    head.control_address = snapshot->head.control_address;
    head.generation = snapshot->head.generation;
    head.range_count = snapshot->head.range_count;
    head.envelope_begin = snapshot->head.envelope_begin;
    head.envelope_end = snapshot->head.envelope_end;
    return hbfsim::device::control_snapshot::open(head, *snapshot, control_address,
                                                  expected_generation);
}

__device__ void account_add(std::uint64_t* field, std::uint64_t value)
{
    if (value == 0) return;
    auto observed = system_acquire(field);
    for (;;) {
        const bool overflow = value > UINT64_MAX - observed;
        const auto desired = overflow ? UINT64_MAX : observed + value;
        auto expected = observed;
        if (system_compare_exchange(field, expected, desired)) {
            if (overflow) {
                (void)system_fetch_add(
                    &__hbfsim_access_accounting_counters.counter_overflow, 1);
            }
            return;
        }
        observed = expected;
    }
}

// The FAST channel tail (reserve_channel in hbf_device.cuh), in device
// memory (GPU-exclusive producer) or in the host-mapped header.
template <cuda::thread_scope Scope>
struct ChannelTail {
    std::uint64_t* word;
    __device__ std::uint64_t load() const
    {
        return cuda::atomic_ref<std::uint64_t, Scope>(*word).load(
            cuda::memory_order_relaxed);
    }
    __device__ void fetch_max(std::uint64_t value) const
    {
        (void)cuda::atomic_ref<std::uint64_t, Scope>(*word).fetch_max(
            value, cuda::memory_order_relaxed);
    }
    __device__ std::uint64_t fetch_add(std::uint64_t value) const
    {
        return cuda::atomic_ref<std::uint64_t, Scope>(*word).fetch_add(
            value, cuda::memory_order_relaxed);
    }
};

__device__ hbfsim::device::ChannelSlot reserve_fast_channel(
    SharedControlHeader* header, hbfsim::device::DeviceTimingState* state,
    std::uint64_t arrival_ns, std::uint64_t transfer_ns)
{
    if (state != nullptr) {
        ChannelTail<cuda::thread_scope_device> tail{&state->fast_channel_tail_ns};
        return hbfsim::device::reserve_channel(tail, arrival_ns, transfer_ns);
    }
    ChannelTail<cuda::thread_scope_system> tail{&header->fast_channel_tail_ns};
    return hbfsim::device::reserve_channel(tail, arrival_ns, transfer_ns);
}

struct SystemCounter {
    std::uint64_t* word;
    __device__ std::uint64_t load() const { return system_acquire(word); }
    __device__ bool cas(std::uint64_t& expected, std::uint64_t desired) const
    {
        return system_compare_exchange(word, expected, desired);
    }
};

// Adds the 32-bit values of the lanes in mask to one counter with a single
// atomic from the lowest lane. Every lane in mask must call this with the
// same field. If the total would saturate the counter, the lanes replay
// their own adds in lane order with the scalar rule (account_add), which
// keeps saturation and counter_overflow per lane.
__device__ void account_cohort(std::uint32_t mask, std::uint32_t field_index,
                               std::uint32_t value)
{
    namespace ua = hbfsim::device::uniform_account;
    if (field_index == ua::kNoField) return;
    auto* field = reinterpret_cast<std::uint64_t*>(
                      &__hbfsim_access_accounting_counters) + field_index;
    const auto sum =
        static_cast<std::uint64_t>(__reduce_add_sync(mask, value & 0xffffU)) +
        (static_cast<std::uint64_t>(__reduce_add_sync(mask, value >> 16)) << 16);
    const auto leader = __ffs(static_cast<int>(mask)) - 1;
    std::uint32_t fallback = 0;
    if (static_cast<int>(lane_id()) == leader && sum != 0) {
        SystemCounter counter{field};
        if (ua::can_fetch_add(counter.load(), sum)) {
            (void)system_fetch_add(field, sum);
        } else {
            fallback = ua::try_commit(counter, sum) == ua::Commit::Fallback ? 1U : 0U;
        }
    }
    if (__shfl_sync(mask, fallback, leader) == 0) return;
    for (std::uint32_t lane = 0; lane < 32; ++lane) {
        if (((mask >> lane) & 1U) == 0) continue;
        if (lane_id() == lane) account_add(field, value);
        __syncwarp(mask);
    }
}

// Request accounting of one warp call of __hbfsim_resolve, once the lanes'
// outcomes are known. Every lane in entry calls it; one atomic per counter
// and lane class.
__device__ void account_warp(std::uint32_t entry,
                             hbfsim::device::uniform_account::LaneClass lane_class,
                             std::uint32_t bytes, std::uint32_t intersection,
                             bool request, bool translation_failed)
{
    namespace ua = hbfsim::device::uniform_account;
    account_cohort(entry, ua::kSupportedAccessesField, 1);
    account_cohort(entry, ua::kSupportedBytesField, bytes);
    const auto cohort =
        __match_any_sync(entry, static_cast<std::uint32_t>(lane_class));
    const auto fields = ua::class_fields(lane_class);
    for (int k = 0; k < 3; ++k) {
        account_cohort(cohort, fields.access_fields[k], 1);
        account_cohort(cohort, fields.byte_fields[k],
                       fields.byte_value_is_access_bytes ? bytes : intersection);
    }
    const auto requests = __ballot_sync(entry, request);
    if (request) account_cohort(requests, ua::kServiceRequestsField, 1);
    const auto failed = __ballot_sync(entry, translation_failed);
    if (translation_failed) {
        account_cohort(failed, ua::kTranslationFailedAccessesField, 1);
        account_cohort(failed, ua::kTranslationFailedBytesField, intersection);
    }
}

__device__ std::uint64_t range_intersection_bytes(
    const SharedRangeRecord& range, std::uint64_t address,
    std::uint32_t bytes)
{
    if (bytes == 0 || range.length > UINT64_MAX - range.base ||
        bytes > UINT64_MAX - address) return 0;
    const auto access_end = address + bytes;
    const auto range_end = range.base + range.length;
    const auto begin = address > range.base ? address : range.base;
    const auto end = access_end < range_end ? access_end : range_end;
    return end > begin ? end - begin : 0;
}

__device__ RequestStatus poll_liveness(const SharedControlHeader* header,
                                       WaitState& wait)
{
    const auto now = gpu_time_ns();
    if (now >= wait.deadline_ns) {
        return RequestStatus::Timeout;
    }
    if (system_acquire(&header->shutdown) != 0 ||
        system_acquire(&header->fault) != 0) {
        return RequestStatus::DaemonLost;
    }
    const auto heartbeat = system_acquire(&header->heartbeat_ns);
    if (heartbeat == 0) {
        return RequestStatus::DaemonLost;
    }
    if (heartbeat != wait.heartbeat_value) {
        wait.heartbeat_value = heartbeat;
        wait.heartbeat_observed_ns = now;
    } else if (header->heartbeat_timeout_ns == 0 ||
               now - wait.heartbeat_observed_ns >=
                   header->heartbeat_timeout_ns) {
        return RequestStatus::DaemonLost;
    }
    bounded_sleep(wait.sleep_ns);
    return RequestStatus::Pending;
}

// Longest nap between two polls of the host-mapped ring. Each poll is a PCIe
// read, so it grows with the number of requests in flight; the old backoff
// reached 1 ms and left a mostly idle ring waiting for sleeping warps.
__device__ std::uint32_t ring_nap_cap_ns(const hbfsim::device::DeviceTimingState* state)
{
    if (state == nullptr) return kWaitBackoffCapNs;
    const auto consumed = device_acquire(&state->completion_consumer);
    const auto produced = device_acquire(&state->request_producer);
    const auto nap = produced > consumed ? (produced - consumed) * 32 : 0;
    return static_cast<std::uint32_t>(nap < 1024 ? 1024 : nap > 65536 ? 65536 : nap);
}
constexpr std::uint64_t kRingLivenessIntervalNs = 200'000;

// With a slowed device (time_scale in the thousands, HBFSIM_COMPREHENSIVE_CLOCK)
// thousands of warps wait for milliseconds. Polling every 65 us, they take the
// PCIe bandwidth that new requests need. A nap of 32 ns of device time does not
// show in the result.
__device__ std::uint32_t scaled_nap_ns(std::uint32_t time_scale)
{
    if (time_scale < 1000) return 0;
    const auto nap = std::uint64_t{time_scale} * 32;
    return static_cast<std::uint32_t>(nap < kWaitBackoffCapNs ? nap : kWaitBackoffCapNs);
}
__device__ std::uint32_t nap_cap_ns(const hbfsim::device::DeviceTimingState* state, const WaitState& wait)
{
    const auto cap = ring_nap_cap_ns(state);
    return cap > wait.scaled_nap_ns ? cap : wait.scaled_nap_ns;
}
__device__ std::uint64_t liveness_interval_ns(const WaitState& wait)
{
    return kRingLivenessIntervalNs + std::uint64_t{wait.scaled_nap_ns} * 16;
}

__device__ RequestStatus reserve_request(
    SharedControlHeader* header, hbfsim::device::DeviceTimingState* state,
    SharedRequestSlot* requests, SharedCompletionSlot* completions,
    const hbfsim::device::HbfRequest& request, WaitState& wait,
    std::uint64_t& ticket)
{
    auto admission = state != nullptr
                         ? device_acquire(&state->admission_count)
                         : system_acquire(&header->admission_state);
    for (;;) {
        if ((admission & hbfsim::device::kAdmissionClosedBit) != 0 ||
            (admission & hbfsim::device::kAdmissionCountMask) ==
                hbfsim::device::kAdmissionCountMask) {
            FirstFaultObservation observed{};
            observed.reason = hbfsim::device::FirstFaultReason::ReferenceReserve;
            observed.phase = hbfsim::device::FirstFaultPhase::ReserveSlot;
            observed.status = RequestStatus::IoError;
            observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                                  hbfsim::device::FirstFaultHasDeadline |
                                  hbfsim::device::FirstFaultHasHeartbeat;
            observed.arrival_ns = request.arrival_ns;
            observed.deadline_ns = wait.deadline_ns;
            observed.heartbeat_value = wait.heartbeat_value;
            observed.heartbeat_observed_ns = wait.heartbeat_observed_ns;
            first_fault_record(header, state, header->control_generation, observed);
            return RequestStatus::IoError;
        }
        auto expected = admission;
        if (state != nullptr
                ? device_compare_exchange(&state->admission_count, expected,
                                          admission + 1)
                : system_compare_exchange(&header->admission_state, expected,
                                          admission + 1)) {
            break;
        }
        admission = expected;
    }
    // The GPU is the only producer, so a warp takes its ring position once and
    // then waits for that slot. Competing for the position with compare-and-swap
    // made every waiting warp re-read the host-mapped slot for each success,
    // and the cost of a request grew with the number of warps in flight.
    auto position = state != nullptr
                        ? device_fetch_add(&state->request_producer, 1)
                        : system_acquire(&header->request_producer);
    auto next_admission_check = std::uint64_t{0};
    for (;;) {
        const auto check_ns = state != nullptr ? gpu_time_ns() : 0;
        if (check_ns >= next_admission_check &&
            (next_admission_check = check_ns + liveness_interval_ns(wait),
             system_acquire(&header->admission_state) &
             hbfsim::device::kAdmissionClosedBit) != 0) {
            state != nullptr
                ? device_fetch_sub_release(&state->admission_count, 1)
                : system_fetch_sub_release(&header->admission_state, 1);
            FirstFaultObservation observed{};
            observed.reason = hbfsim::device::FirstFaultReason::ReferenceReserve;
            observed.phase = hbfsim::device::FirstFaultPhase::ReserveSlot;
            observed.status = RequestStatus::IoError;
            observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                                  hbfsim::device::FirstFaultHasDeadline |
                                  hbfsim::device::FirstFaultHasHeartbeat |
                                  hbfsim::device::FirstFaultHasRing;
            observed.arrival_ns = request.arrival_ns;
            observed.deadline_ns = wait.deadline_ns;
            observed.heartbeat_value = wait.heartbeat_value;
            observed.heartbeat_observed_ns = wait.heartbeat_observed_ns;
            observed.position = position;
            observed.slot_index = position & (header->ring_capacity - 1);
            first_fault_record(header, state, header->control_generation, observed);
            return RequestStatus::IoError;
        }
        auto& request_slot =
            requests[position & (header->ring_capacity - 1)];
        auto& completion_slot =
            completions[position & (header->ring_capacity - 1)];
        const auto request_sequence = system_acquire(&request_slot.sequence);
        const auto completion_sequence =
            system_acquire(&completion_slot.sequence);
        const auto request_difference =
            static_cast<std::int64_t>(request_sequence - position);
        const auto completion_difference =
            static_cast<std::int64_t>(completion_sequence - position);
        if (request_difference == 0 && completion_difference == 0) {
            auto expected = position;
            if (state != nullptr ||
                system_compare_exchange(&header->request_producer,
                                        expected, position + 1)) {
                request_slot.value = request;
                request_slot.value.request_id = position + 1;
                request_slot.value.sequence = position;
                system_release(&request_slot.sequence, position + 1);
                state != nullptr
                ? device_fetch_sub_release(&state->admission_count, 1)
                : system_fetch_sub_release(&header->admission_state, 1);
                ticket = position;
                return RequestStatus::Ready;
            }
            position = expected;
            continue;
        }
        if (state == nullptr && request_difference > 0 && completion_difference > 0) {
            position = system_acquire(&header->request_producer);
            continue;
        }
        const auto liveness = poll_liveness(header, wait);
        const auto nap_cap = nap_cap_ns(state, wait);
        if (wait.sleep_ns > nap_cap) wait.sleep_ns = nap_cap;
        if (liveness != RequestStatus::Pending) {
            state != nullptr
                ? device_fetch_sub_release(&state->admission_count, 1)
                : system_fetch_sub_release(&header->admission_state, 1);
            FirstFaultObservation observed{};
            observed.reason = hbfsim::device::FirstFaultReason::Liveness;
            observed.phase = hbfsim::device::FirstFaultPhase::ReserveSlot;
            observed.status = liveness;
            observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                                  hbfsim::device::FirstFaultHasDeadline |
                                  hbfsim::device::FirstFaultHasHeartbeat |
                                  hbfsim::device::FirstFaultHasRing;
            observed.arrival_ns = request.arrival_ns;
            observed.deadline_ns = wait.deadline_ns;
            observed.heartbeat_value = wait.heartbeat_value;
            observed.heartbeat_observed_ns = wait.heartbeat_observed_ns;
            observed.position = position;
            observed.slot_index = position & (header->ring_capacity - 1);
            observed.request_slot_sequence = request_sequence;
            observed.completion_slot_sequence = completion_sequence;
            first_fault_record(header, state, header->control_generation, observed);
            return liveness;
        }
        if (state == nullptr) position = system_acquire(&header->request_producer);
    }
}

__device__ CompletionResult wait_for_completion(
    SharedControlHeader* header, hbfsim::device::DeviceTimingState* state,
    SharedCompletionSlot* completions, std::uint64_t ticket, WaitState& wait, std::uint64_t arrival_ns)
{
    auto& slot = completions[ticket & (header->ring_capacity - 1)];
    auto next_liveness = gpu_time_ns() + liveness_interval_ns(wait);
    wait.sleep_ns = 64;
    while (system_acquire(&slot.sequence) != ticket + 1) {
        const auto now = gpu_time_ns();
        if (now < next_liveness && now < wait.deadline_ns) {
            __nanosleep(wait.sleep_ns);
            const auto nap_cap = nap_cap_ns(state, wait);
            wait.sleep_ns = wait.sleep_ns * 2 < nap_cap ? wait.sleep_ns * 2 : nap_cap;
            continue;
        }
        next_liveness = now + liveness_interval_ns(wait);
        wait.sleep_ns = 64;
        const auto liveness = poll_liveness(header, wait);
        if (liveness != RequestStatus::Pending) {
            // fail_all publishes every exact terminal completion before its
            // release-store to the global fault word. Recheck the paired slot
            // after observing liveness failure so IoError/CopyError/etc. are
            // not collapsed into a synthesized DaemonLost status.
            if (system_acquire(&slot.sequence) != ticket + 1) {
                FirstFaultObservation observed{};
                observed.reason = hbfsim::device::FirstFaultReason::Liveness;
                observed.phase = hbfsim::device::FirstFaultPhase::WaitCompletion;
                observed.status = liveness;
                observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                                      hbfsim::device::FirstFaultHasDeadline |
                                      hbfsim::device::FirstFaultHasHeartbeat |
                                      hbfsim::device::FirstFaultHasTicket |
                                      hbfsim::device::FirstFaultHasRing;
                observed.arrival_ns = arrival_ns;
                observed.deadline_ns = wait.deadline_ns;
                observed.heartbeat_value = wait.heartbeat_value;
                observed.heartbeat_observed_ns = wait.heartbeat_observed_ns;
                observed.ticket = ticket;
                observed.position = ticket;
                observed.slot_index = ticket & (header->ring_capacity - 1);
                observed.completion_slot_sequence = system_acquire(&slot.sequence);
                first_fault_record(header, state, header->control_generation, observed);
                return {.status = liveness, .admitted = 1};
            }
            break;
        }
    }
    const auto completion = slot.value;
    system_release(&slot.sequence, ticket + header->ring_capacity);
    if (state != nullptr)
        (void)device_fetch_add(&state->completion_consumer, 1);
    else
        (void)system_fetch_add(&header->completion_consumer, 1);
    if (completion.request_id != ticket + 1 ||
        completion.status == static_cast<std::uint32_t>(
                                 RequestStatus::Pending) ||
        completion.status > static_cast<std::uint32_t>(
                                RequestStatus::DaemonLost)) {
        FirstFaultObservation observed{};
        observed.reason = hbfsim::device::FirstFaultReason::ReferenceCompletion;
        observed.phase = hbfsim::device::FirstFaultPhase::WaitCompletion;
        observed.status = RequestStatus::IoError;
        observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                              hbfsim::device::FirstFaultHasDeadline |
                              hbfsim::device::FirstFaultHasTicket |
                              hbfsim::device::FirstFaultHasRing |
                              hbfsim::device::FirstFaultHasCompletion;
        observed.arrival_ns = arrival_ns;
        observed.deadline_ns = wait.deadline_ns;
        observed.ticket = ticket;
        observed.position = ticket;
        observed.slot_index = ticket & (header->ring_capacity - 1);
        observed.completion_request_id = completion.request_id;
        observed.completion_status = completion.status;
        observed.completion_modeled_ns = completion.modeled_ns;
        first_fault_record(header, state, header->control_generation, observed);
        return {.status = RequestStatus::IoError, .admitted = 1};
    }
    const auto status = static_cast<RequestStatus>(completion.status);
    if (status != RequestStatus::Ready) {
        FirstFaultObservation observed{};
        observed.reason = hbfsim::device::FirstFaultReason::ReferenceCompletion;
        observed.phase = hbfsim::device::FirstFaultPhase::WaitCompletion;
        observed.status = status;
        observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                              hbfsim::device::FirstFaultHasDeadline |
                              hbfsim::device::FirstFaultHasTicket |
                              hbfsim::device::FirstFaultHasRing |
                              hbfsim::device::FirstFaultHasCompletion;
        observed.arrival_ns = arrival_ns;
        observed.deadline_ns = wait.deadline_ns;
        observed.ticket = ticket;
        observed.position = ticket;
        observed.slot_index = ticket & (header->ring_capacity - 1);
        observed.completion_request_id = completion.request_id;
        observed.completion_status = completion.status;
        observed.completion_modeled_ns = completion.modeled_ns;
        first_fault_record(header, state, header->control_generation, observed);
        return {.status = status, .admitted = 1};
    }
    const auto scaled = hbfsim::device::saturating_multiply(
        completion.modeled_ns, header->time_scale);
    const auto target = hbfsim::device::saturating_add(arrival_ns, scaled);
    // The third of the three modeled-target waits, and the worst of them.
    // bounded_sleep doubles a backoff that knows nothing about `target`, and
    // wait.sleep_ns is a reference that the completion-ring loop above has
    // already escalated -- by the time control reaches here it can sit at the
    // 1,048,576 ns cap, so a 10,000 ns modeled delay could be served by a
    // single ~1 ms nap. wait_sleep_ns never naps past half the remaining time,
    // which the PTX ISA's [0, 2*t] guarantee on __nanosleep makes safe.
    //
    // The bounded_sleep call that remains, on the completion-ring wait, is
    // correct and deliberately left alone: that loop waits on the host, whose
    // finish time is not known, so exponential backoff is the right policy.
    // What makes backoff wrong here is that the target IS known.
    while (gpu_time_ns() < target) {
        const auto now = gpu_time_ns();
        if (now >= wait.deadline_ns) {
            FirstFaultObservation observed{};
            observed.reason = hbfsim::device::FirstFaultReason::ReferenceCompletion;
            observed.phase = hbfsim::device::FirstFaultPhase::ReferenceTarget;
            observed.status = RequestStatus::Timeout;
            observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                                  hbfsim::device::FirstFaultHasDeadline |
                                  hbfsim::device::FirstFaultHasTarget |
                                  hbfsim::device::FirstFaultHasTicket |
                                  hbfsim::device::FirstFaultHasRing |
                                  hbfsim::device::FirstFaultHasCompletion;
            observed.arrival_ns = arrival_ns;
            observed.deadline_ns = wait.deadline_ns;
            observed.target_ns = target;
            observed.ticket = ticket;
            observed.position = ticket;
            observed.slot_index = ticket & (header->ring_capacity - 1);
            observed.completion_request_id = completion.request_id;
            observed.completion_status = completion.status;
            observed.completion_modeled_ns = completion.modeled_ns;
            first_fault_record(header, state, header->control_generation, observed);
            return {.status = RequestStatus::Timeout, .admitted = 1};
        }
        const auto nap = hbfsim::device::wait_sleep_ns(
            now, target, kWaitBackoffCapNs, kWaitSpinFloorNs);
        if (nap != 0) {
            __nanosleep(nap);
        }
    }
    return {.status = RequestStatus::Ready,
            .frame_address = completion.cache_frame_address,
            .admitted = 1};
}

__device__ CompletionResult resolve_leader(
    SharedControlHeader* header, hbfsim::device::DeviceTimingState* state,
    const SharedRangeRecord& range,
    const hbfsim::device::MediaDescriptor& media,
    std::uint32_t operation)
{
    const auto capacity = header->ring_capacity;
    if (capacity < hbfsim::device::kMinimumRingCapacity ||
        capacity > hbfsim::device::kMaximumRingCapacity ||
        (capacity & (capacity - 1)) != 0 ||
        header->request_timeout_ns == 0 ||
        header->heartbeat_timeout_ns == 0 || header->time_scale == 0) {
        return {.status = RequestStatus::Unsupported, .admitted = 0};
    }
    const auto arrival = gpu_time_ns();
    WaitState wait{.deadline_ns = hbfsim::device::saturating_add(
                       arrival, header->request_timeout_ns),
                   .heartbeat_value = system_acquire(&header->heartbeat_ns),
                   .heartbeat_observed_ns = arrival,
                   .scaled_nap_ns = scaled_nap_ns(header->time_scale)};
    if (wait.heartbeat_value == 0) {
        return {.status = RequestStatus::DaemonLost, .admitted = 0};
    }
    auto* base = reinterpret_cast<std::byte*>(header);
    auto* requests = reinterpret_cast<SharedRequestSlot*>(
        base + header->request_offset);
    auto* completions = reinterpret_cast<SharedCompletionSlot*>(
        base + header->completion_offset);
    const hbfsim::device::HbfRequest request{
        .request_id = 0,
        .sequence = 0,
        .arrival_ns = arrival,
        .logical_address = media.logical_address,
        .deadline_ns = wait.deadline_ns,
        .bytes = media.bytes,
        .range_id = range.range_id,
        .stream_id = range.stream_id,
        .operation = operation,
        .page_generation = 0,
        .flags = 0,
    };
    std::uint64_t ticket = 0;
    const auto reserved = reserve_request(header, state, requests, completions, request, wait, ticket);
    return reserved == RequestStatus::Ready
               ? wait_for_completion(header, state, completions, ticket, wait, arrival)
               : CompletionResult{.status = reserved, .admitted = 0};
}

// Completes one FAST-path page group: adds its wait to the per-context wait
// counters (GPU-exclusive producer only) and hands the charge to the caller,
// which folds it into the warp's critical wait.
__device__ CompletionResult fast_ready(
    hbfsim::device::DeviceTimingState* state, std::uint64_t arrival,
    std::uint64_t target, std::uint64_t wait_begin, std::uint64_t wait_end)
{
    CompletionResult result{.status = RequestStatus::Ready, .admitted = 1};
    if (target <= arrival) {
        return result;
    }
    result.charged_wait_ns = target - arrival;
    result.realized_wait_ns = wait_end > wait_begin ? wait_end - wait_begin : 0;
    if (state != nullptr) {
        (void)device_fetch_add(&state->wait_events, 1);
        (void)device_fetch_add(&state->charged_wait_ns, result.charged_wait_ns);
        if (result.realized_wait_ns != 0) {
            (void)device_fetch_add(&state->realized_wait_ns,
                                   result.realized_wait_ns);
        }
    }
    return result;
}

// Adds one warp step (the largest charge among the warp's page groups in this
// access) to the warp's cumulative wait in this launch, and raises the
// launch's maximum, adding the increase to critical_wait_ns. Called by one
// lane per warp.
__device__ void record_warp_critical_wait(
    hbfsim::device::DeviceTimingState* state, std::uint64_t step_ns)
{
    using hbfsim::device::kWaitTrackLaunchSlots;
    using hbfsim::device::kWaitTrackSms;
    using hbfsim::device::kWaitTrackValueBits;
    using hbfsim::device::kWaitTrackWarpsPerSm;
    auto* track = reinterpret_cast<hbfsim::device::DeviceWaitTrack*>(state + 1);
    std::uint32_t sm = 0;
    std::uint32_t hardware_warp = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    asm volatile("mov.u32 %0, %%warpid;" : "=r"(hardware_warp));
    const auto grid = grid_epoch();
    const auto block = static_cast<std::uint64_t>(blockIdx.x) +
                       static_cast<std::uint64_t>(gridDim.x) *
                           (blockIdx.y + static_cast<std::uint64_t>(gridDim.y) *
                                             blockIdx.z);
    const auto thread = threadIdx.x +
                        blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const auto warps_per_block =
        (blockDim.x * blockDim.y * blockDim.z + warpSize - 1) / warpSize;
    const auto warp = block * warps_per_block + thread / warpSize;
    auto& slot = track->warps[(sm % kWaitTrackSms) * kWaitTrackWarpsPerSm +
                              hardware_warp % kWaitTrackWarpsPerSm];
    // A hardware warp slot holds one warp at a time, so only this warp
    // touches the slot while it is resident; a different tag is a new warp.
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> slot_grid(slot.grid);
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> slot_warp(slot.warp);
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> slot_sum(
        slot.cumulative_ns);
    std::uint64_t cumulative = step_ns;
    if (slot_grid.load(cuda::memory_order_relaxed) == grid &&
        slot_warp.load(cuda::memory_order_relaxed) == warp) {
        cumulative += slot_sum.load(cuda::memory_order_relaxed);
    } else {
        slot_grid.store(grid, cuda::memory_order_relaxed);
        slot_warp.store(warp, cuda::memory_order_relaxed);
    }
    slot_sum.store(cumulative, cuda::memory_order_relaxed);

    constexpr std::uint64_t value_mask = (std::uint64_t{1} << kWaitTrackValueBits) - 1;
    constexpr std::uint64_t tag_mask =
        (std::uint64_t{1} << (64 - kWaitTrackValueBits)) - 1;
    const auto value = cumulative < value_mask ? cumulative : value_mask;
    const auto tag = (grid / kWaitTrackLaunchSlots) & tag_mask;
    auto* entry = &track->launch_max[grid % kWaitTrackLaunchSlots];
    auto observed = device_acquire(entry);
    for (;;) {
        const auto observed_tag = observed >> kWaitTrackValueBits;
        const auto observed_value = observed & value_mask;
        std::uint64_t increase = 0;
        if (observed_tag != tag || observed == 0) {
            increase = value;
        } else if (value > observed_value) {
            increase = value - observed_value;
        } else {
            return;
        }
        const auto desired = (tag << kWaitTrackValueBits) | value;
        auto expected = observed;
        if (device_compare_exchange(entry, expected, desired)) {
            (void)device_fetch_add(&state->critical_wait_ns, increase);
            return;
        }
        observed = expected;
    }
}

// Architecture-pool fast path, used only when the context published an
// ArchPoolTable (profile "pools"; docs/reference/arch-pools.md). The target
// comes from hbfsim::arch::arch_access (per-launch filter, HBM cache tags,
// per-pool stack/link tails); the wait loop and failure reporting are the
// single-channel path's, verbatim.
__device__ CompletionResult resolve_arch_pool(
    SharedControlHeader* header, const SharedControlHeader* config,
    hbfsim::device::DeviceTimingState* state,
    hbfsim::arch::ArchPoolTable& table, const SharedRangeRecord& range,
    const hbfsim::device::MediaDescriptor& media, std::uint32_t operation,
    bool zero_injected_wait)
{
    const auto pool = hbfsim::arch::select_pool(table, range.reserved1);
    if (!pool.valid || media.bytes == 0 || config->time_scale == 0) {
        return {.status = RequestStatus::Unsupported, .admitted = 0};
    }
    const auto arrival = gpu_time_ns();
    hbfsim::arch::DeviceArchOps ops{};
    const auto outcome = hbfsim::arch::arch_access(
        ops, table, pool.index, media.logical_address / media.bytes,
        media.bytes, operation, arrival, grid_epoch(), config->time_scale,
        range.base + (media.logical_address - range.file_offset));
    if (!outcome.valid) {
        return {.status = RequestStatus::Unsupported, .admitted = 0};
    }
    const auto target = outcome.ready_ns;
    const auto deadline = hbfsim::device::saturating_add(
        arrival, config->request_timeout_ns);
    const auto wait_begin = gpu_time_ns();
    std::uint64_t next_liveness_poll = hbfsim::device::saturating_add(
        wait_begin, hbfsim::device::kLivenessPollIntervalNs);
    while (!zero_injected_wait && gpu_time_ns() < target) {
        const auto now = gpu_time_ns();
        if (now >= deadline) {
            FirstFaultObservation observed{};
            observed.reason = hbfsim::device::FirstFaultReason::FastWait;
            observed.phase = hbfsim::device::FirstFaultPhase::FastTarget;
            observed.status = RequestStatus::Timeout;
            observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                                  hbfsim::device::FirstFaultHasDeadline |
                                  hbfsim::device::FirstFaultHasTarget;
            observed.arrival_ns = arrival;
            observed.deadline_ns = deadline;
            observed.target_ns = target;
            first_fault_record(header, state, header->control_generation, observed);
            return {.status = RequestStatus::Timeout, .admitted = 1};
        }
        if (hbfsim::device::liveness_poll_due(now, next_liveness_poll) &&
            (system_acquire(&header->shutdown) != 0 ||
             system_acquire(&header->fault) != 0)) {
            FirstFaultObservation observed{};
            observed.reason = hbfsim::device::FirstFaultReason::Liveness;
            observed.phase = hbfsim::device::FirstFaultPhase::FastTarget;
            observed.status = RequestStatus::DaemonLost;
            observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                                  hbfsim::device::FirstFaultHasDeadline |
                                  hbfsim::device::FirstFaultHasTarget;
            observed.arrival_ns = arrival;
            observed.deadline_ns = deadline;
            observed.target_ns = target;
            first_fault_record(header, state, header->control_generation, observed);
            return {.status = RequestStatus::DaemonLost, .admitted = 1};
        }
        const auto nap = hbfsim::device::wait_sleep_ns(
            now, target, kWaitLivenessNapCapNs, kWaitSpinFloorNs);
        if (nap != 0) {
            __nanosleep(nap);
        }
    }
    const auto wait_end = zero_injected_wait ? wait_begin : gpu_time_ns();
    if (outcome.charged) {
        (void)(state != nullptr ? device_fetch_add(&state->fast_requests, 1) : system_fetch_add(&header->fast_requests, 1));
        (void)(state != nullptr
                   ? device_fetch_add(&state->fast_modeled_ns, outcome.service_ns)
                   : system_fetch_add(&header->fast_modeled_ns, outcome.service_ns));
    }
    auto ready = fast_ready(state, arrival, target, wait_begin, wait_end);
    ready.launch_filtered =
        outcome.filter != hbfsim::arch::FilterOutcome::None ? 1U : 0U;
    return ready;
}

// header is the host-mapped control region (dynamic fields, reference path,
// fault records); config is where the fixed fields are read: the device copy
// of the header when the range lookup used it, else header itself.
__device__ CompletionResult resolve_fast_or_hybrid(
    SharedControlHeader* header, const SharedControlHeader* config,
    hbfsim::device::DeviceTimingState* state,
    const SharedRangeRecord& range,
    const hbfsim::device::MediaDescriptor& media,
    std::uint32_t operation)
{
    constexpr std::uint32_t kFast = 1;
    constexpr std::uint32_t kHybrid = 2;
    const auto empirical_enabled = config->empirical_flags != 0;
    if (empirical_enabled &&
        !hbfsim::device::empirical_control_valid(*config)) {
        return {.status = RequestStatus::Unsupported, .admitted = 0};
    }
    const auto sequence = (state != nullptr ? device_fetch_add(&state->fast_request_sequence, 1) : system_fetch_add(&header->fast_request_sequence, 1));
    const auto sample_key = media.logical_address ^
                            (static_cast<std::uint64_t>(range.range_id) << 32) ^
                            operation;
    const auto flags = config == header ? system_acquire(&header->reserved0)
                                        : config->reserved0;
    if (config->timing_model == kHybrid &&
        ((flags & hbfsim::control_flags::kHybridQuota)
             ? hbfsim::device::hybrid_quota_sample(
                   sequence, config->reference_sample_threshold,
                   config->reference_warmup_requests)
             : hbfsim::device::hybrid_reference_sample(
                   sequence, config->reference_warmup_requests,
                   config->reference_sample_threshold, sample_key))) {
        (void)(state != nullptr ? device_fetch_add(&state->reference_requests, 1) : system_fetch_add(&header->reference_requests, 1));
        return resolve_leader(header, state, range, media, operation);
    }
    if (config->timing_model != kFast && config->timing_model != kHybrid) {
        return {.status = RequestStatus::Unsupported, .admitted = 0};
    }
    const bool zero_injected_wait =
        (flags & hbfsim::control_flags::kZeroInjectedWait) != 0;
    const auto pools = arch_pool_lookup(config);
    if (pools.state == hbfsim::arch::TableState::Invalid) {
        return {.status = RequestStatus::Unsupported, .admitted = 0};
    }
    if (pools.table != nullptr) {
        return resolve_arch_pool(header, config, state, *pools.table, range, media,
                                 operation, zero_injected_wait);
    }

    if (empirical_enabled) {
        if (media.bytes != 4096 || range.page_bytes != 4096 ||
            media.logical_address % media.bytes != 0 ||
            config->time_scale == 0 || config->request_timeout_ns == 0) {
            return {.status = RequestStatus::Unsupported, .admitted = 0};
        }
        const auto page = media.logical_address / media.bytes;
        auto previous_state =
            (state != nullptr ? device_acquire(&state->empirical_burst_state) : system_acquire(&header->empirical_burst_state));
        hbfsim::device::EmpiricalRequestService request{};
        for (;;) {
            request = hbfsim::device::empirical_request_service(
                *config, previous_state, page, operation);
            if (!request.valid) {
                return {.status = RequestStatus::Unsupported, .admitted = 0};
            }
            auto expected = previous_state;
            if ((state != nullptr ? device_compare_exchange(&state->empirical_burst_state, expected, request.packed_state) : system_compare_exchange(&header->empirical_burst_state, expected, request.packed_state))) {
                break;
            }
            previous_state = expected;
        }

        const auto arrival = gpu_time_ns();
        const auto scaled_service = hbfsim::device::saturating_multiply(
            request.service_ns, config->time_scale);
        const auto target =
            reserve_fast_channel(header, state, arrival, scaled_service).end;
        const auto deadline = hbfsim::device::saturating_add(
            arrival, config->request_timeout_ns);
        // Sleep only as far as the modeled target allows. The old schedule
        // doubled from 64 ns without consulting the target and overshot it by
        // 63 percent on a 10,000 ns target; wait_sleep_ns takes at most half
        // the remaining time, which the PTX ISA's [0, 2*t] bound makes safe.
        const auto wait_begin = gpu_time_ns();
        std::uint64_t next_liveness_poll = hbfsim::device::saturating_add(
            wait_begin, hbfsim::device::kLivenessPollIntervalNs);
        while (!zero_injected_wait && gpu_time_ns() < target) {
            const auto now = gpu_time_ns();
            if (now >= deadline) {
                FirstFaultObservation observed{};
                observed.reason = hbfsim::device::FirstFaultReason::FastWait;
                observed.phase = hbfsim::device::FirstFaultPhase::FastTarget;
                observed.status = RequestStatus::Timeout;
                observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                                      hbfsim::device::FirstFaultHasDeadline |
                                      hbfsim::device::FirstFaultHasTarget;
                observed.arrival_ns = arrival;
                observed.deadline_ns = deadline;
                observed.target_ns = target;
                first_fault_record(header, state, header->control_generation, observed);
                return {.status = RequestStatus::Timeout, .admitted = 1};
            }
            if (hbfsim::device::liveness_poll_due(now, next_liveness_poll) &&
                (system_acquire(&header->shutdown) != 0 ||
                 system_acquire(&header->fault) != 0)) {
                FirstFaultObservation observed{};
                observed.reason = hbfsim::device::FirstFaultReason::Liveness;
                observed.phase = hbfsim::device::FirstFaultPhase::FastTarget;
                observed.status = RequestStatus::DaemonLost;
                observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                                      hbfsim::device::FirstFaultHasDeadline |
                                      hbfsim::device::FirstFaultHasTarget;
                observed.arrival_ns = arrival;
                observed.deadline_ns = deadline;
                observed.target_ns = target;
                first_fault_record(header, state, header->control_generation, observed);
                return {.status = RequestStatus::DaemonLost, .admitted = 1};
            }
            const auto nap = hbfsim::device::wait_sleep_ns(
                now, target, kWaitLivenessNapCapNs, kWaitSpinFloorNs);
            if (nap != 0) {
                __nanosleep(nap);
            }
        }
        const auto wait_end = zero_injected_wait ? wait_begin : gpu_time_ns();
        (void)(state != nullptr ? device_fetch_add(&state->fast_requests, 1) : system_fetch_add(&header->fast_requests, 1));
        (void)(state != nullptr ? device_fetch_add(&state->fast_modeled_ns,
                               request.service_ns) : system_fetch_add(&header->fast_modeled_ns, request.service_ns));
        return fast_ready(state, arrival, target, wait_begin, wait_end);
    }

    const auto base_latency = operation == 0 ? config->read_latency_ns
                                             : config->program_latency_ns;
    const auto transfer_ns = hbfsim::device::fast_transfer_ns(
        media.bytes, config->aggregate_bandwidth_bytes_per_s);
    if (base_latency == 0 || transfer_ns == 0 || config->time_scale == 0) {
        return {.status = RequestStatus::Unsupported, .admitted = 0};
    }
    const auto arrival = gpu_time_ns();
    const auto base_scaled = hbfsim::device::saturating_multiply(
        base_latency, config->time_scale);
    const auto transfer_scaled = hbfsim::device::saturating_multiply(
        transfer_ns, config->time_scale);
    const auto transfer_target =
        reserve_fast_channel(header, state, arrival, transfer_scaled).end;
    const auto latency_target = hbfsim::device::saturating_add(
        arrival, base_scaled);
    const auto target = latency_target > transfer_target ? latency_target
                                                          : transfer_target;
    const auto deadline = hbfsim::device::saturating_add(
        arrival, config->request_timeout_ns);
    // Same clamp as the empirical path above: never sleep past `target`.
    const auto wait_begin = gpu_time_ns();
    std::uint64_t next_liveness_poll = hbfsim::device::saturating_add(
        wait_begin, hbfsim::device::kLivenessPollIntervalNs);
    while (!zero_injected_wait && gpu_time_ns() < target) {
        const auto now = gpu_time_ns();
        if (now >= deadline) {
            FirstFaultObservation observed{};
            observed.reason = hbfsim::device::FirstFaultReason::FastWait;
            observed.phase = hbfsim::device::FirstFaultPhase::FastTarget;
            observed.status = RequestStatus::Timeout;
            observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                                  hbfsim::device::FirstFaultHasDeadline |
                                  hbfsim::device::FirstFaultHasTarget;
            observed.arrival_ns = arrival;
            observed.deadline_ns = deadline;
            observed.target_ns = target;
            first_fault_record(header, state, header->control_generation, observed);
            return {.status = RequestStatus::Timeout, .admitted = 1};
        }
        if (hbfsim::device::liveness_poll_due(now, next_liveness_poll) &&
            (system_acquire(&header->shutdown) != 0 ||
             system_acquire(&header->fault) != 0)) {
            FirstFaultObservation observed{};
            observed.reason = hbfsim::device::FirstFaultReason::Liveness;
            observed.phase = hbfsim::device::FirstFaultPhase::FastTarget;
            observed.status = RequestStatus::DaemonLost;
            observed.valid_bits = hbfsim::device::FirstFaultHasArrival |
                                  hbfsim::device::FirstFaultHasDeadline |
                                  hbfsim::device::FirstFaultHasTarget;
            observed.arrival_ns = arrival;
            observed.deadline_ns = deadline;
            observed.target_ns = target;
            first_fault_record(header, state, header->control_generation, observed);
            return {.status = RequestStatus::DaemonLost, .admitted = 1};
        }
        const auto nap = hbfsim::device::wait_sleep_ns(
            now, target, kWaitLivenessNapCapNs, kWaitSpinFloorNs);
        if (nap != 0) {
            __nanosleep(nap);
        }
    }
    const auto wait_end = zero_injected_wait ? wait_begin : gpu_time_ns();
#ifdef HBFSIM_TEST_TRACE_FAST_WAIT
    HBFSIM_TEST_TRACE_FAST_WAIT(arrival, transfer_target, wait_begin, wait_end);
#endif
    (void)(state != nullptr ? device_fetch_add(&state->fast_requests, 1) : system_fetch_add(&header->fast_requests, 1));
    const auto modeled_ns = hbfsim::device::fast_service_ns(
        base_latency, media.bytes,
        config->aggregate_bandwidth_bytes_per_s);
    (void)(state != nullptr
               ? device_fetch_add(&state->fast_modeled_ns, modeled_ns)
               : system_fetch_add(&header->fast_modeled_ns, modeled_ns));
    return fast_ready(state, arrival, target, wait_begin, wait_end);
}

struct LaunchPageOps {
    __device__ std::uint64_t load(const std::uint64_t* address) { return device_acquire(address); }
    __device__ bool compare_exchange(std::uint64_t* address, std::uint64_t& expected,
                                     std::uint64_t desired)
    {
        return device_compare_exchange(address, expected, desired);
    }
};

// One page group of a warp. With HBFSIM_COMPREHENSIVE_MERGE=launch_page a read
// that another warp of this launch already sent waits for that request.
__device__ CompletionResult resolve_request(
    SharedControlHeader* header, const SharedControlHeader* config,
    hbfsim::device::DeviceTimingState* state, const SharedRangeRecord& range,
    const hbfsim::device::MediaDescriptor& media, std::uint32_t operation)
{
    constexpr std::uint32_t kFastModel = 1;
    namespace lp = hbfsim::launch_pages;
    lp::Claim claim{lp::Role::Separate, nullptr};
    std::uint64_t key = 0;
    if (state != nullptr && range.mode == 1 && operation == 0 && media.bytes != 0 &&
        config->timing_model != kFastModel) {
        const auto* table = reinterpret_cast<const lp::Table*>(
            reinterpret_cast<const std::byte*>(state) + hbfsim::device::kDeviceStateBytes - sizeof(lp::Table));
        if (table->magic == lp::kMagic) {
            LaunchPageOps ops{};
            key = lp::tag(grid_epoch(), range.range_id, media.logical_address / media.bytes);
            claim = lp::claim(ops, *table, key);
            if (claim.role == lp::Role::Follower) {
                const auto deadline = hbfsim::device::saturating_add(gpu_time_ns(), config->request_timeout_ns);
                std::uint32_t nap = 64;
                for (;;) {
                    const auto progress = lp::progress(ops, claim.entry, key);
                    if (progress == lp::Progress::Done) {
                        return {.status = RequestStatus::Ready, .admitted = 1};
                    }
                    if (progress == lp::Progress::Lost) break;
                    if (gpu_time_ns() >= deadline) {
                        return {.status = RequestStatus::Timeout, .admitted = 1};
                    }
                    __nanosleep(nap);
                    if (nap < 1024) nap *= 2;
                }
            }
        }
    }
    const auto result = range.mode == 1 && config->timing_model != 0
                            ? resolve_fast_or_hybrid(header, config, state, range, media, operation)
                            : resolve_leader(header, state, range, media, operation);
    if (claim.role == lp::Role::Owner) {
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device>(claim.entry->done)
            .store(key, cuda::memory_order_release);
    }
    return result;
}

}  // namespace

extern "C" __device__ hbfsim::device::ResolveResult
__hbfsim_resolve(std::uint64_t address, std::uint32_t bytes,
                 std::uint32_t operation)
{
    using hbfsim::device::uniform_account::LaneClass;
    // The lanes that called together. Every lane in entry reaches the page
    // grouping and the accounting below (no early return before them), so
    // the grouping sees the whole call even when lanes took different paths
    // (out of range, unsupported) or waited in atomics on the way. A lane
    // whose outcome is decided before grouping joins it with a key no other
    // lane shares.
    const auto entry = __activemask();
    const bool accounting = __any_sync(entry, access_accounting_enabled());
    ResolveResult early{};
    bool decided = true;
    LaneClass lane_class = LaneClass::Unclassified;
    std::uint64_t intersection = 0;
    const auto control_address = module_constant(&__hbfsim_control);
    const auto expected_generation =
        module_constant(&__hbfsim_control_generation);
    auto* timing_state =
        control_address != 0 && expected_generation != 0
            ? cached_timing_state(control_address, expected_generation)
            : nullptr;
    const auto* header = reinterpret_cast<const SharedControlHeader*>(
        static_cast<std::uintptr_t>(control_address));
    const SharedRangeRecord* range = nullptr;
    // Fixed header fields: from the device copy when the lookup used it.
    const SharedControlHeader* config = header;
    hbfsim::device::MediaDescriptor media{};
    auto experiment = hbfsim::device::EvalDelayAction::Off;
#if defined(HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC
    const auto chain_config = __hbfsim_eval_chain_diagnostic_config;
    auto chain_experiment = hbfsim::device::EvalChainDiagnosticAction::Off;
    hbfsim::device::EvalChainProducer chain_producer{};
#endif
    do {
        // An unbound module must preserve ordinary HBM semantics. Accounting
        // cannot infer whether the address overlaps a registration without
        // the control range table, so keep this path explicitly unclassified.
        if (control_address == 0) {
            early = fail(address, bytes == 0 ? RequestStatus::Unsupported
                                             : RequestStatus::Ready);
            break;
        }
        if (expected_generation == 0 || bytes == 0) {
            early = fail(address, RequestStatus::Unsupported);
            break;
        }
        // The range table: the device copy when it is current (no read of
        // host memory), else the host-mapped header and table.
        RangeFind found{};
        bool found_valid = false;
        if (timing_state != nullptr) {
            const auto* snapshot = control_snapshot_of(timing_state);
            const auto view = open_control_snapshot(
                snapshot, control_address, expected_generation);
            if (view.usable) {
                // An access outside [lowest base, highest end) needs no
                // search; the sequence check below still covers the decision.
                if (!hbfsim::device::control_snapshot::outside_envelope(
                        view, address, bytes)) {
                    found = find_in_table(view.ranges, view.count, address, bytes);
                }
                __threadfence();
                found_valid = hbfsim::device::control_snapshot::still_valid(
                    view, device_acquire(&snapshot->head.sequence));
                if (found_valid) {
                    config = view.header;
                }
            }
        }
        if (!found_valid) {
            if (!control_header_valid(header, expected_generation)) {
                early = fail(address, RequestStatus::Unsupported);
                break;
            }
            const auto count = system_acquire(&header->range_count);
            if (count > hbfsim::device::kRangeCapacity) {
                early = fail(address, RequestStatus::Unsupported);
                break;
            }
            const auto* ranges = reinterpret_cast<const SharedRangeRecord*>(
                reinterpret_cast<const std::byte*>(header) + header->range_offset);
            found = find_in_table(ranges, count, address, bytes);
        }
#if defined(HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC
        chain_experiment = hbfsim::device::eval_chain_diagnostic_action(
            chain_config, __hbfsim_eval_delay_config.magic);
        if (chain_experiment ==
                hbfsim::device::EvalChainDiagnosticAction::Reject ||
            (chain_experiment ==
                 hbfsim::device::EvalChainDiagnosticAction::Apply &&
             !hbfsim::device::eval_chain_launch_matches(
                 chain_config, gridDim.x, gridDim.y, gridDim.z, blockDim.x,
                 blockDim.y, blockDim.z))) {
            early = fail(address, RequestStatus::Unsupported);
            break;
        }
        chain_producer =
            chain_experiment == hbfsim::device::EvalChainDiagnosticAction::Apply
                ? hbfsim::device::eval_chain_producer(
                      chain_config, blockIdx.x, blockIdx.y, blockIdx.z,
                      threadIdx.x, threadIdx.y, threadIdx.z)
                : hbfsim::device::EvalChainProducer{};
        if (chain_experiment ==
                hbfsim::device::EvalChainDiagnosticAction::Apply &&
            chain_producer.valid == 0) {
            early = fail(address, RequestStatus::Unsupported);
            break;
        }
#endif
        if (!found.inside) {
            // find_range keys on the START address only. An access that
            // begins below every registered range but whose span reaches
            // into one would otherwise fall through to the bypass below and
            // run at native speed on HBF-backed bytes, counted as
            // bypass_bytes and never modeled. The mirror case -- starts
            // inside, ends past the end -- is already rejected by
            // media_descriptor/access_supported, and the store side already
            // rejects any overlap in timing_future_native_store_span. This
            // makes the load side agree with both.
            if (found.overlap) {
                lane_class = LaneClass::OverlapUnsupported;
                intersection = range_intersection_bytes(found.next, address, bytes);
                early = fail(address, RequestStatus::Unsupported);
                break;
            }
#if defined(HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC
            if (chain_experiment ==
                hbfsim::device::EvalChainDiagnosticAction::Apply) {
                const auto event_class = hbfsim::device::eval_chain_event_class(
                    chain_config, false, address, bytes, operation);
                const auto status =
                    event_class == hbfsim::device::EvalChainEventClass::Rejected
                        ? RequestStatus::Unsupported
                        : RequestStatus::Ready;
                const auto observed_ns = gpu_time_ns();
                if (!eval_chain_record(chain_config, chain_producer, event_class,
                                       address, bytes, operation, observed_ns,
                                       observed_ns, status) ||
                    status != RequestStatus::Ready) {
                    early = fail(address, RequestStatus::Unsupported);
                    break;
                }
            }
#endif
            if (__hbfsim_eval_delay_config.magic != 0) {
                (void)system_fetch_add(&__hbfsim_eval_delay_counters.bypass_accesses, 1);
                (void)system_fetch_add(&__hbfsim_eval_delay_counters.bypass_bytes, bytes);
            }
            lane_class = LaneClass::NativeOutOfRange;
            early = fail(address, RequestStatus::Ready);
            break;
        }
        range = &found.record;
        intersection = range_intersection_bytes(*range, address, bytes);
        if (timing_state == nullptr &&
            header->producer_mode ==
                hbfsim::device::kProducerModeGpuExclusive) {
            FirstFaultObservation observed{};
            observed.reason = hbfsim::device::FirstFaultReason::GenerationValidation;
            observed.phase = hbfsim::device::FirstFaultPhase::Validation;
            observed.status = RequestStatus::DaemonLost;
            first_fault_record(header, nullptr, expected_generation, observed);
            lane_class = LaneClass::FailedPreissue;
            early = fail(address, RequestStatus::DaemonLost);
            break;
        }
        media = hbfsim::device::media_descriptor(*range, address, bytes, operation);
        if (!media.valid) {
#if defined(HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC
            if (chain_experiment ==
                hbfsim::device::EvalChainDiagnosticAction::Apply) {
                const auto observed_ns = gpu_time_ns();
                (void)eval_chain_record(
                    chain_config, chain_producer,
                    hbfsim::device::EvalChainEventClass::Rejected, address, bytes,
                    operation, observed_ns, observed_ns,
                    RequestStatus::Unsupported);
            }
#endif
            lane_class = LaneClass::UnsupportedPreissue;
            early = fail(address, RequestStatus::Unsupported);
            break;
        }
#if defined(HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC
        if (chain_experiment ==
            hbfsim::device::EvalChainDiagnosticAction::Apply) {
            const auto event_class = hbfsim::device::eval_chain_event_class(
                chain_config, true, address, bytes, operation);
            if (event_class != hbfsim::device::EvalChainEventClass::CoveredLoad ||
                range->mode != 1 || header->time_scale != 1) {
                const auto observed_ns = gpu_time_ns();
                (void)eval_chain_record(chain_config, chain_producer,
                                        hbfsim::device::EvalChainEventClass::Rejected,
                                        address, bytes, operation, observed_ns,
                                        observed_ns, RequestStatus::Unsupported);
                lane_class = LaneClass::UnsupportedPreissue;
                early = fail(address, RequestStatus::Unsupported);
                break;
            }
        }
#endif
        // header->time_scale is a host read; the experiment is off unless
        // its module-local config is set.
        experiment = __hbfsim_eval_delay_config.magic == 0
                         ? hbfsim::device::EvalDelayAction::Off
                         : hbfsim::device::eval_delay_action(
                               __hbfsim_eval_delay_config, *range, operation,
                               header->time_scale);
        if (experiment == hbfsim::device::EvalDelayAction::Reject) {
            (void)system_fetch_add(&__hbfsim_eval_delay_counters.rejected_accesses, 1);
            lane_class = LaneClass::UnsupportedPreissue;
            early = fail(address, RequestStatus::Unsupported);
            break;
        }
        decided = false;
    } while (false);

    // FAST pre-filter (include/hbfsim/fast_prefilter.hpp): whether the caller
    // may mark its cell so that later accesses of it in this launch skip
    // this call. Request accounting and the eval-delay experiment count
    // every lane, so they never allow it.
    bool eval_active = __hbfsim_eval_delay_config.magic != 0;
#if defined(HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC
    eval_active = eval_active ||
                  chain_experiment != hbfsim::device::EvalChainDiagnosticAction::Off;
#endif
    const auto mark_word = [&](hbfsim::fast_prefilter::LaneOutcome outcome) {
        return hbfsim::fast_prefilter::mark_allowed(accounting, eval_active, outcome)
                   ? hbfsim::fast_prefilter::kMarkAllowed
                   : 0U;
    };
    if (decided && lane_class == LaneClass::NativeOutOfRange) {
        early.reserved = mark_word(hbfsim::fast_prefilter::LaneOutcome::OutOfRange);
    }

    // Nothing to model in this call (every lane out of range, unsupported or
    // unbound): no grouping, no request.
    if (__all_sync(entry, decided)) {
        if (accounting) {
            account_warp(entry, lane_class, bytes,
                         static_cast<std::uint32_t>(intersection), false, false);
        }
        __syncwarp(entry);
        return early;
    }

    // Page groups over the whole call: lanes of one range and one page share
    // one request. Decided lanes get a key no other lane has.
    const auto logical_page = decided ? 0ULL : media.logical_address / media.bytes;
    const std::uint64_t range_key =
        decided ? (1ULL << 32) : static_cast<std::uint64_t>(range->range_id);
    const std::uint64_t page_key = decided ? ~0ULL - lane_id() : logical_page;
    const auto group = __match_any_sync(entry, range_key) &
                       __match_any_sync(entry, page_key);
    const auto leader = __ffs(static_cast<int>(group)) - 1;
    CompletionResult resolution{.status = RequestStatus::Ready};
    if (!decided && static_cast<int>(lane_id()) == leader) {
        auto* mutable_header = const_cast<SharedControlHeader*>(header);
        if (experiment == hbfsim::device::EvalDelayAction::Apply) {
            // This synchronous experiment isolates only fixed added latency;
            // no scalar transfer/serialization/empirical service is also paid.
            // D=0 retains validation/grouping/translation but executes no wait.
            const auto config = __hbfsim_eval_delay_config;
            const auto index = system_fetch_add(
                &__hbfsim_eval_delay_counters.covered_accesses, 1);
            (void)system_fetch_add(&__hbfsim_eval_delay_counters.covered_bytes, bytes);
            if (index >= config.trace_capacity) {
                (void)system_fetch_add(&__hbfsim_eval_delay_counters.trace_overflow, 1);
                resolution.status = RequestStatus::Unsupported;
            } else {
                // D=0 and positive D share the same safety checks, all outside
                // the interval. Cache the finite timeout before the first clock
                // sample; a short clock-only wait never polls mapped host RAM.
                const auto timeout_ns = system_acquire(&header->request_timeout_ns);
                const bool live = eval_delay_control_ready(header, expected_generation) &&
                                  timeout_ns != 0;
                resolution.admitted = live ? 1U : 0U;
                const auto interval = eval_delay_clock_wait(
                    live ? config.delay_ns : 0, timeout_ns);
                resolution.status = live ? interval.status : RequestStatus::DaemonLost;
                if (!eval_delay_control_ready(header, expected_generation)) {
                    resolution.status = RequestStatus::DaemonLost;
                }
                auto* traces = reinterpret_cast<hbfsim::device::EvalDelayTrace*>(config.trace_address);
                traces[index] = {std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x,
                                 address, interval.begin_ns, interval.finish_ns, config.delay_ns};
            }
        }
#if defined(HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC
        else if (chain_experiment ==
                 hbfsim::device::EvalChainDiagnosticAction::Apply) {
            // Preserve the legacy experiment's clock-only interval and both
            // liveness checks; only the storage destination is per-chain.
            const auto timeout_ns =
                system_acquire(&header->request_timeout_ns);
            const bool live =
                eval_delay_control_ready(header, expected_generation) &&
                timeout_ns != 0;
            resolution.admitted = live ? 1U : 0U;
            const auto interval = eval_delay_clock_wait(
                live ? chain_config.delay_ns : 0, timeout_ns);
            resolution.status =
                live ? interval.status : RequestStatus::DaemonLost;
            if (!eval_delay_control_ready(header, expected_generation)) {
                resolution.status = RequestStatus::DaemonLost;
            }
            if (!eval_chain_record(
                    chain_config, chain_producer,
                    hbfsim::device::EvalChainEventClass::CoveredLoad, address,
                    bytes, operation, interval.begin_ns, interval.finish_ns,
                    resolution.status)) {
                resolution.status = RequestStatus::Unsupported;
            }
        }
#endif
        else {
            resolution = resolve_request(mutable_header, config, timing_state, *range, media, operation);
        }
    }
    const auto status = __shfl_sync(
        group, static_cast<std::uint32_t>(resolution.status), leader);
    const auto admitted = __shfl_sync(group, resolution.admitted, leader);
    const auto frame = __shfl_sync(group, resolution.frame_address, leader);
    const auto launch_filtered =
        __shfl_sync(group, resolution.launch_filtered, leader);
    {
        // The warp waits as long as its longest page group: fold that charge
        // into the warp's cumulative wait for critical_wait_ns.
        // Only page leaders have a nonzero charge. Reduce them directly
        // across the warp. A single step can exceed 2^32 ns, so only the
        // lanes with the largest high word compete on the low word.
        const auto charged = resolution.charged_wait_ns;
        const auto high = static_cast<std::uint32_t>(charged >> 32);
        const auto max_high = __reduce_max_sync(entry, high);
        const auto low = __reduce_max_sync(
            entry, high == max_high ? static_cast<std::uint32_t>(charged) : 0U);
        const auto step = (static_cast<std::uint64_t>(max_high) << 32) | low;
        const auto holders = __ballot_sync(entry, !decided && timing_state != nullptr);
        if (step != 0 && holders != 0 &&
            static_cast<int>(lane_id()) == __ffs(static_cast<int>(holders)) - 1) {
            record_warp_critical_wait(timing_state, step);
        }
    }
    ResolveResult result = early;
    bool translation_failed = false;
    if (!decided) {
        if (admitted != 0) {
            lane_class = status == static_cast<std::uint32_t>(RequestStatus::Ready)
                             ? LaneClass::ModeledCompleted
                             : LaneClass::ModeledFailed;
        } else {
            lane_class = status == static_cast<std::uint32_t>(RequestStatus::Unsupported)
                             ? LaneClass::UnsupportedPreissue
                             : LaneClass::FailedPreissue;
        }
        if (status != static_cast<std::uint32_t>(RequestStatus::Ready)) {
            result = {.address = address, .status = status, .reserved = 0};
        } else {
            const auto translated =
                hbfsim::device::resolved_address(*range, address, frame);
            translation_failed = translated == 0;
            result = translation_failed
                         ? fail(address, RequestStatus::CopyError)
                         : ResolveResult{
                               .address = translated,
                               .status = status,
                               .reserved = mark_word(
                                   launch_filtered != 0 && range->mode == 1
                                       ? hbfsim::fast_prefilter::LaneOutcome::FilteredReady
                                       : hbfsim::fast_prefilter::LaneOutcome::Other)};
        }
    }
    if (accounting) {
        account_warp(entry, lane_class, bytes,
                     static_cast<std::uint32_t>(intersection),
                     !decided && static_cast<int>(lane_id()) == leader && admitted != 0,
                     translation_failed);
    }
    // Leave as converged as the warp entered: a lane still inside an atomic
    // above (the critical-wait record, a group leader's counters) would
    // otherwise make the next call's entry mask a partial warp and split its
    // page groups into extra requests.
    __syncwarp(entry);
    return result;
}

extern "C" __device__ void __hbfsim_fault(std::uint32_t status)
{
    const auto diagnostic = __hbfsim_first_fault_config;
    if (diagnostic.magic != hbfsim::device::kFirstFaultConfigMagic ||
        diagnostic.schema_version != hbfsim::device::kFirstFaultSchemaVersion ||
        diagnostic.struct_bytes != sizeof(diagnostic) ||
        diagnostic.enabled != 1) {
        asm volatile("trap;");
        return;
    }
    FirstFaultObservation observed{};
    observed.reason = hbfsim::device::FirstFaultReason::Other;
    observed.phase = hbfsim::device::FirstFaultPhase::FaultTrap;
    observed.status = status <= static_cast<std::uint32_t>(RequestStatus::DaemonLost)
                          ? static_cast<RequestStatus>(status)
                          : RequestStatus::IoError;
    // The generic trap may follow an early invalid-header path.  Do not
    // dereference control/sidecar here; detailed sites have already claimed
    // the record when those pointers were validated.
    first_fault_record(nullptr, nullptr, 0, observed);
    asm volatile("trap;");
}

// A field of the run's view (fast_settle::WaitView) in constant memory.
template <class T>
__device__ __forceinline__ T wait_view_field(std::size_t offset)
{
    const auto word = __hbfsim_wait_view[offset / 8];
    return static_cast<T>(sizeof(T) == 8 ? word : word >> (offset % 8 * 8));
}

// The queues that the claims of the in-kernel wait use, for code that takes
// turns beside them. area null: the host published none for this generation
// (the per-access path, or a link that a host service keeps).
__device__ __forceinline__ hbfsim::fast_settle::SettleQueue settle_queue(std::uint64_t generation)
{
    using hbfsim::fast_settle::WaitView;
    hbfsim::fast_settle::SettleQueue queue{};
    if (generation == 0 || wait_view_field<std::uint64_t>(offsetof(WaitView, generation)) != generation) {
        return queue;
    }
    queue.area = reinterpret_cast<hbfsim::fast_settle::Area*>(
        static_cast<std::uintptr_t>(wait_view_field<std::uint64_t>(offsetof(WaitView, area))));
    queue.shape = {wait_view_field<std::uint32_t>(offsetof(WaitView, turn)),
                   wait_view_field<std::uint32_t>(offsetof(WaitView, word_mask)),
                   wait_view_field<std::uint32_t>(offsetof(WaitView, word_shift)),
                   wait_view_field<std::uint32_t>(offsetof(WaitView, stack_turn)),
                   wait_view_field<std::uint32_t>(offsetof(WaitView, stack_mask)),
                   wait_view_field<std::uint32_t>(offsetof(WaitView, stack_shift)),
                   wait_view_field<std::uint32_t>(offsetof(WaitView, service)),
                   wait_view_field<std::uint32_t>(offsetof(WaitView, take)) != 0,
                   wait_view_field<std::uint32_t>(offsetof(WaitView, bank_mask)),
                   wait_view_field<std::int32_t>(offsetof(WaitView, bank_hold)),
                   wait_view_field<std::uint32_t>(offsetof(WaitView, bank_leave))};
    return queue;
}

// Device half of an architecture-pool prefetch: for every page of
// [address, address + bytes) inside one registered TIMING range whose pool sits
// behind the HBM cache, reserve pool bandwidth now and record the fill's ready
// time in the cache tag (hbfsim::arch::arch_prefetch_page). A later demand
// access to such a page waits only for what is left of the fill. Misses reserve
// bandwidth in page order. Returns a RequestStatus value: Ready, or
// Unsupported when there is no valid table, no such range, or the pool is not
// cached. The host-side launch (hbfsim_prefetch_async) is not part of this
// helper.
template <bool Cooperative>
static __device__ std::uint32_t prefetch_span(std::uint64_t address, std::uint64_t bytes)
{
    constexpr auto kUnsupported = static_cast<std::uint32_t>(RequestStatus::Unsupported);
    const auto control_address =
        system_acquire(reinterpret_cast<const unsigned long long*>(
            &__hbfsim_control));
    const auto expected_generation =
        system_acquire(reinterpret_cast<const unsigned long long*>(
            &__hbfsim_control_generation));
    if (control_address == 0 || expected_generation == 0 || bytes == 0 ||
        address > UINT64_MAX - bytes) {
        return kUnsupported;
    }
    const auto* header = reinterpret_cast<const SharedControlHeader*>(
        static_cast<std::uintptr_t>(control_address));
    if (header->magic != hbfsim::device::kControlMagic ||
        header->abi_version != hbfsim::device::kControlAbiVersion ||
        header->time_scale == 0 ||
        system_acquire(&header->control_generation) != expected_generation) {
        return kUnsupported;
    }
    const auto pools = arch_pool_lookup(header);
    const auto count = system_acquire(&header->range_count);
    if (pools.table == nullptr || count > hbfsim::device::kRangeCapacity) {
        return kUnsupported;
    }
    const auto* ranges = reinterpret_cast<const SharedRangeRecord*>(
        reinterpret_cast<const std::byte*>(header) + header->range_offset);
    const auto* range = find_range(ranges, count, address);
    if (range == nullptr || range->mode != 1 || range->page_bytes == 0 ||
        address < range->base || address - range->base >= range->length ||
        bytes > range->length - (address - range->base)) {
        return kUnsupported;
    }
    const auto pool = hbfsim::arch::select_pool(*pools.table, range->reserved1);
    if (!pool.valid) {
        return kUnsupported;
    }
    hbfsim::arch::DeviceArchOps ops{};
    auto queue = settle_queue(expected_generation);
    const auto first = (address - range->base) / range->page_bytes;
    const auto last = (address - range->base + bytes - 1) / range->page_bytes;
    const auto begin = hbfsim::device::media_descriptor(
        *range, range->base + first * range->page_bytes, 1, 0);
    const auto end = hbfsim::device::media_descriptor(
        *range, range->base + last * range->page_bytes, 1, 0);
    if (!begin.valid || !end.valid) return kUnsupported;
    const auto page = begin.logical_address / begin.bytes;
    const auto scale = header->time_scale;
    constexpr unsigned width = Cooperative ? 32 : 1;
    for (auto offset = 0ULL; ; offset += width) {
        const auto remaining = last - first - offset + 1;
        unsigned pending = remaining >= width ? (Cooperative ? ~0U : 1U)
                                              : (1U << remaining) - 1;
        if constexpr (Cooperative) {
            // Probe only independent sets. A preceding miss may evict a
            // later hit in the same set, so serialize every such collision.
            const auto sets = pools.table->cache.sets;
            const auto lane = threadIdx.x;
            bool hit = false;
            if (lane < remaining && sets != 0) {
                const auto key = page + offset + lane;
                const auto set = hbfsim::arch::cache_set(pools.table->cache, key + 1);
                if (__match_any_sync(pending, set) == (1U << lane)) {
                    hit = hbfsim::arch::prefetch_hit(
                        ops, *pools.table, pool.index, key,
                        range->base + (first + offset + lane) * range->page_bytes);
                }
            }
            pending &= ~__ballot_sync(~0U, hit);
        }
        bool valid = true;
        if (!Cooperative || threadIdx.x == 0) {
            while (pending) {
                const auto i = __ffs(pending) - 1;
                pending &= pending - 1;
                const auto at = range->base + (first + offset + i) * range->page_bytes;
                queue.sequence = static_cast<std::uint32_t>(offset) + i;
                const auto done =
                    queue.area != nullptr
                        ? hbfsim::arch::arch_prefetch_page(ops, *pools.table, pool.index, page + offset + i,
                                                           begin.bytes, gpu_time_ns(), scale, at, queue)
                        : hbfsim::arch::arch_prefetch_page(ops, *pools.table, pool.index, page + offset + i,
                                                           begin.bytes, gpu_time_ns(), scale, at);
                if (!done.valid) {
                    valid = false;
                    break;
                }
            }
        }
        if constexpr (Cooperative) valid = __all_sync(~0U, valid);
        if (!valid) return kUnsupported;
        if (remaining <= width) break;
    }
    return static_cast<std::uint32_t>(RequestStatus::Ready);
}

extern "C" __device__ std::uint32_t
__hbfsim_arch_prefetch_v1(std::uint64_t address, std::uint64_t bytes)
{
    return prefetch_span<false>(address, bytes);
}

#if defined(HBFSIM_ENABLE_TIMING_FUTURES) && HBFSIM_ENABLE_TIMING_FUTURES
#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
namespace hbfsim::device {
constexpr std::uint64_t kEvalFutureDelayMagic = 0x4836465554444c59ULL;
constexpr std::uint32_t kEvalFutureDelayAbi = 1;
constexpr std::uint32_t kEvalFutureDelayRecords = 32;
constexpr std::uint32_t kEvalFutureDelayRecordStride = 128;

struct alignas(8) EvalFutureDelayConfig {
    std::uint64_t magic;
    std::uint32_t abi_version;
    std::uint32_t struct_bytes;
    std::uint32_t enabled;
    std::uint32_t expected_instruction_id;
    std::uint64_t delay_ns;
    std::uint64_t launch_epoch;
    std::uint64_t input_base;
    std::uint64_t input_bytes;
    std::uint64_t records_address;
    std::uint64_t records_bytes;
    std::uint32_t record_count;
    std::uint32_t record_stride;
    std::uint32_t grid_x;
    std::uint32_t block_x;
    std::uint32_t work_count;
    std::uint32_t reserved;
};

struct alignas(8) EvalFutureDelayRecord {
    std::uint64_t launch_epoch;
    std::uint64_t configured_delay_ns;
    std::uint64_t helper_entry_ns;
    std::uint64_t arrival_ns;
    std::uint64_t helper_issue_exit_ns;
    std::uint64_t native_instruction_after_ns;
    std::uint64_t work_begin_ns;
    std::uint64_t work_end_ns;
    std::uint64_t wait_enter_ns;
    std::uint64_t wait_exit_ns;
    std::uint64_t consumer_after_ns;
    std::uint64_t ready_ns;
    std::uint64_t reservation_id;
    std::uint32_t lane;
    std::uint32_t status;
    std::uint32_t valid_bits;
    std::uint32_t work_count;
    std::uint64_t output_bits;
};
static_assert(sizeof(EvalFutureDelayConfig) == 96);
static_assert(offsetof(EvalFutureDelayConfig, delay_ns) == 24);
static_assert(offsetof(EvalFutureDelayConfig, records_address) == 56);
static_assert(offsetof(EvalFutureDelayConfig, work_count) == 88);
static_assert(sizeof(EvalFutureDelayRecord) == 128);
static_assert(offsetof(EvalFutureDelayRecord, helper_entry_ns) == 16);
static_assert(offsetof(EvalFutureDelayRecord, wait_enter_ns) == 64);
static_assert(offsetof(EvalFutureDelayRecord, reservation_id) == 96);
static_assert(offsetof(EvalFutureDelayRecord, output_bits) == 120);
} // namespace hbfsim::device

extern "C" __device__ hbfsim::device::EvalFutureDelayConfig
    __hbfsim_eval_future_delay_config_v1 = {};
#endif
extern "C" __device__ __constant__ hbfsim::timing_future::ModuleRequirements
    __hbfsim_timing_future_helper_abi_v1 = {};
extern "C" __device__ hbfsim::timing_future::ModuleConfig
    __hbfsim_timing_future_config_v1 = {};
extern "C" __device__ hbfsim::timing_future::Counters
    __hbfsim_timing_future_counters_v1 = {};
// CUDA module lifetime owns this finite allocation. The host binds its exact
// symbol address/size, and reserves a conservative cumulative launch budget.
extern "C" __device__ hbfsim::timing_future::Trace
    __hbfsim_timing_future_trace_v1[hbfsim::timing_future::kTraceCapacity] = {};

namespace {
namespace future = hbfsim::timing_future;

#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
constexpr std::uint32_t kFutureDelayHelperEntry = 1U << 0;
constexpr std::uint32_t kFutureDelayArrival = 1U << 1;
constexpr std::uint32_t kFutureDelayIssueExit = 1U << 2;
constexpr std::uint32_t kFutureDelayWaitEnter = 1U << 6;
constexpr std::uint32_t kFutureDelayWaitExit = 1U << 7;

struct FutureDelayBinding {
    hbfsim::device::EvalFutureDelayRecord* record{nullptr};
    bool requested{false};
    bool valid{false};
};

__device__ bool future_delay_record_is_zero(
    const hbfsim::device::EvalFutureDelayRecord& record)
{
    return record.launch_epoch == 0 && record.configured_delay_ns == 0 &&
        record.helper_entry_ns == 0 && record.arrival_ns == 0 &&
        record.helper_issue_exit_ns == 0 &&
        record.native_instruction_after_ns == 0 && record.work_begin_ns == 0 &&
        record.work_end_ns == 0 && record.wait_enter_ns == 0 &&
        record.wait_exit_ns == 0 && record.consumer_after_ns == 0 &&
        record.ready_ns == 0 && record.reservation_id == 0 &&
        record.lane == 0 && record.status == 0 && record.valid_bits == 0 &&
        record.work_count == 0 && record.output_bits == 0;
}

__device__ bool future_delay_config_is_zero(
    const hbfsim::device::EvalFutureDelayConfig& config)
{
    return config.magic == 0 && config.abi_version == 0 &&
        config.struct_bytes == 0 && config.enabled == 0 &&
        config.expected_instruction_id == 0 && config.delay_ns == 0 &&
        config.launch_epoch == 0 && config.input_base == 0 &&
        config.input_bytes == 0 && config.records_address == 0 &&
        config.records_bytes == 0 && config.record_count == 0 &&
        config.record_stride == 0 && config.grid_x == 0 &&
        config.block_x == 0 && config.work_count == 0 && config.reserved == 0;
}

__device__ FutureDelayBinding future_delay_prepare(
    std::uint64_t address, std::uint32_t bytes, std::uint32_t instruction)
{
    using Config = hbfsim::device::EvalFutureDelayConfig;
    using Record = hbfsim::device::EvalFutureDelayRecord;
    const auto config = __hbfsim_eval_future_delay_config_v1;
    if (future_delay_config_is_zero(config)) return {};
    FutureDelayBinding result{nullptr, true, false};
    const auto lane = lane_id();
    if (config.magic != hbfsim::device::kEvalFutureDelayMagic ||
        config.abi_version != hbfsim::device::kEvalFutureDelayAbi ||
        config.struct_bytes != sizeof(Config) || config.enabled != 1 ||
        config.expected_instruction_id != instruction || bytes != 4 ||
        (config.delay_ns != 0 && config.delay_ns != 20'000) ||
        !config.launch_epoch || !config.input_base || config.input_bytes != 128 ||
        config.input_base % alignof(std::uint32_t) ||
        !config.records_address || config.records_address % alignof(Record) ||
        config.records_bytes != 32ULL * sizeof(Record) ||
        config.record_count != hbfsim::device::kEvalFutureDelayRecords ||
        config.record_stride != sizeof(Record) || config.grid_x != 1 ||
        config.block_x != 32 ||
        (config.work_count != 0 && config.work_count != 4096) || config.reserved ||
        gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        blockDim.x != 32 || blockDim.y != 1 || blockDim.z != 1 || lane >= 32 ||
        config.input_base > UINT64_MAX - config.input_bytes ||
        config.records_address > UINT64_MAX - config.records_bytes ||
        address > UINT64_MAX - bytes)
        return result;
    const auto input_end = config.input_base + config.input_bytes;
    const auto records_end = config.records_address + config.records_bytes;
    if (!(input_end <= config.records_address ||
          records_end <= config.input_base) ||
        address != config.input_base + std::uint64_t{lane} * sizeof(std::uint32_t) ||
        address + bytes > input_end)
        return result;
    auto* records = reinterpret_cast<Record*>(
        static_cast<std::uintptr_t>(config.records_address));
    auto* record = &records[lane];
    if (!future_delay_record_is_zero(*record)) return result;
    result.record = record;
    result.valid = true;
    return result;
}

// The launch configuration is frozen until the kernel returns. Preparation is
// read-only: failed issue/overflow paths must not partially initialize a record.
// This commit remains after the true issue clock and retains all observer stores.
__device__ void future_delay_commit(
    hbfsim::device::EvalFutureDelayRecord* record, std::uint64_t arrival)
{
    const auto config = __hbfsim_eval_future_delay_config_v1;
    const auto lane = lane_id();
    record->launch_epoch = config.launch_epoch;
    record->configured_delay_ns = config.delay_ns;
    record->helper_entry_ns = 0;
    record->arrival_ns = arrival;
    record->helper_issue_exit_ns = 0;
    record->ready_ns = 0;
    record->reservation_id = 0;
    record->lane = lane;
    record->status = future::kPending;
    record->work_count = config.work_count;
    record->valid_bits = kFutureDelayArrival;
}

__device__ hbfsim::device::EvalFutureDelayRecord* future_delay_existing(
    std::uint32_t instruction, std::uint32_t bytes)
{
    using Config = hbfsim::device::EvalFutureDelayConfig;
    using Record = hbfsim::device::EvalFutureDelayRecord;
    const auto config = __hbfsim_eval_future_delay_config_v1;
    const auto lane = lane_id();
    if (config.magic != hbfsim::device::kEvalFutureDelayMagic ||
        config.abi_version != hbfsim::device::kEvalFutureDelayAbi ||
        config.struct_bytes != sizeof(Config) || config.enabled != 1 ||
        config.expected_instruction_id != instruction || bytes != 4 ||
        (config.delay_ns != 0 && config.delay_ns != 20'000) ||
        !config.launch_epoch || !config.input_base || config.input_bytes != 128 ||
        config.input_base > UINT64_MAX-config.input_bytes ||
        lane >= 32 || !config.records_address ||
        config.records_address % alignof(Record) ||
        config.records_address > UINT64_MAX-config.records_bytes ||
        config.records_bytes != 32ULL * sizeof(Record) ||
        config.record_count != 32 || config.record_stride != sizeof(Record) ||
        config.grid_x != 1 || config.block_x != 32 ||
        (config.work_count != 0 && config.work_count != 4096) || config.reserved ||
        gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        blockDim.x != 32 || blockDim.y != 1 || blockDim.z != 1)
        return nullptr;
    const auto input_end=config.input_base+config.input_bytes;
    const auto records_end=config.records_address+config.records_bytes;
    if (!(input_end<=config.records_address || records_end<=config.input_base))
        return nullptr;
    auto* record = reinterpret_cast<Record*>(
        static_cast<std::uintptr_t>(config.records_address)) + lane;
    if (record->launch_epoch != config.launch_epoch || record->lane != lane ||
        record->work_count != config.work_count ||
        record->configured_delay_ns != config.delay_ns ||
        !(record->valid_bits & kFutureDelayArrival))
        return nullptr;
    return record;
}
#endif

__device__ SharedControlHeader* future_header()
{
    const auto& config=__hbfsim_timing_future_config_v1;
    if (!future::valid_trace_span(config) ||
        blockDim.x>config.maximum_block_threads || blockDim.y>config.maximum_block_threads ||
        blockDim.z>config.maximum_block_threads ||
        std::uint64_t{blockDim.x}*blockDim.y*blockDim.z>config.maximum_block_threads) return nullptr;
    const auto alias=system_acquire(&__hbfsim_control);
    const auto generation=system_acquire(&__hbfsim_control_generation);
    if (alias!=config.control_alias || generation!=config.control_generation) return nullptr;
    auto* h=reinterpret_cast<SharedControlHeader*>(alias);
    if (h->magic!=hbfsim::device::kControlMagic ||
        h->abi_version!=hbfsim::device::kControlAbiVersion ||
        h->producer_mode==hbfsim::device::kProducerModeGpuExclusive ||
        h->header_bytes!=sizeof(*h) || h->range_capacity!=hbfsim::device::kRangeCapacity ||
        !hbfsim::device::valid_ring_capacity(h->ring_capacity) || h->page_capacity!=h->ring_capacity ||
        h->range_offset!=sizeof(*h) ||
        h->request_offset!=sizeof(*h)+sizeof(SharedRangeRecord)*hbfsim::device::kRangeCapacity ||
        h->completion_offset!=h->request_offset+sizeof(SharedRequestSlot)*h->ring_capacity ||
        h->page_offset!=h->completion_offset+sizeof(SharedCompletionSlot)*h->ring_capacity ||
        h->region_bytes!=h->page_offset+sizeof(hbfsim::device::PageEntry)*h->ring_capacity ||
        system_acquire(&h->control_generation)!=generation ||
        system_acquire(&h->range_count)>hbfsim::device::kRangeCapacity ||
        !future::derive_capabilities(h->timing_model,h->empirical_flags,h->time_scale,
            h->read_latency_ns,h->program_latency_ns,h->aggregate_bandwidth_bytes_per_s,
            h->request_timeout_ns).bits) return nullptr;
    return h;
}

__device__ std::uint32_t future_liveness(const SharedControlHeader* h,
    std::uint64_t generation, std::uint64_t now, WaitState* observation=nullptr)
{
    if (!h || system_acquire(&h->control_generation)!=generation) return future::kUnsupported;
    if (system_acquire(&h->shutdown) || system_acquire(&h->fault)) return future::kDaemonLost;
    const auto heartbeat=system_acquire(&h->heartbeat_ns);
    if (!heartbeat || !h->heartbeat_timeout_ns) return future::kDaemonLost;
    if (observation) {
        if (heartbeat!=observation->heartbeat_value) {
            observation->heartbeat_value=heartbeat;observation->heartbeat_observed_ns=now;
        } else if (now-observation->heartbeat_observed_ns>=h->heartbeat_timeout_ns)
            return future::kDaemonLost;
    }
    return 0;
}

__device__ bool future_trace(const future::DeviceTimingFutureV1& f,
    const future::TimingFutureLaneMetadataV1& m,std::uint32_t event,std::uint64_t now)
{
    const auto config=__hbfsim_timing_future_config_v1;
    auto& counters=__hbfsim_timing_future_counters_v1;
    if (!future::valid_trace_span(config) || config.control_alias!=f.control_alias ||
        config.control_generation!=f.control_generation) return false;
    auto index=system_acquire(&counters.trace_count);
    for (;;) {
        if (index>=config.trace_capacity) {
            (void)system_fetch_add(&counters.trace_overflow,1);return false;
        }
        auto expected=index;
        if (system_compare_exchange(&counters.trace_count,expected,index+1)) break;
        index=expected;
        if (EvalDelayClock{}()>=f.deadline_ns) {
            (void)system_fetch_add(&counters.trace_overflow,1);return false;
        }
    }
    auto* traces=reinterpret_cast<future::Trace*>(config.trace_address);
    traces[index]={f.reservation_id,f.original_address,f.issue_ns,f.ready_ns,now,
        m.instruction_id,m.bytes,lane_id(),m.group_mask,event,f.status};
    return true;
}

__device__ void future_account(SharedControlHeader* h,const future::DeviceTimingFutureV1& f,
    const future::TimingFutureLaneMetadataV1& m,const future::Transition& t)
{
    auto& c=__hbfsim_timing_future_counters_v1;
    const auto delta=future::accounting_delta(t.events,lane_id(),m.group_leader);
    if (delta.model_ready) {
        (void)system_fetch_add(&c.model_ready,1);
        if (delta.groups_completed) {
            (void)system_fetch_add(&c.groups_completed,1);
            // The issue-time leader accounts once; there is no wait-time
            // collective with a mask whose lanes may have diverged.
            // Pool mode accounts per pool in the ArchPoolTable at issue time.
            if (h && arch_pool_lookup(h).state==hbfsim::arch::TableState::Absent) {
                const auto* ranges=reinterpret_cast<const SharedRangeRecord*>(
                    reinterpret_cast<const std::byte*>(h)+h->range_offset);
                const auto* range=find_range(ranges,system_acquire(&h->range_count),f.original_address);
                if (range) {
                    (void)system_fetch_add(&h->fast_requests,1);
                    (void)system_fetch_add(&h->fast_modeled_ns,hbfsim::device::fast_service_ns(
                        h->read_latency_ns,static_cast<std::uint32_t>(range->page_bytes),h->aggregate_bandwidth_bytes_per_s));
                }
            }
        }
    }
    if (delta.consumed) (void)system_fetch_add(&c.consumed,1);
    if (delta.drained) (void)system_fetch_add(&c.drained,1);
    if (delta.terminal_error) (void)system_fetch_add(&c.terminal_error,1);
    if (delta.terminal)
        system_fetch_sub_release(&c.pending,1);
}

__device__ std::uint32_t future_transition(future::DeviceTimingFutureV1& f,
    const future::TimingFutureLaneMetadataV1& m,std::uint32_t instruction,std::uint32_t bytes,
    SharedControlHeader* h,std::uint64_t now,std::uint32_t liveness,
    bool consume=false,future::WaitKind kind=future::WaitKind::Dependency)
{
    const auto alias=h ? reinterpret_cast<std::uint64_t>(h) : 0;
    const auto generation=h ? system_acquire(&h->control_generation) : 0;
    auto candidate=f;
    const auto tentative=consume ? future::consume_state(candidate,m,lane_id(),instruction,bytes,alias,generation,now,liveness,kind)
        : future::poll_state(candidate,m,lane_id(),instruction,bytes,alias,generation,now,liveness);
    const bool traced=!tentative.events || future_trace(candidate,m,tentative.events,now);
    const auto t=future::commit_transition(f,candidate,tentative,traced);
    future_account(h,f,m,t);
    return t.status;
}

template<class T> __device__ bool future_local(const T* pointer)
{
    return pointer && reinterpret_cast<std::uintptr_t>(pointer)%alignof(T)==0 && __isLocal(pointer);
}
} // namespace

extern "C" __device__ __noinline__ std::uint32_t
__hbfsim_timing_future_native_store_guard_v1(std::uint64_t address,std::uint32_t bytes)
{
    namespace tf=hbfsim::timing_future;
    auto* h=future_header();
    if(!h)return tf::kUnsupported;
    const auto generation=system_acquire(&h->control_generation);
    if(const auto status=future_liveness(h,generation,EvalDelayClock{}()))return status;
    const auto count=system_acquire(&h->range_count);
    const auto* ranges=reinterpret_cast<const SharedRangeRecord*>(
        reinterpret_cast<const std::byte*>(h)+h->range_offset);
    if(!hbfsim::device::timing_future_native_store_span(ranges,count,address,bytes))
        return tf::kUnsupported;
    // Range retirement synchronizes kernel completion; recheck generation and
    // liveness after the bounded scan before the caller performs its store.
    if(const auto status=future_liveness(h,generation,EvalDelayClock{}()))return status;
    return tf::kReady;
}

extern "C" __device__ __noinline__ hbfsim::timing_future::DeviceTimingFutureV1
__hbfsim_timing_future_issue_v1(std::uint64_t address,std::uint32_t bytes,
    std::uint32_t instruction,std::uint32_t old_state,
    hbfsim::timing_future::TimingFutureLaneMetadataV1* metadata)
{
    namespace tf=hbfsim::timing_future;
    auto& counters=__hbfsim_timing_future_counters_v1;
    tf::DeviceTimingFutureV1 f{};f.original_address=address;
#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
    const auto diagnostic_helper_entry=EvalDelayClock{}();
    hbfsim::device::EvalFutureDelayRecord* diagnostic_record=nullptr;
#endif
    const auto reject=[&](std::uint32_t status) {
#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
        if (diagnostic_record) {
            diagnostic_record->helper_issue_exit_ns=EvalDelayClock{}();
            diagnostic_record->status=status;
            diagnostic_record->valid_bits|=kFutureDelayIssueExit;
        }
#endif
        (void)system_fetch_add(&counters.rejected,1);f.state=tf::State::TerminalError;f.status=status;return f;
    };
    if (!future_local(metadata) || !tf::can_issue(static_cast<tf::State>(old_state)) ||
        !tf::valid_bytes(bytes) || instruction==UINT32_MAX || !address || address>UINT64_MAX-bytes)
        return reject(tf::kUnsupported);
    *metadata={1,32,instruction,bytes,0,32,0};
    auto* h=future_header();if(!h)return reject(tf::kUnsupported);
    f.control_alias=reinterpret_cast<std::uint64_t>(h);f.control_generation=system_acquire(&h->control_generation);
    const auto* ranges=reinterpret_cast<const SharedRangeRecord*>(reinterpret_cast<const std::byte*>(h)+h->range_offset);
    const auto* range=find_range(ranges,system_acquire(&h->range_count),address);
#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
    // Observer-only reads leave the model interval; all native mechanism work,
    // including header/range lookup above, stays on its original side of issue.
    // helper_entry_ns still includes preparation, so full issue cost is visible.
    const auto diagnostic=future_delay_prepare(address,bytes,instruction);
#endif
    const auto arrival=EvalDelayClock{}();f.issue_ns=arrival;f.ready_ns=arrival;
    if (arrival>UINT64_MAX-h->request_timeout_ns) return reject(tf::kUnsupported);
    f.deadline_ns=arrival+h->request_timeout_ns;
#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
    const bool diagnostic_arrival_valid = !diagnostic.requested ||
        (diagnostic.valid && arrival <= UINT64_MAX -
            __hbfsim_eval_future_delay_config_v1.delay_ns);
    diagnostic_record=diagnostic_arrival_valid ? diagnostic.record : nullptr;
    if (diagnostic_record) future_delay_commit(diagnostic_record,arrival);
    if (diagnostic.requested &&
        (!diagnostic.valid || !diagnostic_arrival_valid ||
         arrival+diagnostic_record->configured_delay_ns>=f.deadline_ns)) {
        // The transformed caller's native load follows this helper. A hard
        // diagnostic rejection keeps malformed configuration from reaching it.
        asm volatile("trap;");
        return reject(tf::kUnsupported);
    }
    if (diagnostic_record) {
        diagnostic_record->helper_entry_ns=diagnostic_helper_entry;
        diagnostic_record->valid_bits|=kFutureDelayHelperEntry;
    }
#endif
    if (const auto live=future_liveness(h,f.control_generation,arrival)) return reject(live);
    if (!range || address<range->base || address-range->base>=range->length) {
        // Same start-address-only lookup as __hbfsim_resolve; same fix. A span
        // straddling into a range is not native, so it must not be counted as
        // a native load.
        if (hbfsim::device::span_touches_any_range(
                ranges, system_acquire(&h->range_count), address, bytes)) {
            return reject(tf::kUnsupported);
        }
        f.state=tf::State::Native;f.status=tf::kReady;
        (void)system_fetch_add(&counters.native_loads,1);
        (void)system_fetch_add(&counters.native_bytes,bytes);return f;
    }
    const auto media=hbfsim::device::media_descriptor(*range,address,bytes,0);
    if (range->mode!=1 || !media.valid) return reject(tf::kUnsupported);
    const auto page=media.logical_address/media.bytes;
    const auto active=__activemask();
    const auto same_range=__match_any_sync(active,range->range_id);
    const auto low=__match_any_sync(active,static_cast<std::uint32_t>(page));
    const auto high=__match_any_sync(active,static_cast<std::uint32_t>(page>>32));
    const auto group=same_range & low & high;
    const auto leader=__ffs(static_cast<int>(group))-1;
    std::uint64_t ready=0,deadline=0,reservation=0,group_arrival=0;
    std::uint32_t status=tf::kPending;
    if (static_cast<int>(lane_id())==leader) {
        group_arrival=arrival;deadline=f.deadline_ns;
        WaitState watch{deadline,system_acquire(&h->heartbeat_ns),arrival};
        auto id=system_acquire(&counters.next_reservation);
        for (;;) {
            if (!id || id==UINT64_MAX) { status=tf::kUnsupported;break; }
            const auto now=EvalDelayClock{}();
            if ((status=future_liveness(h,f.control_generation,now,&watch))!=0) break;
            if(now>=deadline) {status=tf::kTimeout;break;}
            auto expected=id;
            if(system_compare_exchange(&counters.next_reservation,expected,id+1)) {reservation=id;break;}
            id=expected;
        }
        // Pool mode: the ready time comes from the ArchPoolTable instead of
        // the single fast_channel_tail_ns reservation below.
        const auto pools=arch_pool_lookup(h);
        if (status==tf::kPending && pools.state==hbfsim::arch::TableState::Invalid)
            status=tf::kUnsupported;
        if (status==tf::kPending && pools.table) {
            const auto pool=hbfsim::arch::select_pool(*pools.table,range->reserved1);
            hbfsim::arch::DeviceArchOps ops{};
            const auto outcome=pool.valid
                ? hbfsim::arch::arch_access(ops,*pools.table,pool.index,page,media.bytes,0,
                      arrival,grid_epoch(),h->time_scale,address)
                : hbfsim::arch::AccessOutcome{};
            if (!outcome.valid) {
                status=tf::kUnsupported;
            } else {
#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
                ready=diagnostic_record
                    ? arrival+diagnostic_record->configured_delay_ns
                    : outcome.ready_ns;
#else
                ready=outcome.ready_ns;
#endif
                (void)system_fetch_add(&h->fast_request_sequence,1);
                (void)system_fetch_add(&counters.groups_issued,1);
            }
        }
        auto tail=system_acquire(&h->fast_channel_tail_ns);
        const auto transfer=hbfsim::device::fast_transfer_ns(media.bytes,h->aggregate_bandwidth_bytes_per_s);
        while (!pools.table && status==tf::kPending) {
            const auto now=EvalDelayClock{}();
            if ((status=future_liveness(h,f.control_generation,now,&watch))!=0) break;
            if (now>=deadline) {status=tf::kTimeout;break;}
            const auto r=tf::scalar_reservation(arrival,tail,h->read_latency_ns,transfer,h->request_timeout_ns);
            if(!r.valid) {status=tf::kUnsupported;break;}
            auto expected=tail;
            if(system_compare_exchange(&h->fast_channel_tail_ns,expected,r.transfer_end_ns)) {
#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
                ready=diagnostic_record
                    ? arrival+diagnostic_record->configured_delay_ns
                    : r.ready_ns;
#else
                ready=r.ready_ns;
#endif
                (void)system_fetch_add(&h->fast_request_sequence,1);
                (void)system_fetch_add(&counters.groups_issued,1);break;
            }
            tail=expected;
        }
    }
    status=__shfl_sync(group,status,leader);
    if(status!=tf::kPending)return reject(status);
    f.issue_ns=__shfl_sync(group,group_arrival,leader);
    f.ready_ns=__shfl_sync(group,ready,leader);f.deadline_ns=__shfl_sync(group,deadline,leader);
    f.reservation_id=__shfl_sync(group,reservation,leader);f.state=tf::State::Issued;f.status=tf::kPending;
    *metadata={1,32,instruction,bytes,group,static_cast<std::uint32_t>(leader),f.reservation_id};
    (void)system_fetch_add(&counters.issued,1);(void)system_fetch_add(&counters.pending,1);
    if(!future_trace(f,*metadata,0,EvalDelayClock{}())) {
        const auto error=tf::fail_state(f,tf::kUnsupported);future_account(h,f,*metadata,error);
    }
#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
    if (diagnostic_record) {
        diagnostic_record->arrival_ns=f.issue_ns;
        diagnostic_record->ready_ns=f.ready_ns;
        diagnostic_record->reservation_id=f.reservation_id;
        diagnostic_record->status=f.status;
        diagnostic_record->helper_issue_exit_ns=EvalDelayClock{}();
        diagnostic_record->valid_bits|=kFutureDelayIssueExit;
    }
#endif
    return f;
}

extern "C" __device__ __noinline__ std::uint32_t __hbfsim_timing_future_poll_v1(
    hbfsim::timing_future::DeviceTimingFutureV1* f,
    const hbfsim::timing_future::TimingFutureLaneMetadataV1* metadata,
    std::uint32_t instruction,std::uint32_t bytes)
{
    if (!future_local(f) || !future_local(metadata)) return hbfsim::timing_future::kUnsupported;
    auto* h=future_header();const auto now=EvalDelayClock{}();
    return future_transition(*f,*metadata,instruction,bytes,h,now,future_liveness(h,f->control_generation,now));
}

extern "C" __device__ __noinline__ hbfsim::timing_future::ConsumeResult
__hbfsim_timing_future_wait_v1(hbfsim::timing_future::DeviceTimingFutureV1* f,
    const hbfsim::timing_future::TimingFutureLaneMetadataV1* metadata,std::uint64_t native_bits,
    std::uint32_t instruction,std::uint32_t bytes,std::uint32_t wait_kind)
{
    namespace tf=hbfsim::timing_future;
    if (!future_local(f) || !future_local(metadata)) return {};
    const auto enter=EvalDelayClock{}();
#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
    auto* diagnostic_record=future_delay_existing(instruction,bytes);
    const bool diagnostic_requested=
        !future_delay_config_is_zero(__hbfsim_eval_future_delay_config_v1);
    if (diagnostic_requested && !diagnostic_record)
        return {0,tf::kUnsupported,tf::State::TerminalError};
    if (diagnostic_record) {
        diagnostic_record->wait_enter_ns=enter;
        diagnostic_record->valid_bits|=kFutureDelayWaitEnter;
    }
#endif
    auto* h=future_header();
    WaitState watch{f->deadline_ns,h ? system_acquire(&h->heartbeat_ns) : 0,enter};
    for (;;) {
        h=future_header();const auto now=EvalDelayClock{}();
        const auto status=future_transition(*f,*metadata,instruction,bytes,h,now,
            future_liveness(h,f->control_generation,now,&watch),true,static_cast<tf::WaitKind>(wait_kind));
        if (status==tf::kPending) {
            // Sleep out the bulk of the wait, spin only the tail.
            //
            // Why this is not a micro-optimisation. A real HBF scoreboard
            // would make the consuming warp ineligible the moment it reaches
            // the consumer. A software future cannot: the warp has to be
            // selected at least once to check whether the value is ready. With
            // a sleep that happens a handful of times; with the zero-backoff
            // spin this loop used to run, it happens thousands of times across
            // one modeled access, and each pass re-reads the shared control
            // header over host-mapped memory -- the same region the host
            // service daemon is writing completions into. The polling then
            // costs issue slots and PCIe bandwidth that other warps needed to
            // hide their own latency, so the measured end-to-end time carries
            // both the injected delay and the cost of waiting for it, with no
            // way to separate them.
            //
            // wait_sleep_ns never sleeps past the target and never sleeps
            // more than half of what is left, so the liveness, deadline and
            // control-generation checks below still run at a bounded rate
            // rather than being skipped for the whole wait. When the target is
            // unset or already past it returns 0 and this stays a spin, which
            // is the correct behaviour while the reservation is still being
            // published.
            //
            // The target is the earlier of ready_ns and deadline_ns, not
            // ready_ns alone. ready_ns is a modeled completion time and
            // nothing clamps it to the deadline, so sleeping toward it could
            // push the timeout check below past the deadline by as much as a
            // whole nap -- the ISA caps one sleep at 1 ms. Waiting on the
            // earlier of the two keeps the timeout as prompt as it was before
            // this loop slept at all, which the zero-backoff spin it replaced
            // got right by accident.
            const auto limit = f->ready_ns < f->deadline_ns ? f->ready_ns
                                                            : f->deadline_ns;
            const auto nap = hbfsim::device::wait_sleep_ns(
                now, limit, kWaitBackoffCapNs, kWaitSpinFloorNs);
            if (nap != 0) {
                __nanosleep(nap);
            }
            continue;
        }
        if (status!=tf::kReady) {
#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
            if (diagnostic_record) {
                diagnostic_record->wait_exit_ns=EvalDelayClock{}();
                diagnostic_record->status=status;
                diagnostic_record->valid_bits|=kFutureDelayWaitExit;
            }
#endif
            return {0,status,f->state};
        }
        // The value is an actual call input and output. C6 must verify the
        // optimized native-load -> wait-result -> consumer SASS dependency.
        asm volatile("mov.b64 %0, %0;" : "+l"(native_bits) : : "memory");
#if defined(HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC) && \
    HBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC
        if (diagnostic_record) {
            diagnostic_record->wait_exit_ns=EvalDelayClock{}();
            diagnostic_record->status=status;
            diagnostic_record->valid_bits|=kFutureDelayWaitExit;
        }
#endif
        return {native_bits,status,f->state};
    }
}
#endif


// --------------------------------------------------------------- FAST settle
// Entry points of the settle mode (include/hbfsim/fast_settle.hpp): the PTX
// pass calls __hbfsim_settle_enter once per thread at the top of an entry
// kernel and __hbfsim_settle_exit before every return. Loads in between log
// their first touch of a page inline (no call, no wait).

namespace {

namespace settle = hbfsim::fast_settle;

constexpr std::uint64_t kSettleLivenessPollNs = 10'000'000;

// The device timing state through the helper's cache with plain loads: every
// field read here is written by the host before the launch (or by an earlier
// launch), so no acquire is needed. A miss takes the helper's lookup.
__device__ hbfsim::device::DeviceTimingState* settle_timing_state(
    std::uint64_t control_address, std::uint64_t generation)
{
    const auto* cache = reinterpret_cast<const volatile unsigned long long*>(
        __hbfsim_device_state_cache);
    const auto control = cache[0];
    const auto epoch = cache[1];
    const auto pointer = cache[2];
    if (control == control_address && epoch == generation && pointer != 0) {
        auto* state = reinterpret_cast<hbfsim::device::DeviceTimingState*>(
            static_cast<std::uintptr_t>(pointer));
        const auto* fields = reinterpret_cast<const volatile std::uint64_t*>(state);
        const auto magic = fields[0];
        const auto version = fields[1];
        const auto poisoned = *reinterpret_cast<const volatile std::uint64_t*>(&state->poisoned);
        if (magic == hbfsim::device::kDeviceTimingStateMagic &&
            version == generation && poisoned == 0) {
            return state;
        }
    }
    return cached_timing_state(control_address, generation);
}

// The settle area the host published for this control generation, or null.
__device__ settle::Area* settle_area_of(
    const hbfsim::device::DeviceTimingState* state, std::uint64_t generation)
{
    const auto* snapshot = control_snapshot_of(state);
    const auto address =
        *reinterpret_cast<const volatile std::uint64_t*>(&snapshot->head.fast_area_address);
    if (address == 0) {
        return nullptr;
    }
    auto* area = reinterpret_cast<settle::Area*>(static_cast<std::uintptr_t>(address));
    const auto* fields =
        reinterpret_cast<const volatile std::uint64_t*>(&area->descriptor);
    const auto magic = fields[0];
    const auto version = fields[1];
    return magic == settle::kDescriptorMagic && version == generation ? area : nullptr;
}

__device__ std::uint64_t device_load(const std::uint64_t* address)
{
    return *reinterpret_cast<const volatile std::uint64_t*>(address);
}

// Keeps the launch's start in its slot (~t; 0 = unset): the entry time of
// the first warp of block 0, the first block the GPU dispatches. Only that
// warp writes (no read, no atomic in the other warps).
__device__ void note_launch_start(settle::LaunchSlot* slot)
{
    if ((blockIdx.x | blockIdx.y | blockIdx.z) == 0 &&
        threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z) < 32) {
        *reinterpret_cast<volatile std::uint64_t*>(&slot->start) = ~gpu_time_ns();
    }
}

// HBM cache: the launch's claim time (ns) for elapsed_without_claims, read
// and cleared from the slot and, for a multi-wave grid, its wave buckets.
__device__ __noinline__ std::uint64_t settle_launch_claim_ns(settle::Area* area, settle::LaunchSlot* slot,
                                                             std::uint64_t resident)
{
    const auto slot_claim = device_load(&slot->claim_ns);
    if (slot_claim != 0) *reinterpret_cast<volatile std::uint64_t*>(&slot->claim_ns) = 0;
    const std::uint64_t grid_blocks = static_cast<std::uint64_t>(gridDim.x) * gridDim.y * gridDim.z;
    if (resident == 0 || grid_blocks <= resident) return slot_claim;
    const auto grid_waves = (grid_blocks + resident - 1) / resident;
    auto* claims = area->wave_claim[slot - area->slots];
    return settle::launch_claim_ns(
        slot_claim,
        [&](std::uint32_t i) {
            const auto v = __ldcg(&claims[i]);
            if (v != 0) __stcg(&claims[i], static_cast<std::uint64_t>(0));
            return v;
        },
        grid_waves, false);
}

// HBM cache: the pool counters of the launch's misses (its pages).
__device__ __noinline__ void settle_launch_cache_misses(settle::Area* area, std::uint64_t pages)
{
    const auto table_address = area->descriptor.arch_table;
    if (table_address == 0) return;
    auto* table = reinterpret_cast<hbfsim::arch::ArchPoolTable*>(static_cast<std::uintptr_t>(table_address));
    settle::account_cache_misses(hbfsim::arch::DeviceArchOps{}, *table,
                                 settle::descriptor_cache_pool(area->descriptor.cache), pages);
}

__device__ __forceinline__ std::uint64_t settle_sense_ns(const settle::Area* area)
{
    // Both buffers' entries travel with the selector: one trip to memory.
    const auto selector = device_load(&area->latency.selector);
    const auto first = device_load(&area->latency.smallest[0]);
    const auto second = device_load(&area->latency.smallest[1]);
    return settle::batch_sense_ns(
        area->descriptor, hbfsim::fast_latency::buffer_of_selector(selector) ? second : first);
}

// The settling thread requests one transfer for the launch. Mailboxes
// are local to a context. The host compares arrivals on its monotonic
// clock, independent of the origins of the GPUs' global timers.
__device__ __noinline__ std::uint64_t shared_link_delay(
    const settle::Area* area, std::uint64_t grid, std::uint64_t pages,
    std::uint64_t elapsed, const SharedControlHeader* header)
{
    auto& m = reinterpret_cast<settle::LinkMailbox*>(
        area->totals.shared_mailboxes)[grid % settle::kLaunchSlots];
    m.elapsed_ns = elapsed;
    system_release(&m.pages, pages);
    const auto start = gpu_time_ns();
    while (system_acquire(&m.pages) != 0) {
        // Bound service failure separately from any modeled wait.
        if (gpu_time_ns() - start > 5'000'000'000ULL ||
            system_acquire(&header->shutdown) || system_acquire(&header->fault))
            asm volatile("trap;");
        __nanosleep(128);
    }
    if (!m.duration_ns) asm volatile("trap;");  // host reservation failed
    // The first page leaves its stack one sense latency after the start.
    const auto end = hbfsim::arch::sat_add(
        m.duration_ns, hbfsim::arch::sat_add(settle_sense_ns(area), area->descriptor.link_rtt_ns));
    return end > elapsed ? end - elapsed : 0;
}

// A cached launch shares the pool's queues with the prefetches issued before
// it. Takes the launch's turns there, from the launch's start on, and returns
// the time left until the last page arrives. Without earlier prefetches the queues are idle at the
// launch's start and this is settle_transfer_delay's batch.
// The link of a shared pool is its host's (shared_link_delay).
__device__ __noinline__ std::uint64_t settle_queue_delay(settle::Area* area, std::uint64_t pages,
                                                         std::uint64_t elapsed)
{
    const auto& d = area->descriptor;
    auto& tails = reinterpret_cast<hbfsim::arch::ArchPoolTable*>(static_cast<std::uintptr_t>(d.arch_table))
                      ->tails[settle::descriptor_cache_pool(d.cache)];
    hbfsim::arch::DeviceArchOps ops{};
    const auto now = gpu_time_ns();
    const auto start = now - elapsed;
    const auto queue = settle_queue(module_constant(&__hbfsim_control_generation));
    if (queue.area != nullptr) {
        const auto end = settle::pool_batch(ops, *area, queue.shape, d.stacks, start, pages);
        return hbfsim::arch::wait_ns(
            hbfsim::arch::sat_add(end, settle_sense_ns(area) + (d.has_link != 0 ? d.link_rtt_ns : 0)), now);
    }
    const auto per_stack = (pages + d.stacks - 1) / d.stacks;
    const auto transfer = settle::ps_to_ns(settle::sat_mul64(per_stack, d.stack_transfer_ps));
    std::uint64_t first = ~0ULL, end = 0;
    for (std::uint32_t i = 0; i < d.stacks; ++i) {
        const auto step = hbfsim::arch::reserve_tail(ops, &tails.stack_tail_ns[i], start, transfer);
        first = step.start < first ? step.start : first;
        end = hbfsim::arch::max_u64(end, step.end);
    }
    if (d.has_link != 0) {
        if (area->totals.shared_mailboxes == 0) {
            const auto step = hbfsim::arch::reserve_tail(
                ops, &tails.link_tail_ns, first,
                settle::ps_to_ns(settle::sat_mul64(pages, d.link_transfer_ps)));
            end = hbfsim::arch::max_u64(end, step.end);
        }
        end = hbfsim::arch::sat_add(end, d.link_rtt_ns);
    }
    return hbfsim::arch::wait_ns(hbfsim::arch::sat_add(end, settle_sense_ns(area)), now);
}

// Whether this run computes delays without applying them.
__device__ __noinline__ bool settle_zero_injected()
{
    const auto control_address = module_constant(&__hbfsim_control);
    const auto generation = module_constant(&__hbfsim_control_generation);
    const auto* header = reinterpret_cast<const SharedControlHeader*>(
        static_cast<std::uintptr_t>(control_address));
    if (const auto* state = cached_timing_state(control_address, generation)) {
        const auto view = open_control_snapshot(control_snapshot_of(state), control_address, generation);
        if (view.usable) header = view.header;
    }
    return (system_acquire(&header->reserved0) & hbfsim::control_flags::kZeroInjectedWait) != 0;
}

// Load the bandwidth parameters only while computing the transfer.
// Holding the whole descriptor through re-fetch lookup and link service
// can push a 1,024-thread kernel over the register limit.
// queue: a cached launch, which waits behind earlier prefetches.
template<bool queue>
__device__ __noinline__ std::uint64_t settle_transfer_delay(
    settle::Area* area, std::uint64_t request_word, std::uint64_t pages,
    std::uint64_t latency, std::uint64_t elapsed)
{
    settle::Descriptor descriptor = area->descriptor;
    descriptor.sense_ns = settle_sense_ns(area);
    // Pool bandwidth by request size (profile key bandwidth_by_request_bytes):
    // the per-page stack transfer at the launch's smallest request size.
    if (request_word != 0) {
        descriptor.stack_transfer_ps = settle::request_stack_ps(
            area->request_bandwidth, settle::request_bytes_of_word(request_word),
            descriptor.stack_transfer_ps);
    }
    std::uint64_t busiest = 0;
    if (descriptor.interleaved) {
        auto* counts = area->stack_pages[grid_epoch() % settle::kLaunchSlots];
        std::uint64_t observed = 0;
        for (std::uint32_t i = 0; i < descriptor.stacks; ++i) {
            const auto count = device_load(&counts[i]);
            observed += count;
            busiest = hbfsim::arch::max_u64(busiest, count);
            *reinterpret_cast<volatile std::uint64_t*>(&counts[i]) = 0;
        }
        if (observed == 0 || observed > pages) asm volatile("trap;");
        (void)device_fetch_add(&area->totals.busiest_stack_pages, busiest);
        // Re-fetch provides only a byte total. Keep the observed skew and
        // distribute the extra transfers evenly across stacks.
        const auto extra = pages - observed;
        busiest += (extra + descriptor.stacks - 1) / descriptor.stacks;
    }
    const auto delay = settle::settle_delay_overlap_ns(descriptor, pages, latency, elapsed, busiest);
    if constexpr (queue) {
        // A run that does not wait leaves the queues to the prefetches.
        if (!settle_zero_injected())
            return hbfsim::arch::max_u64(delay, settle_queue_delay(area, pages, elapsed));
    }
    return delay;
}

// Runs in one thread: the last warp of a launch to finish.
// registers: the native kernel's registers per thread (0 = unknown).
// cached_module: built with the cache claim. The other modules never run on a
// cached pool (__hbfsim_settle_enter traps), and without that step's code
// their kernels keep the registers of a 1,024-thread block.
template<bool serial, bool cached_module = false>
__device__ __noinline__ void settle_launch(settle::Area* area,
                                           settle::LaunchSlot* slot,
                                           std::uint64_t grid,
                                           std::uint64_t threads,
                                           std::uint32_t registers)
{
    // A module built with the consume-point wait already waited in the
    // kernel: record the settle rule, apply nothing.
    const bool consume = (registers & settle::kConsumeExitFlag) != 0;
    // The computed-stall variant: the slot's chain is the longest thread
    // stall in ns, and the delay is settle::slack_delay_ns.
    const bool slack = (registers & settle::kSlackExitFlag) != 0;
    // Re-fetch option: the entry's signature hash rides in bits 8..28.
    const bool refetch = (registers & settle::kRefetchExitFlag) != 0;
    const auto refetch_hash = (registers >> 8) & 0x1fffffU;
    registers &= settle::kRegistersMask;
    const auto start_word = device_load(&slot->start);
    const auto pages = device_load(&slot->pages) + (device_load(&slot->packed) >> 32);
    const auto warp_chain = device_load(&slot->chain);
    // Largest warp sum of first-touch latencies (fast_latency.hpp).
    const auto warp_latency = device_load(&slot->latency);
    const std::uint64_t block_threads =
        static_cast<std::uint64_t>(blockDim.x) * blockDim.y * blockDim.z;
    // Waves of the blocks that read a registered page: a block that returns
    // before any such load frees its slot at once and forms no wave.
    const auto busy_threads = device_load(&slot->busy_threads);
    const std::uint64_t blocks =
        busy_threads != 0 ? (busy_threads + block_threads - 1) / block_threads
                          : static_cast<std::uint64_t>(gridDim.x) * gridDim.y * gridDim.z;
    // Shared memory of this block, static + dynamic, for the occupancy limit.
    std::uint32_t block_smem = 0;
    asm volatile("mov.u32 %0, %%total_smem_size;" : "=r"(block_smem));
    // Blocks resident at once (32-bit arithmetic: the same count as
    // fast_settle::resident_blocks, shorter code on the device).
    // One block always fits in one wave, including its claim-time bucket.
    const auto grid_blocks = static_cast<std::uint64_t>(gridDim.x) * gridDim.y * gridDim.z;
    const auto resident = grid_blocks == 1 ? 1U : settle::resident_blocks32(
        static_cast<std::uint32_t>(block_threads), block_smem, registers,
        settle::DeviceLimits{area->descriptor.sm_count, area->descriptor.max_threads_per_sm,
                             area->descriptor.max_blocks_per_sm,
                             area->descriptor.max_smem_per_sm,
                             area->descriptor.reserved_smem_per_block,
                             area->descriptor.max_regs_per_sm});
    const std::uint64_t waves = resident == 0 || blocks == 0 ? 1 : (blocks + resident - 1) / resident;
    const auto chain = settle::sat_mul64(warp_chain, waves);
    // HBM cache claims: their time is taken out of the kernel's elapsed run
    // (one value for a one-wave grid, one per wave otherwise). Separate
    // functions keep settle_launch's own register count (the settled
    // kernel's count includes it).
    const bool cached = cached_module && (area->descriptor.cache & settle::kDescriptorCacheOn) != 0;
    const auto claim_ns = cached ? settle_launch_claim_ns(area, slot, resident) : 0;
    // Latency term: per wave of blocks, the largest latency of the warps
    // that claimed a page in it (fast_settle::wave_latency_sum_by); a wave
    // that found its pages fetched in this launch adds nothing. A grid of one
    // wave writes no bucket: its term is the largest warp latency.
    std::uint64_t latency = warp_latency;
    if (resident != 0 && grid_blocks > resident) {
        const auto grid_waves = (grid_blocks + resident - 1) / resident;
        auto* buckets = area->wave_latency[slot - area->slots];
        const auto fixed = grid_waves < settle::kWaveBuckets ? grid_waves : settle::kWaveBuckets;
        latency = settle::wave_latency_sum_by(
            [&](std::uint32_t i) {
                const auto v = __ldcg(&buckets[i]);
                if (v != 0) __stcg(&buckets[i], static_cast<std::uint64_t>(0));
                return v;
            },
            fixed);
        // Waves from kWaveBuckets on: the launch's run of the wave arena,
        // reserved by its first late writer (none: no late wave claimed).
        const auto base = device_load(&slot->wave_arena_base);
        if (grid_waves > settle::kWaveBuckets && base != 0) {
            const auto entries = settle::wave_arena_entries(grid_waves);
            latency = hbfsim::arch::sat_add(latency, settle::wave_latency_sum_by(
                [&](std::uint32_t i) {
                    return __ldcg(&area->wave_arena[settle::wave_arena_index(base, settle::kWaveBuckets + i)]);
                },
                grid_waves - settle::kWaveBuckets));
            for (std::uint64_t i = 0; i < entries; ++i) {
                __stcg(&area->wave_arena[settle::wave_arena_index(base, settle::kWaveBuckets + i)],
                       static_cast<std::uint64_t>(0));
            }
            if (grid_waves - settle::kWaveBuckets > settle::kWaveArena) {
                (void)device_fetch_add(&area->wave_arena_shared, 1);
            }
        }
        *reinterpret_cast<volatile std::uint64_t*>(&slot->wave_arena_base) = 0;
    }
    const auto accesses = device_load(&slot->accesses);
    const auto access_bytes = device_load(&slot->access_bytes);
    // Request-size option: the launch's smallest request (0 none measured).
    const auto request_word = device_load(&slot->request_bytes);
    if (request_word != 0) *reinterpret_cast<volatile std::uint64_t*>(&slot->request_bytes) = 0;
    // The slot is reused by launch grid + kLaunchSlots.
    *reinterpret_cast<volatile std::uint64_t*>(&slot->accesses) = 0;
    *reinterpret_cast<volatile std::uint64_t*>(&slot->busy_threads) = 0;
    *reinterpret_cast<volatile std::uint64_t*>(&slot->access_bytes) = 0;
    *reinterpret_cast<volatile std::uint64_t*>(&slot->packed) = 0;
    *reinterpret_cast<volatile std::uint64_t*>(&slot->pages) = 0;
    *reinterpret_cast<volatile std::uint64_t*>(&slot->chain) = 0;
    *reinterpret_cast<volatile std::uint64_t*>(&slot->latency) = 0;
    *reinterpret_cast<volatile std::uint64_t*>(&slot->threads) = 0;
    *reinterpret_cast<volatile std::uint64_t*>(&slot->start) = 0;
    const auto& descriptor = area->descriptor;
    // The kernel's own run so far (earliest entry to now): the transfer
    // overlaps it, the latency term adds to it (settle_delay_overlap_ns).
    std::uint64_t elapsed = 0;
    if (start_word != 0) {
        const auto start = ~start_word;
        const auto now = gpu_time_ns();
        elapsed = now > start ? now - start : 0;
    }
    elapsed = settle::elapsed_without_claims(elapsed, claim_ns, 1);
    // Slack: the latency bits of the exit accumulators are the threads'
    // computed stalls (ns), so 'latency' is the per-wave stall sum.
    (void)slack;
    // Re-fetch option: a launch with a page read by two blocks takes its
    // bandwidth term from the measured weight bytes of its signature; one
    // whose every page was read by one block keeps its pages (r = 1).
    std::uint64_t transfer_pages = pages;
    if (refetch) {
        const auto multi = device_load(&slot->refetch_multi);
        *reinterpret_cast<volatile std::uint64_t*>(&slot->refetch_multi) = 0;
        auto& table = area->refetch;
        if (multi == 0) {
            (void)device_fetch_add(&table.prefiltered_launches, 1);
        } else if (const auto* entry = settle::refetch_find(table, refetch_hash, gridDim.x,
                                                            gridDim.y, gridDim.z);
                   entry != nullptr) {
            transfer_pages = settle::refetch_pages(pages, 1ULL << descriptor.page_shift,
                                                   entry->dram_read_bytes,
                                                   entry->non_weight_bytes);
            (void)device_fetch_add(&table.scaled_launches, 1);
        } else {
            bool listed = false;
            const auto known = *reinterpret_cast<const volatile std::uint32_t*>(&table.missing_count);
            for (std::uint32_t i = 0; i < known && i < settle::kRefetchMissing; ++i) {
                const auto& m = table.missing[i];
                listed = listed || (m.hash == refetch_hash && m.grid_x == gridDim.x &&
                                    m.grid_y == gridDim.y && m.grid_z == gridDim.z);
            }
            if (!listed) {
                const auto at = atomicAdd(&table.missing_count, 1U);
                if (at < settle::kRefetchMissing) {
                    table.missing[at] = settle::RefetchMissing{refetch_hash, gridDim.x, gridDim.y,
                                                               gridDim.z};
                }
            }
        }
    }
    // Memory the L2 cache does not keep (RequestBandwidth::every_read): the
    // transfer covers the bytes loaded, not the distinct pages. The byte count
    // comes from the request accounting; without it the launch cannot be timed.
    const bool every_read = area->request_bandwidth.every_read != 0 && pages != 0;
    if (every_read) {
        if (access_bytes == 0) asm volatile("trap;");
        transfer_pages = settle::repeated_transfer_pages(area->request_bandwidth, transfer_pages, access_bytes,
                                                         descriptor.page_shift);
    }
    // In a cached launch pages counts new transfers. An earlier prefetch
    // may still have outstanding work even when every page is already tagged.
    auto delay = pages == 0
                     ? (cached ? latency : 0)
                     : cached && !consume
                     ? settle_transfer_delay<cached_module>(area, request_word, transfer_pages, latency,
                                                            elapsed)
                     : settle_transfer_delay<false>(area, request_word, transfer_pages,
                                                    consume && every_read ? 0 : latency, elapsed);
    // HBM cache: the launch's pages are its misses; account them in the pool
    // counters once per launch, as the per-access path accounts each demand
    // fill (fast_settle_cache.hpp).
    if (cached && pages != 0) settle_launch_cache_misses(area, pages);

    const auto control_address = module_constant(&__hbfsim_control);
    const auto generation = module_constant(&__hbfsim_control_generation);
    auto* header = reinterpret_cast<SharedControlHeader*>(
        static_cast<std::uintptr_t>(control_address));
    auto* state = cached_timing_state(control_address, generation);
    std::uint32_t flags = 0;
    if (state != nullptr) {
        const auto* snapshot = control_snapshot_of(state);
        const auto view = open_control_snapshot(snapshot, control_address, generation);
        flags = view.usable ? view.header->reserved0
                            : system_acquire(&header->reserved0);
    } else {
        flags = system_acquire(&header->reserved0);
    }
    const bool zero = (flags & hbfsim::control_flags::kZeroInjectedWait) != 0;
    const auto mailboxes = area->totals.shared_mailboxes;
    if (mailboxes && transfer_pages && !zero) {
        const auto remaining = shared_link_delay(area, grid, transfer_pages, elapsed, header);
        // In wait mode the kernel already paid its local page service.
        // In computed-stall/settle mode the link overlaps the local term.
        delay = consume ? remaining : hbfsim::arch::max_u64(delay, remaining);
    }
    std::uint64_t origin = 0;
    bool matched_serial = false;
    std::uint64_t transfer = 0;
    // The serial entry is separate so ordinary launches retain their
    // register footprint, including 1,024-thread blocks.
    if constexpr (serial) {
        if (!consume && !slack && !cached && !mailboxes && !descriptor.interleaved &&
            !descriptor.has_link &&
            settle::serial_match(area->totals.serial_grid, grid, threads, pages, chain)) {
            matched_serial = true;
            origin = area->totals.serial_start_ns;
            transfer = settle_transfer_delay<false>(area, request_word, pages, 0, 0);
            (void)device_fetch_add(&area->totals.serial_launches, 1);
        }
    }
    // Use the same clock sample to debit work already done and begin
    // the residual wait. A second sample here would add dispatch time.
    const auto begin = gpu_time_ns();
    if constexpr (serial) {
        if (matched_serial) delay = settle::serial_remaining_ns(latency, transfer, origin, begin);
    }
    // A wait-mode kernel has waited for first touches only.
    const bool apply = !zero && (!consume || mailboxes || every_read) && delay != 0 &&
                       descriptor.mode == static_cast<std::uint32_t>(settle::Mode::Apply);
    auto end = begin;
    bool timed_out = false;
    if (apply) {
        const auto target = hbfsim::device::saturating_add(begin, delay);
        // No built-in cap: the wait lasts the modeled delay unless the run
        // set a safety cap (descriptor.wait_cap_ns; hits count as timeouts).
        const auto deadline = hbfsim::device::saturating_add(begin, descriptor.wait_cap_ns);
        auto next_poll = hbfsim::device::saturating_add(begin, kSettleLivenessPollNs);
        for (;;) {
            const auto now = gpu_time_ns();
            if (now >= target) {
                end = now;
                break;
            }
            if (descriptor.wait_cap_ns != 0 && now >= deadline) {
                end = now;
                timed_out = true;
                break;
            }
            if (now >= next_poll) {
                next_poll = hbfsim::device::saturating_add(now, kSettleLivenessPollNs);
                if (system_acquire(&header->shutdown) != 0 ||
                    system_acquire(&header->fault) != 0) {
                    end = now;
                    timed_out = true;
                    break;
                }
            }
            const auto nap = hbfsim::device::wait_sleep_ns(
                now, descriptor.wait_cap_ns != 0 && deadline < target ? deadline : target,
                kWaitBackoffCapNs, kWaitSpinFloorNs);
            if (nap != 0) {
                __nanosleep(nap);
            }
        }
    }
    const auto realized = end - begin;

    auto& totals = area->totals;
    const auto sequence = device_fetch_add(&totals.launches, 1);
    (void)device_fetch_add(&totals.pages, pages);
    (void)device_fetch_add(&totals.delay_ns, delay);
    (void)device_fetch_add(&totals.latency_ns, latency);
    (void)device_fetch_add(&totals.realized_ns, realized);
    if (timed_out) {
        (void)device_fetch_add(&totals.timeouts, 1);
    }
    atomicMax(reinterpret_cast<unsigned long long*>(&totals.max_chain),
              static_cast<unsigned long long>(chain));
    auto& record = area->records[sequence % settle::kRecordSlots];
    record.grid = grid;
    record.pages = pages;
    record.chain = chain;
    record.delay_ns = delay;
    record.realized_ns = realized;
    record.settle_begin_ns = begin;
    record.applied = apply ? 1U : 0U;
    record.waves = static_cast<std::uint32_t>(waves);
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> ready(record.sequence);
    ready.store(sequence + 1, cuda::memory_order_release);
    if (device_load(&area->flash.word) != 0) {
        auto& span = area->flash.launch[sequence % hbfsim::fast_flash::kLaunchRing];
        span[0] = begin - elapsed;
        span[1] = end;
    }

    if (access_accounting_enabled()) {
        // Settle mode counts the loads that read a registered page: each is
        // admitted and completed (the delay is charged per launch), and each
        // first-touched page is one service request. Loads outside every
        // range are not counted (supported/out-of-range counters stay 0).
        auto& counters = __hbfsim_access_accounting_counters;
        (void)system_fetch_add(&counters.in_range_accesses, accesses);
        (void)system_fetch_add(&counters.in_range_intersection_bytes, access_bytes);
        (void)system_fetch_add(&counters.modeled_admitted_accesses, accesses);
        (void)system_fetch_add(&counters.modeled_admitted_bytes, access_bytes);
        (void)system_fetch_add(&counters.service_completed_accesses, accesses);
        (void)system_fetch_add(&counters.service_completed_bytes, access_bytes);
        (void)system_fetch_add(&counters.service_requests, pages);
    }
    if (state != nullptr) {
        (void)device_fetch_add(&state->fast_requests, pages);
        (void)device_fetch_add(
            &state->fast_modeled_ns,
            settle::sat_mul64(pages, descriptor.unscaled_page_service_ns));
        if (delay != 0) {
            (void)device_fetch_add(&state->wait_events, 1);
            (void)device_fetch_add(&state->charged_wait_ns, delay);
            (void)device_fetch_add(&state->critical_wait_ns, delay);
        }
        if (realized != 0) {
            (void)device_fetch_add(&state->realized_wait_ns, realized);
        }
    }
}

}  // namespace

struct alignas(8) HbfsimSettleView {
    std::uint64_t begin;
    std::uint64_t span;
    std::uint64_t states;
    std::uint64_t area;
    std::uint32_t epoch;
    std::uint32_t shift;
    std::uint32_t latency_word;  // fast_latency::class_word of this launch
    std::uint32_t wave;          // this block's wave (fast_settle::block_wave)
};
static_assert(sizeof(HbfsimSettleView) == 48);

// This block's wave for the latency buckets (registers: the native
// kernel's registers per thread, 0 = unknown).
__device__ std::uint32_t settle_block_wave(const settle::Descriptor& d, std::uint32_t registers)
{
    if (gridDim.x == 1 && gridDim.y == 1 && gridDim.z == 1)
        return settle::kSingleWave;
    std::uint32_t block_smem = 0;
    asm volatile("mov.u32 %0, %%total_smem_size;" : "=r"(block_smem));
    const std::uint64_t block_threads = static_cast<std::uint64_t>(blockDim.x) * blockDim.y * blockDim.z;
    const auto resident = settle::resident_blocks32(
        static_cast<std::uint32_t>(block_threads), block_smem, registers & settle::kRegistersMask,
        settle::DeviceLimits{d.sm_count, d.max_threads_per_sm, d.max_blocks_per_sm, d.max_smem_per_sm,
                             d.reserved_smem_per_block, d.max_regs_per_sm});
    const std::uint64_t grid_blocks = static_cast<std::uint64_t>(gridDim.x) * gridDim.y * gridDim.z;
    const std::uint64_t block =
        blockIdx.x + static_cast<std::uint64_t>(gridDim.x) *
                         (blockIdx.y + static_cast<std::uint64_t>(gridDim.y) * blockIdx.z);
    return settle::block_wave(block, grid_blocks, resident);
}

// The page-state view of this launch. An unbound module (no control alias)
// gets an empty view: its loads keep native semantics, as with the helper.
// A bound module without a usable settle area traps: settle mode cannot model
// this configuration and must not run it silently unmodeled.
extern "C" __device__ __noinline__ HbfsimSettleView __hbfsim_settle_enter(std::uint32_t registers)
{
    // One lane of each converged group looks the view up; the others take
    // it by shuffle (the view is the same for every thread of the launch).
    const auto mask = __activemask();
    const auto leader = __ffs(static_cast<int>(mask)) - 1;
    HbfsimSettleView view{};
    std::uint32_t fault = 0;
    if (static_cast<int>(lane_id()) == leader) {
        const auto control_address = module_constant(&__hbfsim_control);
        const auto generation = module_constant(&__hbfsim_control_generation);
        if (control_address != 0 && generation != 0) {
            auto* state = settle_timing_state(control_address, generation);
            auto* area = state != nullptr ? settle_area_of(state, generation) : nullptr;
            const auto selector =
                area != nullptr
                    ? *reinterpret_cast<const volatile std::uint64_t*>(&area->latency.selector)
                    : 0;
            if (area == nullptr || selector == 0 ||
                !settle::module_fits_pool(registers, area->descriptor.cache, area->descriptor.interleaved)) {
                // No usable area, or a module built without the claim its
                // pool needs (it would charge every hit of the HBM cache, or
                // count no page for a stack).
                fault = 1;
            } else {
                // The latency table of this launch: the buffer the selector
                // names now stays the launch's table (fast_latency.hpp).
                view.latency_word = hbfsim::fast_latency::class_word(selector);
                note_launch_start(&area->slots[grid_epoch() % settle::kLaunchSlots]);
                const auto& d = area->descriptor;
                view.wave = settle_block_wave(d, registers);
                view.begin = d.hull_begin;
                view.shift = d.page_shift;
                view.span = d.hull_pages << d.page_shift;
                view.states = d.page_states;
                view.area = reinterpret_cast<std::uintptr_t>(area);
                view.epoch = settle::epoch_of(grid_epoch());
            }
        }
    }
    if (__shfl_sync(mask, fault, leader) != 0) {
        __hbfsim_fault(static_cast<std::uint32_t>(RequestStatus::Unsupported));
    }
    view.begin = __shfl_sync(mask, view.begin, leader);
    view.span = __shfl_sync(mask, view.span, leader);
    view.states = __shfl_sync(mask, view.states, leader);
    view.area = __shfl_sync(mask, view.area, leader);
    view.epoch = __shfl_sync(mask, view.epoch, leader);
    view.shift = __shfl_sync(mask, view.shift, leader);
    view.latency_word = __shfl_sync(mask, view.latency_word, leader);
    view.wave = __shfl_sync(mask, view.wave, leader);
    return view;
}

// The wave-arena entry of a late wave (>= kWaveBuckets) of this launch. The
// first late writer reserves the launch's run (wave_arena_entries of its
// grid waves) from the ring and publishes 1 + its start in the slot; the
// others wait the few instructions that takes. Only grids of more than
// kWaveBuckets waves reach this.
__device__ __noinline__ std::uint64_t* settle_arena_entry(settle::Area* area, settle::LaunchSlot* slot,
                                                          std::uint32_t wave, std::uint32_t registers)
{
    auto* word = reinterpret_cast<unsigned long long*>(&slot->wave_arena_base);
    auto base = *reinterpret_cast<volatile unsigned long long*>(word);
    if (base == 0) {
        const auto old = atomicCAS(word, 0ULL, static_cast<unsigned long long>(settle::kWaveArenaBusy));
        if (old == 0) {
            std::uint32_t block_smem = 0;
            asm volatile("mov.u32 %0, %%total_smem_size;" : "=r"(block_smem));
            const auto& d = area->descriptor;
            const std::uint64_t block_threads =
                static_cast<std::uint64_t>(blockDim.x) * blockDim.y * blockDim.z;
            const std::uint64_t grid_blocks = static_cast<std::uint64_t>(gridDim.x) * gridDim.y * gridDim.z;
            const auto resident = settle::resident_blocks32(
                static_cast<std::uint32_t>(block_threads), block_smem, registers & settle::kRegistersMask,
                settle::DeviceLimits{d.sm_count, d.max_threads_per_sm, d.max_blocks_per_sm,
                                     d.max_smem_per_sm, d.reserved_smem_per_block, d.max_regs_per_sm});
            const auto grid_waves = (grid_blocks + resident - 1) / resident;
            const auto start = device_fetch_add(&area->wave_arena_cursor,
                                                settle::wave_arena_entries(grid_waves));
            base = 1 + start % settle::kWaveArena;
            __threadfence();
            atomicExch(word, base);
        } else {
            base = old;
        }
    }
    while (base == settle::kWaveArenaBusy) {
        base = *reinterpret_cast<volatile unsigned long long*>(word);
    }
    return &area->wave_arena[settle::wave_arena_index(base, wave)];
}

// Called by every thread before it returns: one lane per converged group adds
// the group's first touches, longest chain and largest latency sum to the
// launch slot and counts its threads; the lane that completes the count
// settles the launch. acc: the thread's accumulator, chain << 40 | sum of
// its first-touch latencies (fast_latency.hpp).
// registers: the native kernel's registers per thread, an immediate the pass
// read with ptxas (0 = unknown: the waves ignore the register limit).
// wave: this block's wave (fast_settle::block_wave), from the entry call.
// Keep the ordinary exit free of serial-path live registers. A 1024-thread
// block has at most 64 registers per thread on devices with 64K registers.
template<bool serial, bool cached_module = false>
__device__ __forceinline__ void settle_exit_impl(
    std::uint64_t acc, std::uint32_t pages, std::uint32_t accesses,
    std::uint32_t access_bytes, std::uint32_t registers, std::uint64_t area_address,
    std::uint32_t wave)
{
    if (area_address == 0) {
        return;
    }
    const auto mask = __activemask();
    const auto chain = static_cast<std::uint32_t>(hbfsim::fast_latency::chain_of(acc));
    const auto own_latency = hbfsim::fast_latency::latency_of(acc);
    const auto longest = __reduce_max_sync(mask, chain);
    // 64-bit maximum of the lanes' latency sums: the high halves first, then
    // the low halves of the lanes that hold the largest high half.
    const auto latency_high = __reduce_max_sync(mask, static_cast<std::uint32_t>(own_latency >> 32));
    const auto latency_low = __reduce_max_sync(
        mask, static_cast<std::uint32_t>(own_latency >> 32) == latency_high
                  ? static_cast<std::uint32_t>(own_latency)
                  : 0U);
    const auto group_latency = (static_cast<std::uint64_t>(latency_high) << 32) | latency_low;
    const auto touched = __reduce_add_sync(mask, pages);
    // In-range loads and bytes for the request accounting; 64-bit sums of
    // the lanes' 32-bit counts (two 16-bit halves each, as account_cohort).
    const auto group_accesses =
        static_cast<std::uint64_t>(__reduce_add_sync(mask, accesses & 0xffffU)) +
        (static_cast<std::uint64_t>(__reduce_add_sync(mask, accesses >> 16)) << 16);
    const auto group_bytes =
        static_cast<std::uint64_t>(__reduce_add_sync(mask, access_bytes & 0xffffU)) +
        (static_cast<std::uint64_t>(__reduce_add_sync(mask, access_bytes >> 16)) << 16);
    const auto busy = __popc(__ballot_sync(mask, accesses != 0));
    // Order the lanes' stack counts and request widths before the
    // leader settles them, even when no inter-warp atomic is needed.
    __syncwarp(mask);
    if (static_cast<int>(lane_id()) != __ffs(static_cast<int>(mask)) - 1) {
        return;
    }
    auto* area = reinterpret_cast<settle::Area*>(
        static_cast<std::uintptr_t>(area_address));
    const auto grid = grid_epoch();
    auto* slot = &area->slots[grid % settle::kLaunchSlots];
    const auto threads =
        static_cast<std::uint64_t>(gridDim.x) * gridDim.y * gridDim.z *
        (static_cast<std::uint64_t>(blockDim.x) * blockDim.y * blockDim.z);
    const std::uint64_t arrivals = __popc(mask);
    if (settle::store_warp_exit(*slot, threads, arrivals, touched, longest, busy, group_latency)) {
        if (group_accesses && access_accounting_enabled()) {
            slot->accesses = group_accesses;
            slot->access_bytes = group_bytes;
        }
        // The caller is also the only reader of these reductions.
        settle_launch<serial, cached_module>(area, slot, grid, threads, registers);
        return;
    }
    // Request accounting (module-local, off unless the driver enabled it):
    // the slot collects the launch's in-range loads; the settling thread
    // adds them to the module's counters once.
    if (busy != 0) {
        (void)device_fetch_add(&slot->busy_threads, static_cast<std::uint64_t>(busy));
    }
    if (group_accesses != 0 && access_accounting_enabled()) {
        (void)device_fetch_add(&slot->accesses, group_accesses);
        (void)device_fetch_add(&slot->access_bytes, group_bytes);
    }
    // Raise the launch's longest warp chain only when this group's is longer
    // than what the slot already holds (most groups' chains are equal).
    if (longest != 0 &&
        longest > *reinterpret_cast<const volatile std::uint64_t*>(&slot->chain)) {
        atomicMax(reinterpret_cast<unsigned long long*>(&slot->chain),
                  static_cast<unsigned long long>(longest));
    }
    if (group_latency != 0 &&
        group_latency > *reinterpret_cast<const volatile std::uint64_t*>(&slot->latency)) {
        atomicMax(reinterpret_cast<unsigned long long*>(&slot->latency),
                  static_cast<unsigned long long>(group_latency));
    }
    if (group_latency != 0 && wave != settle::kSingleWave) {
        // The largest latency per wave; the wave index came from the entry
        // call (no memory read here: a dependent load would lengthen every
        // warp's exit, and so every wave). Fire-and-forget maximum. Waves
        // from kWaveBuckets on use the launch's run of the wave arena.
        auto* bucket = wave < settle::kWaveBuckets ? &area->wave_latency[slot - area->slots][wave]
                                                   : settle_arena_entry(area, slot, wave, registers);
        asm volatile("red.relaxed.gpu.global.max.u64 [%0], %1;" ::"l"(bucket),
                     "l"(static_cast<unsigned long long>(group_latency))
                     : "memory");
    }
    if (threads < (1ULL << 32)) {
        // One atomic: first touches in the high half, threads in the low
        // half. acq_rel orders the chain update above before the count, so
        // the group that completes the count sees every chain.
        const auto add = (static_cast<std::uint64_t>(touched) << 32) | arrivals;
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device> packed(slot->packed);
        const auto now = packed.fetch_add(add, cuda::memory_order_acq_rel) + add;
        if ((now & 0xffffffffULL) != threads) {
            return;
        }
    } else {
        __threadfence();
        if (touched != 0) {
            (void)device_fetch_add(&slot->pages, touched);
        }
        if (device_fetch_add(&slot->threads, arrivals) + arrivals != threads) {
            return;
        }
    }
    __threadfence();
    settle_launch<serial, cached_module>(area, slot, grid, threads, registers);
}

extern "C" __device__ __noinline__ void __hbfsim_settle_exit(
    std::uint64_t acc, std::uint32_t pages, std::uint32_t accesses,
    std::uint32_t access_bytes, std::uint32_t registers, std::uint64_t area_address,
    std::uint32_t wave)
{
    settle_exit_impl<false>(acc, pages, accesses, access_bytes, registers, area_address, wave);
}

// The exit of a module built with TransformRequest::fast_cache.
extern "C" __device__ __noinline__ void __hbfsim_settle_cached_exit(
    std::uint64_t acc, std::uint32_t pages, std::uint32_t accesses,
    std::uint32_t access_bytes, std::uint32_t registers, std::uint64_t area_address,
    std::uint32_t wave)
{
    settle_exit_impl<false, true>(acc, pages, accesses, access_bytes, registers, area_address, wave);
}

// Keep the computed stall until every guard succeeds. An unmarked stream,
// split warp, disjoint lane addresses or page reuse retains ordinary slack.
extern "C" __device__ __noinline__ void __hbfsim_auto_exit(
    std::uint64_t acc, std::uint32_t pages, std::uint32_t accesses,
    std::uint32_t access_bytes, std::uint32_t registers, std::uint64_t area_address,
    std::uint32_t wave, std::uint64_t service)
{
    if (!area_address) return;
    auto* area = reinterpret_cast<settle::Area*>(static_cast<std::uintptr_t>(area_address));
    const auto mask = __activemask();
    const auto threads = static_cast<std::uint64_t>(gridDim.x) * gridDim.y * gridDim.z *
                         blockDim.x * blockDim.y * blockDim.z;
    if (threads <= 32 && __all_sync(mask, service != ~0ULL)) {
        const auto touched = __reduce_add_sync(mask, pages);
        const auto chain = __reduce_max_sync(mask, static_cast<std::uint32_t>(
            hbfsim::fast_latency::chain_of(acc)));
        const auto reads = __reduce_add_sync(mask, accesses);
        const auto& d = area->descriptor;
        if (settle::auto_serial_match(area->totals.serial_grid, grid_epoch(), threads,
                                      __popc(mask), touched, chain, reads) &&
            !(d.cache & settle::kDescriptorCacheOn) && !d.interleaved &&
            !d.has_link && !area->totals.shared_mailboxes) {
            registers &= ~settle::kSlackExitFlag;
            acc = service;
        }
    }
    settle_exit_impl<true>(acc, pages, accesses, access_bytes, registers, area_address, wave);
}

extern "C" __device__ __noinline__ void __hbfsim_serial_exit(
    std::uint64_t acc, std::uint32_t pages, std::uint32_t accesses,
    std::uint32_t access_bytes, std::uint32_t registers, std::uint64_t area_address,
    std::uint32_t wave)
{
    settle_exit_impl<true>(acc, pages, accesses, access_bytes, registers, area_address, wave);
}


// The part of a claim that the inline code of a module built with
// TransformRequest::fast_cache or fast_interleaved leaves to a call: every
// claim of a cached pool but the plain hit (fast_settle_cache.hpp), and the
// stack queue of a consume-point wait. word: the page's directory word as the
// thread read it; page: its index in the hull. flags bit 0: another thread
// claimed the page in this launch, only look; bit 1: a consume-point wait.
// Returns the entry to add (miss: miss_entry; filled hit: 0; in-flight hit:
// the time left), the outcome (fast_settle::CacheClaimKind) and the call's
// duration in ns, which the settle step takes out of the kernel's own run.
struct alignas(8) HbfsimSettleCacheResult {
    std::uint64_t entry;
    std::uint32_t kind;
    std::uint32_t spent_ns;
};
static_assert(sizeof(HbfsimSettleCacheResult) == 16);

extern "C" __device__ __noinline__ HbfsimSettleCacheResult __hbfsim_settle_cache(
    std::uint64_t area_address, std::uint64_t miss_entry, std::uint64_t word, std::uint32_t page,
    std::uint32_t flags)
{
    // No warp collective in here: the calling lanes take different paths, and
    // a membermask taken at the entry is not the set of lanes that reach a
    // later collective together (Qwen3-30B a1 deadlocked that way). Misses are
    // accounted per launch by the settle step from the launch's page count,
    // filled hits per warp at the exit (__hbfsim_settle_cache_exit).
    const auto begin = gpu_time_ns();
    HbfsimSettleCacheResult result{miss_entry,
                                   static_cast<std::uint32_t>(settle::CacheClaimKind::Uncached), 0};
    auto* area = reinterpret_cast<settle::Area*>(static_cast<std::uintptr_t>(area_address));
    // The descriptor and the table's shape do not change during a launch:
    // ordinary, cached loads, issued together.
    const auto& d = area->descriptor;
    const auto directory = d.directory, cached = d.cache, table_address = d.arch_table;
    const bool lookup = (flags & 1U) != 0;
    hbfsim::arch::DeviceArchOps ops{};
    if (directory != 0 && (cached & settle::kDescriptorCacheOn) != 0) {
        auto& table = *reinterpret_cast<hbfsim::arch::ArchPoolTable*>(
            static_cast<std::uintptr_t>(table_address));
        const hbfsim::arch::TagArrayDesc cache = table.cache;
        const auto claim = settle::directory_claim(
            ops, cache, reinterpret_cast<std::uint64_t*>(static_cast<std::uintptr_t>(directory)), page,
            word, begin, miss_entry, lookup);
        result.entry = claim.entry;
        result.kind = static_cast<std::uint32_t>(claim.kind);
        if (!lookup) {
            auto& counters = table.counters[settle::descriptor_cache_pool(cached)];
            if (claim.kind == settle::CacheClaimKind::InflightHit) {
                ops.add64(&counters.cache_inflight_hits, 1);
            } else if (claim.kind == settle::CacheClaimKind::Miss) {
                if (claim.evicted) ops.add64(&counters.cache_evictions, 1);
                if (d.interleaved != 0) {
                    ops.add64(&area->stack_pages[grid_epoch() % settle::kLaunchSlots]
                                                [hbfsim::arch::directory_stack(word)], 1);
                }
            }
        }
    } else if (directory != 0 && d.interleaved != 0 && !lookup && (flags & 2U) != 0) {
        // Every stack has its own queue; the page is ready its sense latency
        // after its place in it (arch_pool.hpp, pipelining rule).
        const auto arrival = (begin - device_load(&area->totals.consume_base_ns)) * 1000;
        const auto step = hbfsim::arch::reserve_tail(
            ops, &area->stack_tail_ps[hbfsim::arch::directory_stack(word)], arrival,
            d.stack_transfer_ps);
        const auto own = settle::ps_to_ns(d.stack_transfer_ps);
        const auto service = hbfsim::fast_latency::latency_of(miss_entry);
        result.entry = hbfsim::fast_latency::entry(
            (service > own ? service - own : 0) + settle::ps_to_ns(step.end - arrival));
    }
    const auto spent = gpu_time_ns() - begin;
    result.spent_ns = static_cast<std::uint32_t>(spent > 0xffffffffULL ? 0xffffffffULL : spent);
    return result;
}

// Before each exit of a module with the cache claim: the warp's longest
// per-thread sum of claim time (claim_ns, ns) goes into the launch slot
// (maximum), for fast_settle::elapsed_without_claims in the settle step.
// wave: the block's wave (fast_settle::block_wave; kSingleWave for a grid
// resident at once): a multi-wave grid keeps one maximum per wave.
// hits: the thread's filled cache hits (claims), added to the pool's
// cache_hits once per converged group.
extern "C" __device__ __noinline__ void __hbfsim_settle_cache_exit(std::uint32_t claim_ns,
                                                                  std::uint64_t area_address,
                                                                  std::uint32_t wave, std::uint32_t hits)
{
    if (area_address == 0) return;
    const auto mask = __activemask();
    const auto longest = __reduce_max_sync(mask, claim_ns);
    const auto group_hits = __reduce_add_sync(mask, hits);
    const bool leader = static_cast<int>(lane_id()) == __ffs(static_cast<int>(mask)) - 1;
    if (leader && group_hits != 0) {
        auto* area = reinterpret_cast<settle::Area*>(static_cast<std::uintptr_t>(area_address));
        const auto cache_word = area->descriptor.cache;
        const auto table_address = area->descriptor.arch_table;
        if ((cache_word & settle::kDescriptorCacheOn) != 0 && table_address != 0) {
            auto* table = reinterpret_cast<hbfsim::arch::ArchPoolTable*>(static_cast<std::uintptr_t>(table_address));
            const auto pool = settle::descriptor_cache_pool(cache_word);
            atomicAdd(reinterpret_cast<unsigned long long*>(&table->counters[pool].cache_hits),
                      static_cast<unsigned long long>(group_hits));
        }
    }
    if (longest != 0 && leader) {
        auto* area = reinterpret_cast<settle::Area*>(static_cast<std::uintptr_t>(area_address));
        const auto index = grid_epoch() % settle::kLaunchSlots;
        auto* word = wave == settle::kSingleWave ? &area->slots[index].claim_ns
                                                 : &area->wave_claim[index][settle::claim_bucket(wave)];
        atomicMax(reinterpret_cast<unsigned long long*>(word), static_cast<unsigned long long>(longest));
    }
}

// FAST settle with a consume variant (TransformRequest::fast_consume): the
// settle view of __hbfsim_settle_enter plus, for mode 1 (wait) and 2
// (computed stall), whether this run waits (0 in zero-injected runs), and,
// for mode 2, the launch's start for the settle step (LaunchSlot::reserved
// holds ~earliest start; 0 = unset). The page service and pool transfer the
// claims need are in the descriptor (fast_settle::consume_view).
struct alignas(8) HbfsimSettleView2 {
    std::uint64_t begin;
    std::uint64_t span;
    std::uint64_t states;
    std::uint64_t area;
    std::uint32_t epoch;
    std::uint32_t shift;
    std::uint32_t on;
    std::uint32_t latency_word;  // fast_latency::class_word of this launch
    std::uint32_t wave;          // this block's wave (fast_settle::block_wave)
    std::uint32_t reserved;
};
static_assert(sizeof(HbfsimSettleView2) == 56);

extern "C" __device__ __noinline__ HbfsimSettleView2 __hbfsim_settle_enter2(std::uint32_t mode,
                                                                           std::uint32_t registers)
{
    const auto mask = __activemask();
    const auto leader = __ffs(static_cast<int>(mask)) - 1;
    HbfsimSettleView2 view{};
    std::uint32_t fault = 0;
    if (static_cast<int>(lane_id()) == leader) {
        const auto control_address = module_constant(&__hbfsim_control);
        const auto generation = module_constant(&__hbfsim_control_generation);
        if (control_address != 0 && generation != 0) {
            auto* state = settle_timing_state(control_address, generation);
            auto* area = state != nullptr ? settle_area_of(state, generation) : nullptr;
            const auto selector =
                area != nullptr
                    ? *reinterpret_cast<const volatile std::uint64_t*>(&area->latency.selector)
                    : 0;
            if (area == nullptr || selector == 0 ||
                (mode == 1 && area->descriptor.has_link != 0) ||
                !settle::module_fits_pool(registers, area->descriptor.cache, area->descriptor.interleaved)) {
                // No usable area, or a linked pool, whose round trip and link
                // queue the wait variant does not model per page.
                fault = 1;
            } else {
                view.latency_word = hbfsim::fast_latency::class_word(selector);
                const auto& d = area->descriptor;
                view.wave = settle_block_wave(d, registers);
                view.begin = d.hull_begin;
                view.shift = d.page_shift;
                view.span = d.hull_pages << d.page_shift;
                view.states = d.page_states;
                view.area = reinterpret_cast<std::uintptr_t>(area);
                view.epoch = settle::epoch_of(grid_epoch());
                const auto* snapshot = control_snapshot_of(state);
                const auto opened = open_control_snapshot(snapshot, control_address, generation);
                auto* header = reinterpret_cast<SharedControlHeader*>(
                    static_cast<std::uintptr_t>(control_address));
                const std::uint32_t flags = opened.usable ? opened.header->reserved0
                                                          : system_acquire(&header->reserved0);
                view.on = (flags & hbfsim::control_flags::kZeroInjectedWait) != 0 ? 0U : 1U;
                note_launch_start(&area->slots[grid_epoch() % settle::kLaunchSlots]);
                if (mode == 1 &&
                    *reinterpret_cast<const volatile std::uint64_t*>(&area->totals.consume_base_ns) == 0) {
                    // Origin of the pool queue the wait variant keeps in ps.
                    atomicCAS(reinterpret_cast<unsigned long long*>(&area->totals.consume_base_ns), 0ULL,
                              static_cast<unsigned long long>(gpu_time_ns()));
                }
            }
        }
    }
    if (__shfl_sync(mask, fault, leader) != 0) {
        __hbfsim_fault(static_cast<std::uint32_t>(RequestStatus::Unsupported));
    }
    view.begin = __shfl_sync(mask, view.begin, leader);
    view.span = __shfl_sync(mask, view.span, leader);
    view.states = __shfl_sync(mask, view.states, leader);
    view.area = __shfl_sync(mask, view.area, leader);
    view.epoch = __shfl_sync(mask, view.epoch, leader);
    view.shift = __shfl_sync(mask, view.shift, leader);
    view.on = __shfl_sync(mask, view.on, leader);
    view.latency_word = __shfl_sync(mask, view.latency_word, leader);
    view.wave = __shfl_sync(mask, view.wave, leader);
    return view;
}
