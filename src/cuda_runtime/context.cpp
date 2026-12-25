#include "context.hpp"

#include "capacity_runtime.hpp"
#include "capacity_fast.hpp"
#include "resident_space.hpp"
#include "range_table.hpp"

#include "../host_service/control_layout.hpp"
#include "../host_service/request_dispatcher.hpp"

#include <hbfsim/profile.hpp>
#include <hbfsim/fast_impl.hpp>
#include <hbfsim/fast_latency.hpp>
#include <hbfsim/fast_latency_config.hpp>
#include <hbfsim/fast_settle.hpp>
#include <hbfsim/fast_refetch.hpp>
#include <hbfsim/launch_gate_abi.hpp>
#include <hbfsim/fast_prefilter.hpp>

#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
#include <cuda.h>
#include <cuda_runtime_api.h>
#include "shared_pool_service.hpp"
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <dlfcn.h>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <linux/memfd.h>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <sys/random.h>
#include <atomic>
#include <thread>
#include <vector>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <vector>

extern char** environ;

struct hbfsim_context {
    void* control_mapping{MAP_FAILED};
    void* device_control{nullptr};
    std::size_t control_bytes{0};
    int control_fd{-1};
    int capacity_program_fd{-1};
    void* capacity_program_mapping{MAP_FAILED};
    std::size_t capacity_program_bytes{0};
    std::unique_ptr<hbfsim::host_service::CapacityProgramObligationTable> capacity_programs;
    std::chrono::steady_clock::time_point capacity_close_deadline{};
    std::atomic<bool> capacity_quarantined{false};
    std::size_t capacity_registry_slot{std::numeric_limits<std::size_t>::max()};
    pid_t daemon_pid{-1};
    std::uint64_t request_timeout_ns{0};
    bool cuda_registered{false};
    bool gpu_exclusive_producer{false};
    bool device_state_poisoned{false};
    hbfsim::host_service::DeviceTimingState* device_timing_state{nullptr};
    void* launch_pages{nullptr};  // entries of the per-launch page table, device memory
    // Sequence of the device copy of the range table (after the wait track in
    // the device state allocation): odd while it is being rewritten.
    std::uint64_t control_snapshot_sequence{0};
    // FAST-path pre-filter (include/hbfsim/fast_prefilter.hpp): descriptor +
    // cells, rebuilt with the device copy of the range table.
    void* prefilter{nullptr};
    std::uint64_t prefilter_bytes{0};
    // Architecture pools: one device allocation holding the ArchPoolTable and
    // its tag arrays, published through reserved_device_state[0..1].
    void* arch_pool_table{nullptr};
    std::uint64_t arch_pool_allocation_bytes{0};
    // FAST settle (include/hbfsim/fast_settle.hpp): the area published in
    // ControlSnapshotHead::fast_area_address and its page-state array. Arrays
    // replaced by a larger hull are kept until release, since a launch may
    // still read them.
    void* settle_area{nullptr};
    hbfsim::fast_settle::Descriptor settle_descriptor{};  // as last written there
    // More of the last range table's settings, for the in-kernel wait's view.
    hbfsim::arch::TagArrayDesc settle_cache{};
    hbfsim::fast_settle::RequestBandwidth settle_requests{};
    bool flash_lead{false};  // hbfsim_flash_configure: transfers moved earlier
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    std::string shared_pool_path;
    std::unique_ptr<hbfsim::shared_pool::Service> shared_link;
#endif
    void* settle_states{nullptr};
    hbfsim::fast_refetch::Storage settle_storage{};
    std::vector<void*> settle_retired_states;
    // Page directory (include/hbfsim/arch_pool.hpp) of the area's page hull:
    // the words, their hull, and the spans they were written for. Replaced
    // arrays go to settle_retired_states.
    struct SettleDirectory {
        void* words{nullptr};
        std::uint64_t capacity{0};
        std::uint64_t begin{0};
        std::uint32_t shift{0};
        std::vector<hbfsim::fast_settle::DirectorySpan> spans;
    } settle_directory;
    // Flash effects (include/hbfsim/fast_flash.hpp): the page-latency table
    // and the trace array hbfsim_flash_configure last allocated.
    void* flash_latency{nullptr};
    void* flash_trace{nullptr};
    std::string settle_refusal;
    // The page-state array of the current settle area (hbfsim_fast_page_states).
    hbfsim_page_states settle_view{};
    // Kernels may read pages of the pool and pages of the same tensors in HBM:
    // the ranges leave out parts of their allocations, or the caller has the
    // array above to place pages itself.
    bool settle_ranges_partial{false};
    // Some ranges hold pages in HBM (HBFSIM_CACHE_POLICY_NATIVE).
    bool settle_native{false};
    bool settle_pages_placed{false};
    bool settle_cache_note{false};  // printed: cached pool, settle without the profile
    // Read-latency provider of settle mode (include/hbfsim/fast_latency.hpp):
    // its configuration, the publisher of the area's latency tables, the
    // pool and time scale the entries were computed for, and the updater
    // thread of the time-varying model sources. latency_mutex serialises
    // every publish (updater, hbfsim_fast_latency_publish, reconfiguration).
    std::mutex latency_mutex;
    std::condition_variable latency_wake;
    hbfsim::fast_latency::Publisher latency_publisher;
    hbfsim::fast_latency::Config latency_config;
    hbfsim::arch::PoolParams latency_pool{};
    std::uint32_t latency_time_scale{0};
    bool latency_ready{false};
    bool latency_stop{false};
    std::thread latency_updater;
    void* latency_stream{nullptr};  // cudaStream_t, non-blocking
    std::chrono::steady_clock::time_point latency_start{};
    std::vector<std::uint64_t> latency_entries;
    std::string latency_error;
    std::string report_dir;
    const hbfsim::LaunchGateApiV2* launch_gate_api_v2{nullptr};
    const hbfsim::LaunchGateApiV3* launch_gate_api_v3{nullptr};
    const hbfsim::LaunchGateApiV4* launch_gate_api_v4{nullptr};
    hbfsim::LaunchGateApiV3 launch_gate_v4_prefix{};
    std::uint64_t control_generation{0};
    std::uintptr_t cuda_context{0};
    int device_ordinal{-1};
    bool timing_owner_active{false};
    bool daemon_ready{false};
    hbfsim::runtime::AfterBeginRetireHook after_begin_retire{nullptr};
    void* after_begin_retire_state{nullptr};
    std::unique_ptr<hbfsim::Profile> profile;
    std::unique_ptr<hbfsim::runtime::CapacityRuntime> capacity;
    std::array<std::unique_ptr<hbfsim::runtime::CapacityMapping>,
               hbfsim::host_service::kRangeCapacity>
        capacity_mappings;
    std::unique_ptr<hbfsim::runtime::RangeTable> ranges;
    // FAST capacity (capacity_fast.hpp): capacity ranges of a FAST settle run
    // with HBFSIM_CAPACITY=1. Declared after capacity: destroyed first.
    std::unique_ptr<hbfsim::runtime::FastCapacity> fast_capacity;
    // Its veto in the capacity runtime's HbmCache. Declared after
    // fast_capacity: cleared before the engine is destroyed (the cache keeps
    // the function and would otherwise call into a destroyed engine).
    hbfsim::runtime::ScopedEvictionVeto fast_capacity_veto;
    std::uint64_t next_capacity_request_id{1};
    std::mutex capacity_mutex;
    std::mutex process_mutex;
};

namespace hbfsim::runtime {
namespace {

using host_service::ControlView;

#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
host_service::ControlSnapshot* control_snapshot_of(hbfsim_context* context) noexcept
{
    return reinterpret_cast<host_service::ControlSnapshot*>(
        reinterpret_cast<std::byte*>(context->device_timing_state) +
        sizeof(host_service::DeviceTimingState) +
        sizeof(host_service::DeviceWaitTrack));
}

// HBFSIM_COMPREHENSIVE_MERGE=launch_page: publish the table behind the control
// snapshot (include/hbfsim/launch_pages.hpp). Always writes it, zero when off.
bool publish_launch_pages(hbfsim_context& context, std::uint32_t timing_model)
{
    hbfsim::launch_pages::Table table{};
    const char* merge = std::getenv("HBFSIM_COMPREHENSIVE_MERGE");
    const bool on = merge != nullptr && std::string_view(merge) == "launch_page";
    if (merge != nullptr && !on && std::string_view(merge) != "off" && *merge != 0) {
        std::fprintf(stderr, "HBFSim: HBFSIM_COMPREHENSIVE_MERGE must be off or launch_page\n");
        return false;
    }
    if (on && timing_model != HBFSIM_MODEL_FAST) {
        const auto sets = hbfsim::launch_pages::sets_for(
            context.profile ? context.profile->request_unit() : 4096);
        const auto bytes = sets * hbfsim::launch_pages::kWays * sizeof(hbfsim::launch_pages::Entry);
        if (::cudaMalloc(&context.launch_pages, bytes) != cudaSuccess ||
            ::cudaMemset(context.launch_pages, 0, bytes) != cudaSuccess) {
            return false;
        }
        table.magic = hbfsim::launch_pages::kMagic;
        table.entries = reinterpret_cast<std::uintptr_t>(context.launch_pages);
        table.sets = sets;
    }
    return ::cudaMemcpy(reinterpret_cast<std::byte*>(context.device_timing_state) +
                            host_service::kDeviceStateBytes - sizeof(table),
                        &table, sizeof(table), cudaMemcpyHostToDevice) == cudaSuccess;
}

// ------------------------------------------------ settle read-latency provider
// (include/hbfsim/fast_latency.hpp). Writes go to the area's latency tables
// on a private non-blocking stream, each write synchronised before the next,
// so the entries are on the device before the selector that names them.
struct DeviceTableWriter final : hbfsim::fast_latency::TableWriter {
    std::byte* tables{nullptr};
    cudaStream_t stream{nullptr};
    bool write(std::size_t offset, const void* data, std::size_t bytes) override
    {
        if (stream == nullptr) {
            return ::cudaMemcpy(tables + offset, data, bytes, cudaMemcpyHostToDevice) ==
                   cudaSuccess;
        }
        return ::cudaMemcpyAsync(tables + offset, data, bytes, cudaMemcpyHostToDevice,
                                 stream) == cudaSuccess &&
               ::cudaStreamSynchronize(stream) == cudaSuccess;
    }
};

DeviceTableWriter latency_writer(const hbfsim_context* context) noexcept
{
    DeviceTableWriter writer;
    writer.tables = static_cast<std::byte*>(context->settle_area) +
                    offsetof(hbfsim::fast_settle::Area, latency);
    writer.stream = static_cast<cudaStream_t>(context->latency_stream);
    return writer;
}

// The table entries of the configured provider at elapsed_ns after the start.
std::vector<std::uint64_t> latency_entries_at(const hbfsim_context* context,
                                              std::uint64_t elapsed_ns)
{
    namespace fl = hbfsim::fast_latency;
    const auto& config = context->latency_config;
    if (config.provider == fl::Provider::Fixed) {
        return fl::fixed_entries(context->latency_pool, context->latency_time_scale);
    }
    const double temperature = config.source == fl::Source::Thermal
                                   ? fl::read_temperature_k(config.temperature_file)
                                   : 0.0;
    return fl::service_entries(context->latency_pool, context->latency_time_scale,
                               fl::model_read_latency(config, elapsed_ns, temperature));
}

// Thread of the schedule and thermal sources: every period it computes the
// table and publishes it when it changed (a schedule step boundary, a new
// derating level). Launches pick the new table up at their next start.
void latency_updater_main(hbfsim_context* context, int device)
{
    if (device >= 0) (void)::cudaSetDevice(device);
    std::unique_lock lock(context->latency_mutex);
    const auto period = std::chrono::nanoseconds(context->latency_config.period_ns);
    auto next = context->latency_start + period;
    while (!context->latency_stop) {
        if (context->latency_wake.wait_until(lock, next, [&] { return context->latency_stop; })) {
            break;
        }
        const auto now = std::chrono::steady_clock::now();
        const auto elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - context->latency_start)
                .count());
        try {
            auto entries = latency_entries_at(context, elapsed);
            if (entries != context->latency_entries) {
                auto writer = latency_writer(context);
                if (context->latency_publisher.publish(writer, entries,
                                                       context->latency_config.class_shift)) {
                    context->latency_entries = std::move(entries);
                }
            }
        } catch (...) {
        }
        next += period;
        if (next < now) next = now + period;
    }
}

void stop_latency_updater(hbfsim_context* context) noexcept
{
    {
        std::lock_guard lock(context->latency_mutex);
        context->latency_stop = true;
    }
    context->latency_wake.notify_all();
    if (context->latency_updater.joinable()) context->latency_updater.join();
    std::lock_guard lock(context->latency_mutex);
    context->latency_stop = false;
}

// Publishes the provider's first table for this pool and time scale (once;
// again only when they change) and starts the updater of a time-varying
// source. Returns null on success, else the refusal reason.
const char* configure_fast_latency(hbfsim_context* context,
                                   const hbfsim::arch::PoolParams& pool,
                                   std::uint32_t pool_id, std::uint32_t time_scale)
{
    namespace fl = hbfsim::fast_latency;
    {
        std::lock_guard lock(context->latency_mutex);
        if (context->latency_ready && context->latency_time_scale == time_scale &&
            std::memcmp(&context->latency_pool, &pool, sizeof(pool)) == 0) {
            return nullptr;
        }
    }
    stop_latency_updater(context);
    std::lock_guard lock(context->latency_mutex);
    context->latency_ready = false;
    std::string profile_json;
    if (context->profile) {
        for (const auto& p : context->profile->pools) {
            if (p.id == pool_id) profile_json = p.read_latency_provider;
        }
    }
    try {
        context->latency_config = fl::choose_config(std::getenv("HBFSIM_FAST_LATENCY_PROVIDER"),
                                                    std::getenv("HBFSIM_FAST_LATENCY_CONFIG"),
                                                    profile_json);
    } catch (const std::exception& error) {
        if (context->latency_error != error.what()) {
            std::fprintf(stderr, "HBFSim: FAST settle read-latency provider: %s\n", error.what());
            context->latency_error = error.what();
        }
        return "latency_provider_config";
    }
    if (context->latency_stream == nullptr) {
        cudaStream_t stream = nullptr;
        if (::cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            return "latency_stream";
        }
        context->latency_stream = stream;
    }
    context->latency_pool = pool;
    context->latency_time_scale = time_scale;
    context->latency_start = std::chrono::steady_clock::now();
    std::vector<std::uint64_t> entries;
    try {
        entries = latency_entries_at(context, 0);
    } catch (const std::exception&) {
        return "latency_provider_entries";
    }
    auto writer = latency_writer(context);
    const std::uint32_t kind[2] = {static_cast<std::uint32_t>(context->latency_config.provider),
                                   static_cast<std::uint32_t>(context->latency_config.source)};
    if (!writer.write(offsetof(fl::Tables, provider), kind, sizeof(kind)) ||
        !context->latency_publisher.publish(writer, entries, context->latency_config.class_shift)) {
        return "latency_table_write";
    }
    context->latency_entries = std::move(entries);
    context->latency_ready = true;
    const auto source = context->latency_config.source;
    if (context->latency_config.provider == fl::Provider::Model &&
        (source == fl::Source::Schedule || source == fl::Source::Thermal)) {
        int device = -1;
        (void)::cudaGetDevice(&device);
        context->latency_updater = std::thread(latency_updater_main, context, device);
    }
    return nullptr;
}

bool write_directory_words(void* words, const hbfsim::fast_settle::DirectorySpan& span,
                           const std::vector<std::uint64_t>& image)
{
    return ::cudaMemcpy(static_cast<std::uint64_t*>(words) + span.first, image.data(),
                        image.size() * sizeof(std::uint64_t), cudaMemcpyHostToDevice) == cudaSuccess;
}

// The page directory for the current range table (pools behind the HBM cache
// or with several stacks; none for the others). Ranges added under the same
// hull start only add their words, so the cache keeps its contents. Any other
// change of the hull or of a page's logical number lays the words out anew
// and carries the cache's tags over. Publishes the directory in the pool
// table and returns its device address through 'address' (0 = none).
bool update_settle_directory(hbfsim_context* context, const hbfsim::fast_settle::Plan& plan,
                             const std::vector<hbfsim::fast_settle::RangeSpan>& ranges,
                             const hbfsim::arch::ArchPoolTable& table, std::uint64_t& address)
{
    namespace fs = hbfsim::fast_settle;
    namespace arch = hbfsim::arch;
    address = 0;
    if (!plan.cache && !plan.striped) return true;
    const auto spans = fs::directory_spans(plan, ranges.data(), ranges.size());
    if (spans.empty()) return false;
    const auto stacks = table.pools[plan.pool].stacks;
    auto& dir = context->settle_directory;
    const auto overlaps = [](const fs::DirectorySpan& a, const fs::DirectorySpan& b) {
        return a.first < b.first + b.pages && b.first < a.first + a.pages;
    };
    const auto entries_needed = fs::directory_entries(plan);
    bool keep = dir.words != nullptr && entries_needed <= dir.capacity && dir.begin == plan.begin &&
                dir.shift == plan.shift;
    std::vector<fs::DirectorySpan> added;
    for (const auto& s : spans) {
        const bool known = std::find(dir.spans.begin(), dir.spans.end(), s) != dir.spans.end();
        if (known) continue;
        keep = keep && std::none_of(dir.spans.begin(), dir.spans.end(),
                                    [&](const auto& old) { return overlaps(old, s); });
        added.push_back(s);
    }
    if (keep) {
        for (const auto& s : added) {
            if (!write_directory_words(dir.words, s, fs::directory_image(s, stacks))) return false;
            dir.spans.push_back(s);
        }
    } else {
        std::vector<std::vector<std::uint64_t>> images;
        for (const auto& s : spans) images.push_back(fs::directory_image(s, stacks));
        const auto& counters = table.counters[plan.pool];
        const std::size_t ways = static_cast<std::size_t>(table.cache.sets) * table.cache.ways;
        if (plan.cache && counters.cache_misses + counters.prefetch_requests != 0) {
            // No launch may install pages while the tags move.
            std::vector<arch::TagEntry> entries(ways);
            auto* tags = reinterpret_cast<void*>(static_cast<std::uintptr_t>(table.cache.entries_address));
            if (::cudaDeviceSynchronize() != cudaSuccess ||
                ::cudaMemcpy(entries.data(), tags, ways * sizeof(arch::TagEntry),
                             cudaMemcpyDeviceToHost) != cudaSuccess) {
                return false;
            }
            fs::rebind_directory(table.cache, entries, spans, images);
            if (::cudaMemcpy(tags, entries.data(), ways * sizeof(arch::TagEntry),
                             cudaMemcpyHostToDevice) != cudaSuccess) {
                return false;
            }
        }
        if (dir.words == nullptr || entries_needed > dir.capacity) {
            const auto capacity = std::max(entries_needed, std::min(dir.capacity * 2, fs::kMaxStatePages));
            void* words = nullptr;
            if (::cudaMalloc(&words, capacity * sizeof(std::uint64_t)) != cudaSuccess) return false;
            if (dir.words != nullptr) context->settle_retired_states.push_back(dir.words);
            dir.words = words;
            dir.capacity = capacity;
        }
        if (::cudaMemset(dir.words, 0, plan.pages * sizeof(std::uint64_t)) != cudaSuccess) return false;
        for (std::size_t i = 0; i < spans.size(); ++i) {
            if (!write_directory_words(dir.words, spans[i], images[i])) return false;
        }
        dir.begin = plan.begin;
        dir.shift = plan.shift;
        dir.spans = spans;
    }
    if (plan.native && ::cudaMemset(static_cast<std::uint64_t*>(dir.words) + plan.pages, 0,
                                    2 * plan.pages * sizeof(std::uint64_t)) != cudaSuccess) {
        return false;
    }
    address = reinterpret_cast<std::uintptr_t>(dir.words);
    const arch::PageDirectoryDesc desc{address, plan.begin, plan.pages, plan.shift, 0};
    return ::cudaMemcpy(static_cast<std::byte*>(context->arch_pool_table) +
                            offsetof(arch::ArchPoolTable, directory),
                        &desc, sizeof(desc), cudaMemcpyHostToDevice) == cudaSuccess;
}

// FAST settle area for the current range table: the descriptor and the
// page-state array (registered pages 0, other pages of the hull kNever).
// Returns the area's device address, or 0 when settle mode cannot model this
// configuration (then a settle-mode kernel traps at its first launch; the
// reason is printed once when HBFSIM_FAST_IMPL=settle).
std::uint64_t update_fast_settle(hbfsim_context* context,
                                 const host_service::SharedRangeRecord* records,
                                 std::uint32_t count,
                                 const host_service::SharedControlHeader& header) noexcept
{
    try {
        const auto refuse = [&](const char* reason) -> std::uint64_t {
            // Printed once per reason when settle kernels may meet it (they
            // trap at their first launch): settle is the default FAST
            // implementation (include/hbfsim/fast_impl.hpp).
            if (hbfsim::fast_impl::settle_expected(std::getenv("HBFSIM_FAST_IMPL"),
                                                   std::getenv("HBFSIM_FAST_PROFILE"),
                                                   reason) &&
                context->settle_refusal != reason &&
                // FAST capacity: the pass took the helper by itself
                // (fast_impl::capacity_fallback): no settle kernel runs.
                !(hbfsim::fast_capacity::capacity_declared(std::getenv("HBFSIM_CAPACITY")) &&
                  hbfsim::fast_impl::capacity_fallback_reason(
                      hbfsim::fast_impl::choose_from_environment().reason))) {
                std::fprintf(stderr,
                             "HBFSim: FAST settle unavailable: %s (settle-mode kernels trap; "
                             "run with HBFSIM_FAST_IMPL=helper, or name the profile in "
                             "HBFSIM_FAST_PROFILE so the PTX pass falls back)\n",
                             reason);
            }
            context->settle_refusal = reason;
            context->settle_view = {};
            return 0;
        };
        if (header.timing_model != 1) return refuse("timing_model_not_fast");
        if (context->arch_pool_table == nullptr) return refuse("no_architecture_pools");
        hbfsim::arch::ArchPoolTable table{};
        if (::cudaMemcpy(&table, context->arch_pool_table, sizeof(table),
                         cudaMemcpyDeviceToHost) != cudaSuccess) {
            return refuse("pool_table_unreadable");
        }
        std::vector<hbfsim::fast_settle::RangeSpan> spans;
        spans.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            spans.push_back({records[i].base, records[i].length, records[i].mode,
                             records[i].page_bytes, records[i].reserved1, records[i].file_offset,
                             records[i].cache_policy == HBFSIM_CACHE_POLICY_NATIVE});
        }
        std::vector<std::pair<std::uint64_t, std::uint64_t>> allocations;
        allocations.reserve(count);
        for (const auto& span : spans) {
            CUdeviceptr begin = 0;
            std::size_t bytes = 0;
            if (::cuMemGetAddressRange(&begin, &bytes, static_cast<CUdeviceptr>(span.base)) != CUDA_SUCCESS)
                bytes = 0;  // a capacity range, whose addresses no allocation holds
            allocations.emplace_back(begin, bytes);
        }
        // Registered pages in HBM take no turn of the pool either.
        context->settle_native = std::any_of(spans.begin(), spans.end(), [](const auto& s) { return s.native; });
        context->settle_ranges_partial = context->settle_native ||
                                         hbfsim::fast_settle::leaves_pages_out(spans, allocations);
        // Page indices count from the hull: a new range table ends a flash
        // configuration (its arrays are kept until the next one).
        if (context->settle_area != nullptr) {
            const std::uint64_t none = 0;
            if (::cudaMemcpy(static_cast<std::byte*>(context->settle_area) +
                                 offsetof(hbfsim::fast_settle::Area, flash),
                             &none, sizeof(none), cudaMemcpyHostToDevice) != cudaSuccess) {
                return refuse("flash_state_write");
            }
            context->flash_lead = false;
        }
        const auto plan = hbfsim::fast_settle::plan_page_states(
            spans.data(), spans.size(), table, hbfsim::fast_settle::kMaxStatePages,
            context->fast_capacity != nullptr);
        if (!plan.ok) return refuse(plan.reason);
        if (context->settle_area == nullptr) {
            void* area = nullptr;
            if (::cudaMalloc(&area, sizeof(hbfsim::fast_settle::Area)) != cudaSuccess) {
                return refuse("area_allocation");
            }
            if (::cudaMemset(area, 0, sizeof(hbfsim::fast_settle::Area)) != cudaSuccess) {
                (void)::cudaFree(area);
                return refuse("area_allocation");
            }
            context->settle_area = area;
        }
        // Re-fetch option: the page-owner array (uint32 per page) follows the
        // page states in the same allocation (fast_refetch.hpp).
        auto& storage = context->settle_storage;
        // Already rewritten modules still write owners after a range refresh.
        const bool refetch = storage.owners ||
            hbfsim::fast_refetch::enabled(std::getenv("HBFSIM_FAST_REFETCH"));
        if (!storage.fits(plan.pages, refetch)) {
            void* states = nullptr;
            auto capacity = storage.pages;
            if (plan.pages > capacity) {
                capacity = std::max(plan.pages, std::min(capacity * 2, hbfsim::fast_settle::kMaxStatePages));
            }
            if (::cudaMalloc(&states, capacity * (sizeof(hbfsim::fast_settle::PageState) +
                                                  (refetch ? sizeof(std::uint32_t) : 0))) !=
                cudaSuccess) {
                return refuse("page_state_allocation");
            }
            if (context->settle_states != nullptr) {
                context->settle_retired_states.push_back(context->settle_states);
            }
            context->settle_states = states;
            storage = {capacity, refetch};
        }
        auto* states = static_cast<std::byte*>(context->settle_states);
        if (::cudaMemset(states, 0xff, plan.pages * sizeof(hbfsim::fast_settle::PageState)) != cudaSuccess) {
            return refuse("page_state_write");
        }
        for (const auto& [first, pages] : plan.registered) {
            if (::cudaMemset(states + first * sizeof(hbfsim::fast_settle::PageState), 0,
                             pages * sizeof(hbfsim::fast_settle::PageState)) != cudaSuccess) {
                return refuse("page_state_write");
            }
        }
        const char* mode_text = std::getenv("HBFSIM_FAST_SETTLE_MODE");
        const auto mode = mode_text != nullptr && std::string_view{mode_text} == "accumulate"
                              ? hbfsim::fast_settle::Mode::Accumulate
                              : hbfsim::fast_settle::Mode::Apply;
        // SM count and per-SM thread, block and shared-memory limits, for the
        // wave count.
        hbfsim::fast_settle::DeviceLimits limits{};
        int device = -1, sms = 0, threads = 0, blocks = 0, smem = 0, reserved_smem = 0, regs = 0;
        if (::cudaGetDevice(&device) == cudaSuccess &&
            ::cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
            ::cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device) ==
                cudaSuccess &&
            ::cudaDeviceGetAttribute(&blocks, cudaDevAttrMaxBlocksPerMultiprocessor, device) ==
                cudaSuccess) {
            limits = {static_cast<std::uint32_t>(sms), static_cast<std::uint32_t>(threads),
                      static_cast<std::uint32_t>(blocks)};
            if (::cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor,
                                         device) == cudaSuccess &&
                ::cudaDeviceGetAttribute(&reserved_smem, cudaDevAttrReservedSharedMemoryPerBlock,
                                         device) == cudaSuccess) {
                limits.max_smem_per_sm = static_cast<std::uint32_t>(smem);
                limits.reserved_smem_per_block = static_cast<std::uint32_t>(reserved_smem);
            }
            if (::cudaDeviceGetAttribute(&regs, cudaDevAttrMaxRegistersPerMultiprocessor,
                                         device) == cudaSuccess) {
                limits.max_regs_per_sm = static_cast<std::uint32_t>(regs);
            }
        }
        hbfsim::fast_settle::Descriptor descriptor{};
        if (!hbfsim::fast_settle::describe(
                descriptor, plan, table, header.time_scale, header.request_timeout_ns,
                mode, context->control_generation,
                reinterpret_cast<std::uintptr_t>(context->settle_states), limits)) {
            return refuse("pool_service_invalid");
        }
        if (!context->shared_pool_path.empty() && !context->shared_link) {
            try {
                const hbfsim::shared_pool::Link link{table.pools[plan.pool].page_bytes,
                    descriptor.link_transfer_ps, descriptor.link_rtt_ns};
                auto service = std::make_unique<hbfsim::shared_pool::Service>(
                    context->shared_pool_path.c_str(), link);
                if (!service->bind(reinterpret_cast<CUdeviceptr>(context->settle_area)))
                    return refuse("shared_pool_bind");
                context->shared_link = std::move(service);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "HBFSim: HBFSIM_SHARED_POOL: %s\n", e.what());
                return refuse("shared_pool_setup");
            }
        }
        // Pool behind the HBM cache: claims use this table's cache tag array
        // (fast_settle_cache.hpp), the reference path's, kept for the context.
        descriptor.arch_table = reinterpret_cast<std::uintptr_t>(context->arch_pool_table);
        if (!update_settle_directory(context, plan, spans, table, descriptor.directory)) {
            return refuse("page_directory");
        }
        if (plan.cache) {
            const auto choice = hbfsim::fast_impl::choose_from_environment();
            if (choice.settle && !choice.cache && !context->settle_cache_note) {
                context->settle_cache_note = true;
                std::fprintf(stderr,
                             "HBFSim: FAST settle: the pool is behind the HBM cache, but the PTX pass "
                             "was not given the profile (HBFSIM_FAST_PROFILE); settle kernels built "
                             "without the cache claim trap. Name the profile.\n");
            }
        }
        // The settle wait lasts the modeled delay; a safety cap only when the
        // run sets one (hits are counted in the report's "timeouts").
        descriptor.wait_cap_ns =
            hbfsim::fast_settle::wait_cap_from(std::getenv("HBFSIM_FAST_WAIT_CAP_NS"));
        if (refetch) {
            auto* owners = states + storage.pages * sizeof(hbfsim::fast_settle::PageState);
            if (::cudaMemset(owners, 0, plan.pages * sizeof(std::uint32_t)) != cudaSuccess) {
                return refuse("page_owner_write");
            }
            descriptor.refetch_owners = reinterpret_cast<std::uintptr_t>(owners);
            hbfsim::fast_settle::RefetchTable refetch_table{};
            refetch_table.enabled = 1;
            if (const char* path = std::getenv("HBFSIM_FAST_REFETCH_TABLE"); path != nullptr && *path) {
                if (const auto error = hbfsim::fast_refetch::load_table(path, refetch_table);
                    !error.empty()) {
                    std::fprintf(stderr, "hbfsim: FAST re-fetch table %s: %s (re-fetch r = 1)\n", path,
                                 error.c_str());
                    refetch_table = {};
                    refetch_table.enabled = 1;
                }
            }
            if (::cudaMemcpy(static_cast<std::byte*>(context->settle_area) +
                                 offsetof(hbfsim::fast_settle::Area, refetch),
                             &refetch_table, sizeof(refetch_table), cudaMemcpyHostToDevice) != cudaSuccess) {
                return refuse("refetch_table_write");
            }
        }
        // Pool bandwidth by request size (profile key bandwidth_by_request_bytes;
        // count 0 when the pool has none).
        {
            hbfsim::fast_settle::RequestBandwidth request_table{};
            if (context->profile) {
                for (const auto& p : context->profile->pools) {
                    if (p.id == plan.pool &&
                        !hbfsim::fast_settle::request_bandwidth_table(
                            request_table, p.bandwidth_by_request_bytes, table.pools[plan.pool].page_bytes,
                            table.pools[plan.pool].stacks, header.time_scale)) {
                        return refuse("request_bandwidth_table");
                    }
                    if (p.id == plan.pool) {
                        request_table.every_read = p.l2_cached ? 0U : 1U;
                        for (std::size_t i = 0; i < p.repeated_read_slowdown.size() && i < 5; ++i)
                            request_table.repeat_milli[i] =
                                static_cast<std::uint32_t>(p.repeated_read_slowdown[i] * 1000.0 + 0.5);
                    }
                }
            }
            if (::cudaMemcpy(static_cast<std::byte*>(context->settle_area) +
                                 offsetof(hbfsim::fast_settle::Area, request_bandwidth),
                             &request_table, sizeof(request_table), cudaMemcpyHostToDevice) != cudaSuccess) {
                return refuse("request_bandwidth_write");
            }
            context->settle_requests = request_table;
        }
        if (descriptor.wait_cap_ns != 0) {
            static std::once_flag cap_note;
            std::call_once(cap_note, [&] {
                std::fprintf(stderr,
                             "hbfsim: FAST settle wait capped at %llu ns (HBFSIM_FAST_WAIT_CAP_NS); "
                             "longer delays are cut and counted as timeouts\n",
                             static_cast<unsigned long long>(descriptor.wait_cap_ns));
            });
        }
        if (::cudaMemcpy(context->settle_area, &descriptor, sizeof(descriptor),
                         cudaMemcpyHostToDevice) != cudaSuccess) {
            return refuse("descriptor_write");
        }
        context->settle_descriptor = descriptor;
        context->settle_cache = table.cache;
        // FAST capacity: the capacity area of this range table (0 when the
        // context maps no capacity range on the FAST path).
        if (context->fast_capacity) {
            std::vector<hbfsim::fast_capacity::Range> capacity_ranges;
            for (std::uint32_t i = 0; i < count; ++i) {
                if (records[i].mode == HBFSIM_RANGE_MODE_CAPACITY) {
                    capacity_ranges.push_back({records[i].base, records[i].length,
                                               records[i].file_offset, records[i].range_id});
                }
            }
            const auto capacity_area = context->fast_capacity->publish(
                capacity_ranges, reinterpret_cast<std::uintptr_t>(context->settle_area));
            if (!capacity_area) return refuse("capacity_area");
            const std::uint64_t word = *capacity_area;
            if (::cudaMemcpy(static_cast<std::byte*>(context->settle_area) +
                                 hbfsim::fast_capacity::kSettleAreaWord,
                             &word, sizeof(word), cudaMemcpyHostToDevice) != cudaSuccess) {
                return refuse("capacity_area_write");
            }
        }
        // The read-latency table every first touch looks up (fast_latency.hpp).
        if (const char* reason = configure_fast_latency(context, table.pools[plan.pool], plan.pool,
                                                        header.time_scale)) {
            return refuse(reason);
        }
        context->settle_refusal.clear();
        // The previous placement handle expired with its range table.
        context->settle_pages_placed = false;
        context->settle_view = {context->settle_states, plan.begin, plan.pages, plan.shift, 0};
        return reinterpret_cast<std::uintptr_t>(context->settle_area);
    } catch (...) {
        return 0;
    }
}

static_assert(sizeof(host_service::DeviceTimingState) +
                  sizeof(host_service::DeviceWaitTrack) +
                  offsetof(host_service::ControlSnapshotHead, fast_area_address) ==
              hbfsim::fast_prefilter::kStatePrefilterAddressOffset);

// The process's owner of the shared snapshot word, decided as the PTX pass
// decides (include/hbfsim/fast_impl.hpp): settle whenever the pass emits
// settle code, including the default choice for a named profile.
bool prefilter_owns_fast_area() noexcept
{
    static const bool owns = [] {
        try {
            return hbfsim::fast_impl::prefilter_owns_fast_area(
                std::getenv("HBFSIM_FAST_PREFILTER"),
                hbfsim::fast_impl::choose_from_environment());
        } catch (...) {
            return false;
        }
    }();
    return owns;
}

// Hands the bound modules the constants of the in-kernel wait
// (fast_settle::WaitView). Without a settle area the view is empty and a
// kernel built for the wait traps. A process without the launch gate binds
// its modules itself and writes the view there.
bool publish_wait_view(const hbfsim_context* context, std::uint64_t area,
                       const host_service::SharedControlHeader& header) noexcept
{
    using publish_type = int (*)(std::uint64_t, const void*, std::size_t);
    const auto publish = reinterpret_cast<publish_type>(
        ::dlsym(RTLD_DEFAULT, "hbfsim_launch_gate_publish_wait_view"));
    if (publish == nullptr || context->control_generation == 0) return true;
    hbfsim::fast_settle::WaitView view{};
    if (area != 0) {
        view = hbfsim::fast_settle::wait_view(
            context->settle_descriptor,
            {.area = area,
             .timing = reinterpret_cast<std::uintptr_t>(context->device_timing_state),
             .zero_injected = (header.reserved0 & hbfsim::control_flags::kZeroInjectedWait) != 0,
             .latency_table = context->latency_config.provider == hbfsim::fast_latency::Provider::Model,
             .cache = &context->settle_cache,
             .requests = &context->settle_requests,
             .queued = !context->flash_lead,
             .banks = context->profile && hbfsim::fast_impl::bank_queues(*context->profile),
             .shared = context->shared_link != nullptr,
             .hbm_pages = context->settle_ranges_partial || context->settle_pages_placed,
             .native = context->settle_native,
             .native_ps = context->settle_native && context->profile
                              ? hbfsim::native_stack_ps(context->profile->pools.front()) *
                                    context->settle_descriptor.time_scale
                              : 0,
             .native_shared = context->settle_native && context->profile &&
                              context->profile->pools.front().native_traffic == hbfsim::NativeTraffic::Borrow});
    }
    return publish(context->control_generation, &view, sizeof(view)) == 0;
}

bool fast_prefilter_requested() noexcept
{
    const char* value = std::getenv("HBFSIM_FAST_PREFILTER");
    return value != nullptr &&
           (std::string_view{value} == "1" || std::string_view{value} == "2");
}

// Rebuilds the FAST pre-filter for the given (stable) range table and returns
// its device address, or 0 when there is none (option off, nothing to
// pre-filter, or an allocation failure). Every cell starts unmarked, cells
// that may not be skipped are set to kCellNever.
std::uint64_t rebuild_fast_prefilter(hbfsim_context* context,
                                     host_service::ControlSnapshot* snapshot,
                                     const host_service::SharedRangeRecord* records,
                                     std::uint32_t count) noexcept
{
    namespace fp = hbfsim::fast_prefilter;
    if (!fast_prefilter_requested()) return 0;
    try {
        std::vector<fp::RangeShape> shapes;
        shapes.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            shapes.push_back({.base = records[i].base,
                              .length = records[i].length,
                              .page_bytes = records[i].page_bytes,
                              .mode = records[i].mode});
        }
        const auto plan = fp::make_plan(shapes.data(), shapes.size());
        if (!plan.enabled) return 0;
        const auto bytes = fp::kDescriptorBytes + plan.cells * sizeof(std::uint64_t);
        if (bytes > context->prefilter_bytes) {
            if (context->prefilter != nullptr) {
                // Unpublish before freeing; cudaFree waits for running work.
                const std::uint64_t none = 0;
                (void)::cudaMemcpy(&snapshot->head.fast_area_address, &none,
                                   sizeof(none), cudaMemcpyHostToDevice);
                (void)::cudaFree(context->prefilter);
                context->prefilter = nullptr;
                context->prefilter_bytes = 0;
            }
            if (::cudaMalloc(&context->prefilter, bytes) != cudaSuccess) {
                context->prefilter = nullptr;
                return 0;
            }
            context->prefilter_bytes = bytes;
        }
        auto* base = static_cast<std::byte*>(context->prefilter);
        if (::cudaMemset(base, 0, bytes) != cudaSuccess) return 0;
        constexpr std::size_t kChunk = 1U << 16;
        static const std::vector<std::uint64_t> never(kChunk, fp::kCellNever);
        for (const auto& interval : plan.never) {
            for (auto cell = interval.first; cell < interval.last;) {
                const auto n = std::min<std::uint64_t>(kChunk, interval.last - cell);
                if (::cudaMemcpy(base + fp::kDescriptorBytes + cell * sizeof(std::uint64_t),
                                 never.data(), n * sizeof(std::uint64_t),
                                 cudaMemcpyHostToDevice) != cudaSuccess) {
                    return 0;
                }
                cell += n;
            }
        }
        fp::Descriptor descriptor{};
        descriptor.magic = fp::kDescriptorMagic;
        descriptor.lo = plan.lo;
        descriptor.cells = plan.cells;
        descriptor.shift = plan.shift;
        descriptor.generation = context->control_generation;
        if (::cudaMemcpy(base, &descriptor, sizeof(descriptor),
                         cudaMemcpyHostToDevice) != cudaSuccess) {
            return 0;
        }
        return reinterpret_cast<std::uintptr_t>(context->prefilter);
    } catch (...) {
        return 0;
    }
}

// Pages claimed by kernels with the in-kernel wait, by kWaitCount*. They count
// by SM (fast_settle::Area::wait_pages) and never through DeviceTimingState or
// the pool table's counters.
using WaitCounts = std::array<std::uint64_t, hbfsim::fast_settle::kWaitCounts>;
bool wait_counts(const hbfsim_context* context, WaitCounts& counts) noexcept
{
    counts = {};
    if (context->settle_area == nullptr) return true;
    std::uint64_t claimed[hbfsim::fast_settle::kWaitSms][hbfsim::fast_settle::kWaitCounts];
    if (::cudaMemcpy(claimed, static_cast<const std::byte*>(context->settle_area) +
                                  offsetof(hbfsim::fast_settle::Area, wait_pages),
                     sizeof(claimed), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    for (const auto& sm : claimed) {
        for (std::size_t i = 0; i < counts.size(); ++i) counts[i] += sm[i];
    }
    return true;
}

void write_fast_settle_report(const hbfsim_context* context) noexcept
{
    try {
        if (context->settle_area == nullptr || context->report_dir.empty() ||
            ::cudaDeviceSynchronize() != cudaSuccess) {
            return;
        }
        hbfsim::fast_settle::Descriptor d{};
        hbfsim::fast_settle::Totals t{};
        if (::cudaMemcpy(&d, context->settle_area, sizeof(d), cudaMemcpyDeviceToHost) !=
                cudaSuccess ||
            ::cudaMemcpy(&t, static_cast<std::byte*>(context->settle_area) +
                                 offsetof(hbfsim::fast_settle::Area, totals),
                         sizeof(t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return;
        }
        WaitCounts counts{};
        if (!wait_counts(context, counts)) return;
        const auto waited = counts[hbfsim::fast_settle::kWaitCountPages];
        std::uint64_t updates = 0;
        (void)::cudaMemcpy(&updates,
                           static_cast<std::byte*>(context->settle_area) +
                               offsetof(hbfsim::fast_settle::Area, latency) +
                               offsetof(hbfsim::fast_latency::Tables, updates),
                           sizeof(updates), cudaMemcpyDeviceToHost);
        std::ofstream out(std::filesystem::path(context->report_dir) / "fast-settle-report.json");
        out << "{\n  \"schema\": \"hbfsim-fast-settle-report-v1\",\n"
            << "  \"mode\": \"" << (d.mode == 1 ? "accumulate" : "apply") << "\",\n"
            << "  \"hull_pages\": " << d.hull_pages << ",\n"
            << "  \"page_bytes\": " << (1ULL << d.page_shift) << ",\n"
            << "  \"misaligned_ranges\": " << d.misaligned_ranges << ",\n"
            << "  \"page_service_ns\": " << d.page_service_ns << ",\n"
            << "  \"stack_transfer_ns\": " << d.stack_transfer_ns << ",\n"
            << "  \"stack_transfer_ps\": " << d.stack_transfer_ps << ",\n"
            << "  \"wait_cap_ns\": " << d.wait_cap_ns << ",\n"
            << "  \"stacks\": " << d.stacks << ",\n"
            << "  \"busiest_stack_pages\": " << t.busiest_stack_pages << ",\n"
            << "  \"serial_launches\": " << t.serial_launches << ",\n"
            << "  \"sm_count\": " << d.sm_count << ",\n"
            << "  \"max_threads_per_sm\": " << d.max_threads_per_sm << ",\n"
            << "  \"max_blocks_per_sm\": " << d.max_blocks_per_sm << ",\n"
            << "  \"max_smem_per_sm\": " << d.max_smem_per_sm << ",\n"
            << "  \"reserved_smem_per_block\": " << d.reserved_smem_per_block << ",\n"
            << "  \"max_regs_per_sm\": " << d.max_regs_per_sm << ",\n"
            << "  \"launches\": " << t.launches << ",\n"
            << "  \"pages\": " << t.pages + waited << ",\n"
            << "  \"wait_pages\": " << waited << ",\n";
        if (context->settle_native) {
            const auto queued = context->profile ? hbfsim::native_stack_ps(context->profile->pools.front()) : 0;
            out << "  \"native_pages\": " << counts[hbfsim::fast_settle::kWaitCountHits] << ",\n"
                << "  \"native_stack_transfer_ps\": " << queued * d.time_scale << ",\n";
        }
        out
            << "  \"delay_ns\": " << t.delay_ns << ",\n"
            << "  \"realized_ns\": " << t.realized_ns << ",\n"
            << "  \"max_chain\": " << t.max_chain << ",\n"
            << "  \"latency_ns\": " << t.latency_ns << ",\n"
            << "  \"latency_provider\": \""
            << (context->latency_config.provider == hbfsim::fast_latency::Provider::Model ? "model"
                                                                                       : "fixed")
            << "\",\n"
            << "  \"latency_classes\": " << context->latency_config.classes << ",\n"
            << "  \"latency_class_shift\": " << context->latency_config.class_shift << ",\n"
            << "  \"latency_updates\": " << updates << ",\n"
            << "  \"timeouts\": " << t.timeouts;
        if (context->shared_link) {
            out << ",\n  \"shared_link_launches\": " << context->shared_link->launches.load()
                << ",\n  \"shared_link_queued_ns\": " << context->shared_link->queued_ns.load();
        }
        if (d.refetch_owners != 0) {
            hbfsim::fast_settle::RefetchTable rt{};
            (void)::cudaMemcpy(&rt, static_cast<std::byte*>(context->settle_area) +
                                        offsetof(hbfsim::fast_settle::Area, refetch),
                               sizeof(rt), cudaMemcpyDeviceToHost);
            out << ",\n  \"refetch\": \"measure\",\n"
                << "  \"refetch_scaled_launches\": " << rt.scaled_launches << ",\n"
                << "  \"refetch_prefiltered_launches\": " << rt.prefiltered_launches << ",\n"
                << "  \"refetch_missing\": " << hbfsim::fast_refetch::missing_json(rt);
            if (rt.missing_count != 0) {
                std::fprintf(stderr,
                             "hbfsim: %u multi-block launch signatures have no measured DRAM bytes "
                             "(re-fetch r = 1 for them); see refetch_missing in fast-settle-report.json\n",
                             rt.missing_count);
            }
        }
        out << "\n}\n";
        if (t.timeouts != 0) {
            std::fprintf(stderr,
                         "hbfsim: %llu FAST settle waits ended before their modeled delay "
                         "(wait cap %llu ns, or shutdown/fault); realized_ns < delay_ns\n",
                         static_cast<unsigned long long>(t.timeouts),
                         static_cast<unsigned long long>(d.wait_cap_ns));
        }
    } catch (...) {
    }
}

void free_fast_settle(hbfsim_context* context) noexcept
{
    stop_latency_updater(context);
    if (context->latency_stream != nullptr) {
        (void)::cudaStreamDestroy(static_cast<cudaStream_t>(context->latency_stream));
        context->latency_stream = nullptr;
    }
    context->latency_ready = false;
    for (auto* p : context->settle_retired_states) (void)::cudaFree(p);
    context->settle_retired_states.clear();
    if (context->settle_states != nullptr) (void)::cudaFree(context->settle_states);
    if (context->settle_area != nullptr) (void)::cudaFree(context->settle_area);
    if (context->settle_directory.words != nullptr) (void)::cudaFree(context->settle_directory.words);
    context->settle_directory = {};
    if (context->flash_latency != nullptr) (void)::cudaFree(context->flash_latency);
    if (context->flash_trace != nullptr) (void)::cudaFree(context->flash_trace);
    context->flash_latency = context->flash_trace = nullptr;
    context->settle_states = nullptr;
    context->shared_link.reset();
    context->settle_area = nullptr;
    context->settle_storage = {};
}

// RangeTable snapshot writer (range_table.hpp): keeps the device copy of the
// range table that the device helper reads instead of the host-mapped table
// (src/cuda_runtime/device/control_snapshot.cuh). Sequence lock: odd while
// the copy changes, even and larger once it is complete.
bool write_control_snapshot(void* opaque,
                            const host_service::SharedRangeRecord* records,
                            std::uint32_t count, bool stable) noexcept
{
    auto* context = static_cast<hbfsim_context*>(opaque);
    if (context == nullptr || context->device_timing_state == nullptr ||
        count > host_service::kRangeCapacity) {
        return false;
    }
    auto* snapshot = control_snapshot_of(context);
    auto& sequence = context->control_snapshot_sequence;
    const auto odd = (sequence & 1U) != 0 ? sequence : sequence + 1;
    if (::cudaMemcpy(&snapshot->head.sequence, &odd, sizeof(odd),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    sequence = odd;
    if (!stable) {
        return true;
    }
    if (count != 0 &&
        ::cudaMemcpy(snapshot->ranges, records,
                     sizeof(host_service::SharedRangeRecord) * count,
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    // The header's fixed fields, which the helper then reads from device
    // memory; its dynamic fields in the copy are never read.
    if (context->control_mapping == MAP_FAILED) {
        return false;
    }
    ControlView control(context->control_mapping, context->control_bytes);
    if (::cudaMemcpy(&snapshot->header, control.header(),
                     sizeof(host_service::SharedControlHeader),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    host_service::ControlSnapshotHead head{};
    head.magic = host_service::kControlSnapshotMagic;
    head.sequence = odd;
    head.control_address = reinterpret_cast<std::uintptr_t>(context->device_control);
    head.generation = context->control_generation;
    head.range_count = count;
    head.envelope_begin = count == 0 ? UINT64_MAX : records[0].base;
    head.envelope_end = 0;
    // One snapshot slot, two users: the settle area unless the pre-filter
    // is requested and the process uses the helper (the PTX pass makes the
    // same choice, src/ptxpass_hbf/plugin.cpp).
    head.fast_area_address =
        prefilter_owns_fast_area()
            ? rebuild_fast_prefilter(context, snapshot, records, count)
            : update_fast_settle(context, records, count, *control.header());
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto end = records[i].length > UINT64_MAX - records[i].base
                             ? UINT64_MAX
                             : records[i].base + records[i].length;
        head.envelope_end = end > head.envelope_end ? end : head.envelope_end;
    }
    const auto even = odd + 1;
    if (::cudaMemcpy(&snapshot->head, &head, sizeof(head),
                     cudaMemcpyHostToDevice) != cudaSuccess ||
        ::cudaMemcpy(&snapshot->head.sequence, &even, sizeof(even),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    sequence = even;
    return prefilter_owns_fast_area() ||
           publish_wait_view(context, head.fast_area_address, *control.header());
}
#endif

bool launch_gate_available(const hbfsim_context* context) noexcept
{
    return context != nullptr &&
           (context->launch_gate_api_v3 != nullptr ||
            context->launch_gate_api_v2 != nullptr);
}

int launch_gate_activate(hbfsim_context* context, std::uintptr_t owner,
                         std::uintptr_t control_alias,
                         std::uintptr_t cuda_context, int device_ordinal,
                         std::uint64_t* generation) noexcept
{
    if (context->launch_gate_api_v4 != nullptr) {
        ControlView control(context->control_mapping,context->control_bytes);
        const auto* h=control.header();
        auto caps=hbfsim::timing_future::derive_capabilities(h->timing_model,
            h->empirical_flags,h->time_scale,h->read_latency_ns,h->program_latency_ns,
            h->aggregate_bandwidth_bytes_per_s,h->request_timeout_ns);
        if (context->gpu_exclusive_producer) {
            caps.bits = 0;
        }
        return context->launch_gate_api_v4->activate_with_capabilities(
            owner,control_alias,cuda_context,device_ordinal,&caps,generation);
    }
    return context->launch_gate_api_v3 != nullptr
               ? context->launch_gate_api_v3->activate(
                     owner, control_alias, cuda_context, device_ordinal,
                     generation)
               : context->launch_gate_api_v2->activate(
                     owner, control_alias, cuda_context, device_ordinal,
                     generation);
}

int launch_gate_register(hbfsim_context* context,
                         hbfsim::LaunchGateRangePolicy policy,
                         std::uintptr_t begin, std::uintptr_t end,
                         hbfsim::LaunchGatePublishRange publish,
                         void* publish_state) noexcept
{
    const auto owner = reinterpret_cast<std::uintptr_t>(context);
    if (context->launch_gate_api_v3 != nullptr) {
        return context->launch_gate_api_v3->register_range_with_policy(
            owner, context->control_generation, begin, end, policy, publish,
            publish_state);
    }
    return context->launch_gate_api_v2->register_range(
        owner, context->control_generation, begin, end, publish,
        publish_state);
}

int launch_gate_unregister(hbfsim_context* context, std::uintptr_t begin,
                           std::uintptr_t end,
                           hbfsim::LaunchGatePublishRange publish,
                           void* publish_state) noexcept
{
    const auto owner = reinterpret_cast<std::uintptr_t>(context);
    return context->launch_gate_api_v3 != nullptr
               ? context->launch_gate_api_v3->unregister_range(
                     owner, context->control_generation, begin, end, publish,
                     publish_state)
               : context->launch_gate_api_v2->unregister_range(
                     owner, context->control_generation, begin, end, publish,
                     publish_state);
}

int launch_gate_begin_retire(hbfsim_context* context,
                             std::uintptr_t* token) noexcept
{
    const auto owner = reinterpret_cast<std::uintptr_t>(context);
    return context->launch_gate_api_v3 != nullptr
               ? context->launch_gate_api_v3->begin_retire(
                     owner, context->control_generation, token)
               : context->launch_gate_api_v2->begin_retire(
                     owner, context->control_generation, token);
}

int launch_gate_invalidate(hbfsim_context* context,
                           std::uintptr_t token) noexcept
{
    return context->launch_gate_api_v3 != nullptr
               ? context->launch_gate_api_v3->invalidate_retire(token)
               : context->launch_gate_api_v2->invalidate_retire(token);
}

int launch_gate_finish(hbfsim_context* context,
                       std::uintptr_t token) noexcept
{
    return context->launch_gate_api_v3 != nullptr
               ? context->launch_gate_api_v3->finish_retire(token)
               : context->launch_gate_api_v2->finish_retire(token);
}

void launch_gate_quarantine(hbfsim_context* context,
                            std::uintptr_t token) noexcept
{
    if (context->launch_gate_api_v3 != nullptr) {
        (void)context->launch_gate_api_v3->quarantine_retire(token);
    } else {
        (void)context->launch_gate_api_v2->quarantine_retire(token);
    }
}

// Startup readiness is distinct from per-request timeout. The MQSim engine is
// constructed before hbfsimd publishes its first heartbeat. For the shipped
// cd8p-vmem-p50 geometry (1.92 TB, 4 KiB pages) that takes about 11 s and
// 15 GB on a 64-core host, longer on a loaded one.
constexpr auto kDaemonStartupTimeout = std::chrono::seconds(60);

struct ContextAdmission {
    std::mutex mutex;
    std::condition_variable drained;
    std::size_t active_operations{0};
    bool closing{false};
    bool destroying{false};
};

std::mutex context_admissions_mutex;
std::unordered_map<hbfsim_context*, std::shared_ptr<ContextAdmission>>
    context_admissions;

bool register_context_admission(hbfsim_context* context) noexcept
{
    try {
        auto admission = std::make_shared<ContextAdmission>();
        std::lock_guard lock(context_admissions_mutex);
        return context_admissions.emplace(context, std::move(admission)).second;
    } catch (...) {
        return false;
    }
}

std::shared_ptr<ContextAdmission>
lookup_context_admission(hbfsim_context* context) noexcept
{
    std::lock_guard lock(context_admissions_mutex);
    const auto found = context_admissions.find(context);
    return found == context_admissions.end() ? nullptr : found->second;
}

class ContextOperation {
  public:
    explicit ContextOperation(hbfsim_context* context) noexcept
        : admission_(lookup_context_admission(context))
    {
        if (admission_ == nullptr) {
            return;
        }
        bool admitted = false;
        {
            std::lock_guard lock(admission_->mutex);
            if (!admission_->closing) {
                ++admission_->active_operations;
                admitted = true;
            }
        }
        if (!admitted) {
            admission_.reset();
        }
    }

    ~ContextOperation()
    {
        if (admission_ == nullptr) {
            return;
        }
        std::lock_guard lock(admission_->mutex);
        if (--admission_->active_operations == 0) {
            admission_->drained.notify_all();
        }
    }

    ContextOperation(const ContextOperation&) = delete;
    ContextOperation& operator=(const ContextOperation&) = delete;

    [[nodiscard]] explicit operator bool() const noexcept
    {
        return admission_ != nullptr;
    }

  private:
    std::shared_ptr<ContextAdmission> admission_;
};

std::shared_ptr<ContextAdmission>
close_context_admission(hbfsim_context* context) noexcept
{
    auto admission = lookup_context_admission(context);
    if (admission == nullptr) {
        return nullptr;
    }
    std::unique_lock lock(admission->mutex);
    if (admission->closing || admission->destroying) {
        return nullptr;
    }
    admission->closing = true;
    admission->destroying = true;
    admission->drained.notify_all();
    admission->drained.wait(
        lock, [&] { return admission->active_operations == 0; });
    return admission;
}

void reopen_context_admission(
    const std::shared_ptr<ContextAdmission>& admission) noexcept
{
    std::lock_guard lock(admission->mutex);
    admission->destroying = false;
    admission->closing = false;
}

void quarantine_context_admission(
    const std::shared_ptr<ContextAdmission>& admission) noexcept
{
    std::lock_guard lock(admission->mutex);
    admission->destroying = false;
}

void erase_context_admission(
    hbfsim_context* context,
    const std::shared_ptr<ContextAdmission>& admission) noexcept
{
    std::lock_guard lock(context_admissions_mutex);
    const auto found = context_admissions.find(context);
    if (found != context_admissions.end() && found->second == admission) {
        context_admissions.erase(found);
    }
}

enum class ReleaseResult { destroyed, retryable, quarantined };

// Fixed, intentionally non-owning retention roots: quarantined contexts are
// never destroyed by static C++ teardown while their worker may be blocked.
// Reserve before spawning so even startup-failure quarantine remains visible.
std::array<std::atomic<hbfsim_context*>,64> program_contexts{};
bool retain_program_context(hbfsim_context* context) noexcept
{
    for(std::size_t i=0;i<program_contexts.size();++i) {
        hbfsim_context* expected=nullptr;
        if(program_contexts[i].compare_exchange_strong(expected,context)) {
            context->capacity_registry_slot=i;return true;
        }
    }
    return false;
}

std::chrono::steady_clock::time_point program_deadline(hbfsim_context* context)
{
    const auto limit=static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()/2);
    return std::chrono::steady_clock::now()+std::chrono::nanoseconds(
        std::min(context->request_timeout_ns,limit));
}

bool lock_capacity_until(hbfsim_context* context,
    std::unique_lock<std::mutex>& lock,
    std::chrono::steady_clock::time_point deadline)
{
    if(!context->capacity_programs) {lock.lock();return true;}
    while(!lock.try_lock()) {
        if(std::chrono::steady_clock::now()>=deadline)return false;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

int process_status(hbfsim_context* context) noexcept;
std::uint64_t monotonic_ns();
RequestStatus submit_capacity_program(hbfsim_context* context,
                                      std::uint32_t range_id,
                                      std::uint64_t global_page) noexcept;

RequestStatus flush_capacity_bounded(hbfsim_context* context,
    std::optional<std::uint32_t> range,
    std::chrono::steady_clock::time_point deadline)
{
    auto* table=context->capacity_programs.get();
    if (!table || !context->capacity) return RequestStatus::IoError;
    if (table->header()->fault.load() || context->capacity_quarantined)
        return RequestStatus::IoError;
    const bool previously_closed=table->header()->admission_closed.exchange(1,
        std::memory_order_acq_rel)!=0;
    // Wait for daemon handoff preparation to leave before asking the worker
    // to enqueue explicit Programs back to that same daemon.
    while(table->header()->active_demands.load(std::memory_order_acquire)) {
        if(std::chrono::steady_clock::now()>=deadline) {
            context->capacity_quarantined=true;return RequestStatus::Timeout;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    const auto status=previously_closed ? RequestStatus::Ready : context->capacity->flush_until(
        [context](std::uint32_t range_id,std::uint64_t page) {
            return submit_capacity_program(context,range_id,page);
        },range,deadline);
    if(status!=RequestStatus::Ready) {
        context->capacity_quarantined=true;return status;
    }
    while (table->unresolved(range)) {
        table->reclaim_acked();
        if (!table->unresolved(range)) break;
        if(table->header()->fault.load() || std::chrono::steady_clock::now()>=deadline) {
            context->capacity_quarantined=true;
            return table->header()->fault.load()?RequestStatus::IoError:RequestStatus::Timeout;
        }
        if(process_status(context)!=HBFSIM_OK) {
            for(std::uint32_t i=0;i<table->capacity();++i)
                if(auto key=table->key_at(i))
                    table->mark_unknown(*key,host_service::ProgramFailure::PeerLost);
            context->capacity_quarantined=true;return RequestStatus::DaemonLost;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if(previously_closed) {
        context->capacity_quarantined=true;
        return RequestStatus::Timeout;
    }
    table->header()->admission_closed.store(0,std::memory_order_release);
    return RequestStatus::Ready;
}

int public_capacity_status(RequestStatus status) noexcept
{
    switch (status) {
    case RequestStatus::Ready:
        return HBFSIM_OK;
    case RequestStatus::CopyError:
        return HBFSIM_CUDA_ERROR;
    case RequestStatus::Timeout:
        return HBFSIM_TIMEOUT;
    case RequestStatus::Unsupported:
        return HBFSIM_UNSUPPORTED;
    case RequestStatus::DaemonLost:
        return HBFSIM_DAEMON_LOST;
    case RequestStatus::Pending:
    case RequestStatus::IoError:
    case RequestStatus::ChecksumError:
        return HBFSIM_IO_ERROR;
    }
    return HBFSIM_IO_ERROR;
}

int retirement_liveness(hbfsim_context* context) noexcept
{
    const auto status = process_status(context);
    if (status != HBFSIM_OK) {
        return status;
    }
    ControlView control(context->control_mapping, context->control_bytes);
    const auto heartbeat = host_service::atomic_load(
        control.header()->heartbeat_ns, std::memory_order_acquire);
    const auto timeout = control.header()->heartbeat_timeout_ns;
    const auto now = monotonic_ns();
    if (heartbeat == 0 || timeout == 0 || heartbeat > now ||
        now - heartbeat > timeout) {
        return HBFSIM_DAEMON_LOST;
    }
    return HBFSIM_OK;
}

bool cuda_domain_is_current(std::uintptr_t expected_context,
                            int expected_device) noexcept
{
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    CUcontext current_context = nullptr;
    CUdevice current_device = -1;
    return expected_context != 0 && expected_device >= 0 &&
           ::cuCtxGetCurrent(&current_context) == CUDA_SUCCESS &&
           reinterpret_cast<std::uintptr_t>(current_context) ==
               expected_context &&
           ::cuCtxGetDevice(&current_device) == CUDA_SUCCESS &&
           static_cast<int>(current_device) == expected_device;
#else
    (void)expected_context;
    (void)expected_device;
    return false;
#endif
}

int begin_retire_with_cuda(
    std::uintptr_t expected_context, int expected_device,
    std::uintptr_t owner, std::uint64_t generation,
    int (*begin_retire)(std::uintptr_t, std::uint64_t,
                        std::uintptr_t*) noexcept,
    std::uintptr_t* token_out) noexcept
{
    if (token_out == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    *token_out = 0;
    if (owner == 0 || generation == 0 || begin_retire == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    if (!cuda_domain_is_current(expected_context, expected_device)) {
        return HBFSIM_CUDA_ERROR;
    }
    return begin_retire(owner, generation, token_out) == 0 ? HBFSIM_OK
                                                           : HBFSIM_CUDA_ERROR;
}

int normalize_launch_gate_status(int gate_status) noexcept
{
    return gate_status == 0 ? HBFSIM_OK : HBFSIM_IO_ERROR;
}

std::uint64_t monotonic_ns()
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

std::uint64_t request_deadline_ns(std::uint64_t now,
                                  std::uint64_t timeout) noexcept
{
    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    return timeout > maximum - now ? maximum : now + timeout;
}

bool valid_options(const hbfsim_options* options,
                   hbfsim_context** out) noexcept
{
    return out != nullptr && options != nullptr &&
           options->profile_path != nullptr && options->profile_path[0] != '\0' &&
           options->report_dir != nullptr && options->report_dir[0] != '\0' &&
           options->mode <= HBFSIM_MODEL_HYBRID &&
           host_service::valid_ring_capacity(options->ring_capacity) &&
           options->request_timeout_ns != 0;
}

struct HybridQuota {
    std::uint32_t ppm{};
    std::uint32_t seed{};
};

template <class T>
bool parse_number(std::string_view text, T& value)
{
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

bool hybrid_quota(std::uint32_t mode, std::optional<HybridQuota>& quota)
{
    const auto* ratio = std::getenv("HBFSIM_COMPREHENSIVE_RATIO");
    const auto* seed = std::getenv("HBFSIM_HYBRID_SEED");
    if (!ratio) return !seed;
    double share{};
    HybridQuota q{};
    if (mode != HBFSIM_MODEL_HYBRID || !parse_number(ratio, share) ||
        !std::isfinite(share) || share < 0 || share > 1 ||
        (seed && !parse_number(seed, q.seed))) {
        return false;
    }
    q.ppm = static_cast<std::uint32_t>(std::round(share * 1'000'000));
    if ((q.ppm == 0 && share != 0) || (q.ppm == 1'000'000 && share != 1))
        return false;
    quota = q;
    return true;
}

struct UcieLaunchOptions {
    std::string top_profile;
    std::string worker;
    std::string placement_manifest;
    std::string wait_mode;
};

// HBFSIM_HBF_WAIT_MODE selects the matched zero-delay control of the
// GPU-local FAST path: "nominal" (default) waits until each modeled target,
// "zero_injected" runs the same timing path and skips only the wait. Returns
// nullopt for an unknown value.
std::optional<bool> configured_hbf_zero_injected_wait()
{
    const auto* mode = std::getenv("HBFSIM_HBF_WAIT_MODE");
    if (mode == nullptr || std::string_view(mode) == "nominal") {
        return false;
    }
    if (std::string_view(mode) == "zero_injected") {
        return true;
    }
    return std::nullopt;
}

std::optional<UcieLaunchOptions> configured_ucie_launch_options()
{
    const auto* top = std::getenv("HBFSIM_UCIE_TOP_PROFILE");
    const auto* worker = std::getenv("HBFSIM_UCIE_WORKER");
    const auto* placement = std::getenv("HBFSIM_UCIE_PLACEMENT_MANIFEST");
    const auto* wait = std::getenv("HBFSIM_UCIE_WAIT_MODE");
    if (top == nullptr && worker == nullptr && placement == nullptr &&
        wait == nullptr) {
        return std::nullopt;
    }
    if (top == nullptr || worker == nullptr || placement == nullptr ||
        wait == nullptr ||
        (std::string_view(wait) != "nominal" &&
         std::string_view(wait) != "zero" &&
         std::string_view(wait) != "zero_injected")) {
        throw std::invalid_argument("incomplete UCIe backend configuration");
    }
    const auto valid_file = [](const char* path) {
        return path[0] != '\0' && std::filesystem::path(path).is_absolute() &&
               std::filesystem::is_regular_file(path);
    };
    if (!valid_file(top) || !valid_file(worker) ||
        !valid_file(placement) || ::access(worker, X_OK) != 0) {
        throw std::invalid_argument("invalid UCIe backend input path");
    }
    return UcieLaunchOptions{top, worker, placement,
                             std::string_view(wait) == "zero_injected"
                                 ? "zero" : wait};
}

int create_memfd()
{
#if defined(SYS_memfd_create)
    return static_cast<int>(
        ::syscall(SYS_memfd_create, "hbfsim-control",
                  MFD_CLOEXEC | MFD_ALLOW_SEALING));
#else
    errno = ENOSYS;
    return -1;
#endif
}

std::string resolve_executable(const char* requested)
{
    if (requested == nullptr || requested[0] == '\0') {
        return {};
    }
    const std::string name(requested);
    if (name.find('/') != std::string::npos) {
        std::error_code error;
        const auto absolute = std::filesystem::absolute(name, error);
        if (!error && ::access(absolute.c_str(), X_OK) == 0) {
            return absolute.string();
        }
        return {};
    }
    const char* path_value = std::getenv("PATH");
    if (path_value == nullptr) {
        return {};
    }
    std::string_view path(path_value);
    while (!path.empty()) {
        const auto separator = path.find(':');
        const auto directory = path.substr(0, separator);
        const auto candidate =
            std::filesystem::path(directory.empty() ? "." : directory) / name;
        if (::access(candidate.c_str(), X_OK) == 0) {
            std::error_code error;
            const auto absolute = std::filesystem::absolute(candidate, error);
            return error ? candidate.string() : absolute.string();
        }
        if (separator == std::string_view::npos) {
            break;
        }
        path.remove_prefix(separator + 1);
    }
    return {};
}

void reap_or_terminate(hbfsim_context* context) noexcept
{
    if (context == nullptr || context->daemon_pid <= 0) {
        return;
    }
    int status = 0;
    // Reserve time inside the five-second signaling schedule for TERM and
    // KILL. A final blocking wait reaps every normally schedulable child;
    // kernel-uninterruptible sleep can extend destruction beyond that bound.
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(4'600);
    for (;;) {
        const auto result = ::waitpid(context->daemon_pid, &status, WNOHANG);
        if (result == context->daemon_pid || (result < 0 && errno == ECHILD)) {
            context->daemon_pid = -1;
            return;
        }
        if (result < 0 && errno != EINTR) {
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    (void)::kill(context->daemon_pid, SIGTERM);
    const auto term_deadline = std::chrono::steady_clock::now() +
                               std::chrono::milliseconds(100);
    while (std::chrono::steady_clock::now() < term_deadline) {
        const auto result = ::waitpid(context->daemon_pid, &status, WNOHANG);
        if (result == context->daemon_pid || (result < 0 && errno == ECHILD)) {
            context->daemon_pid = -1;
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    (void)::kill(context->daemon_pid, SIGKILL);
    while (::waitpid(context->daemon_pid, &status, 0) < 0 && errno == EINTR) {
    }
    context->daemon_pid = -1;
}


#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
// Best-effort per-pool counter report written when a context with
// architecture pools is released (docs/reference/arch-pools.md). Counter
// semantics are those of hbfsim::arch::PoolCounters.
void write_arch_pool_report(const hbfsim_context* context) noexcept
{
    try {
        hbfsim::arch::ArchPoolTable table{};
        if (context->arch_pool_table == nullptr || context->report_dir.empty() ||
            ::cudaDeviceSynchronize() != cudaSuccess ||
            ::cudaMemcpy(&table, context->arch_pool_table, sizeof(table),
                         cudaMemcpyDeviceToHost) != cudaSuccess) {
            return;
        }
        // Pages that kernels with the in-kernel wait looked up in the HBM cache.
        if (const auto& d = context->settle_descriptor;
            (d.cache & hbfsim::fast_settle::kDescriptorCacheOn) != 0) {
            namespace fs = hbfsim::fast_settle;
            WaitCounts counts{};
            if (!wait_counts(context, counts)) return;
            struct {
                void add64(std::uint64_t* p, std::uint64_t v) const { *p += v; }
            } plain;
            const auto pool = fs::descriptor_cache_pool(d.cache);
            fs::account_cache_misses(plain, table, pool, counts[fs::kWaitCountPages]);
            table.counters[pool].cache_hits += counts[fs::kWaitCountHits];
            table.counters[pool].cache_inflight_hits += counts[fs::kWaitCountInflight];
            table.counters[pool].cache_evictions += counts[fs::kWaitCountEvictions];
        }
        std::ofstream out(std::filesystem::path(context->report_dir) /
                          "arch-pool-report.json");
        const auto modeled_cache_bytes =
            static_cast<std::uint64_t>(table.cache.sets) * table.cache.ways *
            table.cache.page_bytes;
        out << "{\n  \"schema\": \"hbfsim-arch-pool-report-v1\",\n"
            << "  \"time_scale\": "
            << (context->profile ? context->profile->time_scale : 0) << ",\n"
            << "  \"default_pool\": " << table.default_pool << ",\n"
            << "  \"cache\": {\"enabled\": "
            << ((table.flags & hbfsim::arch::kTableCacheEnabled) ? "true" : "false")
            << ", \"sets\": " << table.cache.sets << ", \"ways\": "
            << table.cache.ways << ", \"policy\": " << table.cache.policy
            << ", \"page_bytes\": " << table.cache.page_bytes
            << ", \"modeled_bytes\": " << modeled_cache_bytes << "},\n"
            << "  \"charge_filter\": {\"enabled\": "
            << ((table.flags & hbfsim::arch::kTableFilterEnabled) ? "true" : "false")
            << ", \"sets\": " << table.filter.sets << ", \"ways\": "
            << table.filter.ways << "},\n  \"pools\": [";
        bool first = true;
        for (std::uint32_t id = 0; id < hbfsim::arch::kMaxPools; ++id) {
            const auto& p = table.pools[id];
            if ((p.flags & hbfsim::arch::kPoolPresent) == 0) {
                continue;
            }
            const auto& c = table.counters[id];
            out << (first ? "\n" : ",\n") << "    {\"id\": " << id
                << ", \"kind\": " << p.kind << ", \"flags\": " << p.flags
                << ", \"requests\": " << c.requests
                << ", \"demand_requests\": " << c.demand_requests
                << ", \"prefetch_requests\": " << c.prefetch_requests
                << ", \"bytes\": " << c.bytes
                << ", \"service_ns\": " << c.service_ns
                << ", \"link_bytes\": " << c.link_bytes
                << ", \"shared_native_bytes\": " << c.shared_native_bytes
                << ", \"cache_hits\": " << c.cache_hits
                << ", \"cache_inflight_hits\": " << c.cache_inflight_hits
                << ", \"cache_misses\": " << c.cache_misses
                << ", \"cache_evictions\": " << c.cache_evictions
                << ", \"filter_repeats\": " << c.filter_repeats
                << ", \"prefetch_already_present\": "
                << c.prefetch_already_present << "}";
            first = false;
        }
        out << "\n  ]\n}\n";
    } catch (...) {
    }
}
#endif

ReleaseResult release_context(hbfsim_context* context,
                              bool request_shutdown) noexcept
{
    if (context == nullptr) {
        return ReleaseResult::destroyed;
    }
    std::uintptr_t retire_token = 0;
    bool program_flushed=false;
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    if (context->timing_owner_active) {
        if (!launch_gate_available(context)) {
            return ReleaseResult::quarantined;
        }
        if (!cuda_domain_is_current(context->cuda_context,
                                    context->device_ordinal)) {
            // Fail closed: retaining the mapping and daemon is safer than
            // invalidating a control alias that an in-flight launch may use.
            return ReleaseResult::retryable;
        }
        const auto initial_liveness =
            context->daemon_ready ? retirement_liveness(context) : HBFSIM_OK;
        if (launch_gate_begin_retire(context, &retire_token) != 0) {
            return ReleaseResult::quarantined;
        }
        const auto quarantine = [&]() noexcept {
            launch_gate_quarantine(context, retire_token);
            retire_token = 0;
        };
        if (initial_liveness != HBFSIM_OK) {
            quarantine();
            return ReleaseResult::quarantined;
        }
        if (context->after_begin_retire != nullptr) {
            context->after_begin_retire(context->after_begin_retire_state);
        }
        if ((context->daemon_ready &&
             retirement_liveness(context) != HBFSIM_OK) ||
            !cuda_domain_is_current(context->cuda_context,
                                    context->device_ordinal)) {
            quarantine();
            return ReleaseResult::quarantined;
        }
        if (::cudaDeviceSynchronize() != cudaSuccess) {
            quarantine();
            return ReleaseResult::quarantined;
        }
        if(context->capacity_programs && context->capacity) {
            auto deadline=context->capacity_close_deadline;
            if(deadline==std::chrono::steady_clock::time_point{})deadline=program_deadline(context);
            if(flush_capacity_bounded(context,{},deadline)!=RequestStatus::Ready) {
                quarantine();return ReleaseResult::quarantined;
            }
            program_flushed=true;
        }
        if (!context->capacity_programs && context->capacity &&
            context->capacity->flush(
                [context](std::uint32_t range_id,
                          std::uint64_t global_page) {
                    return submit_capacity_program(context, range_id,
                                                   global_page);
                }) != RequestStatus::Ready) {
            quarantine();
            return ReleaseResult::quarantined;
        }
        if (launch_gate_invalidate(context, retire_token) != 0) {
            quarantine();
            return ReleaseResult::quarantined;
        }
        ControlView control(context->control_mapping, context->control_bytes);
        control.header()->control_generation = 0;
    }
#endif
    if(context->capacity_programs && context->capacity) {
        auto deadline=context->capacity_close_deadline;
        if(deadline==std::chrono::steady_clock::time_point{})deadline=program_deadline(context);
        if((!program_flushed && flush_capacity_bounded(context,{},deadline)!=RequestStatus::Ready) ||
            context->capacity->stop_until(deadline)!=RequestStatus::Ready) {
            context->capacity_quarantined=true;
            // Retained admission owns live worker/table/CUDA resources.
            return ReleaseResult::quarantined;
        }
    }
    // The FAST capacity thread resolves through the capacity runtime: stop
    // it first, after taking its veto out of the runtime's cache.
    context->fast_capacity_veto.reset();
    context->fast_capacity.reset();
    if (context->capacity) {
        if(!context->capacity_programs)context->capacity->stop();
        for (auto& mapping : context->capacity_mappings) {
            if (mapping) {
                if (!mapping->logical_range.release()) {
                    if (retire_token != 0) {
                        launch_gate_quarantine(context, retire_token);
                        retire_token = 0;
                    }
                    return ReleaseResult::quarantined;
                }
            }
            if (mapping && mapping->active) {
                if (context->capacity->router().deactivate(
                        mapping->range_id) != RequestStatus::Ready) {
                    if (retire_token != 0) {
                        launch_gate_quarantine(context, retire_token);
                        retire_token = 0;
                    }
                    return ReleaseResult::quarantined;
                }
                mapping->active = false;
            }
            mapping.reset();
        }
        if (!context->capacity->release_cuda_resources()) {
            if (retire_token != 0) {
                launch_gate_quarantine(context, retire_token);
                retire_token = 0;
            }
            return ReleaseResult::quarantined;
        }
        context->capacity.reset();
    }
    if (request_shutdown && context->control_mapping != MAP_FAILED) {
        ControlView control(context->control_mapping, context->control_bytes);
        if (control.valid()) {
            host_service::atomic_store(control.header()->shutdown, 1,
                                       std::memory_order_release);
        }
    }
    if(context->capacity_programs && context->daemon_pid>0) {
        auto deadline=context->capacity_close_deadline;
        if(deadline==std::chrono::steady_clock::time_point{})deadline=program_deadline(context);
        bool reaped=false;
        const auto term_at=std::chrono::steady_clock::now()+
            (deadline-std::chrono::steady_clock::now())/2;
        bool term_sent=false;
        while(std::chrono::steady_clock::now()<deadline) {
            int status=0;
            const auto result=::waitpid(context->daemon_pid,&status,WNOHANG);
            if(result==context->daemon_pid || (result<0 && errno==ECHILD)) {
                reaped=true;context->daemon_pid=-1;break;
            }
            if(!term_sent && std::chrono::steady_clock::now()>=term_at) {
                (void)::kill(context->daemon_pid,SIGTERM);term_sent=true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if(!reaped) {
            (void)::kill(context->daemon_pid,SIGKILL);
            int status=0;
            const auto result=::waitpid(context->daemon_pid,&status,WNOHANG);
            if(result!=context->daemon_pid && !(result<0 && errno==ECHILD)) {
                context->capacity_quarantined=true;return ReleaseResult::quarantined;
            }
            context->daemon_pid=-1;
        }
    } else reap_or_terminate(context);
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    if (context->arch_pool_table != nullptr) {
        if (!cuda_domain_is_current(context->cuda_context,
                                    context->device_ordinal)) {
            if (retire_token != 0) {
                launch_gate_quarantine(context, retire_token);
            }
            return ReleaseResult::quarantined;
        }
        if (context->daemon_ready) {
            write_arch_pool_report(context);
        }
        if (::cudaFree(context->arch_pool_table) != cudaSuccess) {
            if (retire_token != 0) {
                launch_gate_quarantine(context, retire_token);
            }
            return ReleaseResult::quarantined;
        }
        context->arch_pool_table = nullptr;
        context->arch_pool_allocation_bytes = 0;
        if (context->control_mapping != MAP_FAILED) {
            ControlView control(context->control_mapping,
                                context->control_bytes);
            control.header()->reserved_device_state
                [hbfsim::arch::kHeaderTableAddressSlot] = 0;
            control.header()->reserved_device_state
                [hbfsim::arch::kHeaderTableBytesSlot] = 0;
        }
    }
    if (context->settle_area != nullptr || context->settle_states != nullptr) {
        if (context->daemon_ready) {
            write_fast_settle_report(context);
        }
        free_fast_settle(context);
    }
    if (context->device_timing_state != nullptr) {
        if (context->ranges) {
            (void)context->ranges->set_snapshot_writer(nullptr, nullptr);
        }
        if (context->prefilter != nullptr &&
            cuda_domain_is_current(context->cuda_context, context->device_ordinal) &&
            ::cudaFree(context->prefilter) == cudaSuccess) {
            context->prefilter = nullptr;
            context->prefilter_bytes = 0;
        }
        if (!cuda_domain_is_current(context->cuda_context,
                                    context->device_ordinal) ||
            ::cudaFree(context->device_timing_state) != cudaSuccess) {
            context->device_state_poisoned = true;
            if (retire_token != 0) {
                launch_gate_quarantine(context, retire_token);
            }
            return ReleaseResult::quarantined;
        }
        context->device_timing_state = nullptr;
        if (context->launch_pages != nullptr) (void)::cudaFree(context->launch_pages);
        context->launch_pages = nullptr;
        context->device_state_poisoned = false;
        if (context->control_mapping != MAP_FAILED) {
            ControlView control(context->control_mapping,
                                context->control_bytes);
            control.header()->device_state_address = 0;
            control.header()->device_state_bytes = 0;
            control.header()->device_state_generation = 0;
        }
    }
    if (context->cuda_registered) {
        if (::cudaHostUnregister(context->control_mapping) != cudaSuccess) {
            if (retire_token != 0) {
                launch_gate_quarantine(context, retire_token);
            }
            return ReleaseResult::quarantined;
        }
        context->cuda_registered = false;
        if (context->timing_owner_active) {
            if (launch_gate_finish(context, retire_token) != 0) {
                launch_gate_quarantine(context, retire_token);
                return ReleaseResult::quarantined;
            }
            retire_token = 0;
            context->timing_owner_active = false;
            context->control_generation = 0;
        }
    }
#endif
    if (context->control_mapping != MAP_FAILED) {
        (void)::munmap(context->control_mapping, context->control_bytes);
        context->control_mapping = MAP_FAILED;
    }
    if (context->control_fd >= 0) {
        (void)::close(context->control_fd);
        context->control_fd = -1;
    }
    context->capacity_programs.reset();
    if(context->capacity_program_mapping!=MAP_FAILED) {
        ::munmap(context->capacity_program_mapping,context->capacity_program_bytes);
        context->capacity_program_mapping=MAP_FAILED;
    }
    if(context->capacity_program_fd>=0) {
        ::close(context->capacity_program_fd);context->capacity_program_fd=-1;
    }
    if(context->capacity_registry_slot<program_contexts.size())
        program_contexts[context->capacity_registry_slot].store(nullptr);
    delete context;
    return ReleaseResult::destroyed;
}

int process_status(hbfsim_context* context) noexcept
{
    if (context == nullptr || context->control_mapping == MAP_FAILED) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    if(context->capacity_programs && (context->capacity_quarantined.load() ||
        context->capacity_programs->header()->fault.load()))return HBFSIM_IO_ERROR;
    std::lock_guard lock(context->process_mutex);
    ControlView control(context->control_mapping, context->control_bytes);
    const auto fault = host_service::atomic_load(control.header()->fault,
                                                  std::memory_order_acquire);
    if (fault != 0) {
        return static_cast<int>(fault);
    }
    if (context->daemon_pid <= 0) {
        return HBFSIM_DAEMON_LOST;
    }
    int status = 0;
    const auto result = ::waitpid(context->daemon_pid, &status, WNOHANG);
    if (result == context->daemon_pid || (result < 0 && errno == ECHILD)) {
        context->daemon_pid = -1;
        host_service::atomic_store(control.header()->fault,
                                   HBFSIM_DAEMON_LOST,
                                   std::memory_order_release);
        return HBFSIM_DAEMON_LOST;
    }
    if (result < 0 && errno != EINTR) {
        return HBFSIM_IO_ERROR;
    }
    return HBFSIM_OK;
}

int wait_for_heartbeat(hbfsim_context* context,
                       std::chrono::milliseconds timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    ControlView control(context->control_mapping, context->control_bytes);
    while (std::chrono::steady_clock::now() < deadline) {
        const auto status = process_status(context);
        if (status != HBFSIM_OK) {
            return status;
        }
        if (host_service::atomic_load(control.header()->heartbeat_ns,
                                      std::memory_order_acquire) != 0) {
            return HBFSIM_OK;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return HBFSIM_TIMEOUT;
}

bool daemon_environment_variable_is_instrumentation(
    std::string_view entry) noexcept
{
    const auto separator = entry.find('=');
    const auto name = entry.substr(0, separator);
    return name == "LD_PRELOAD" || name == "LD_AUDIT" ||
           name == "HBFSIM_GATE" || name == "HBFSIM_PASS" ||
           name.starts_with("BPFTIME_") ||
           name.starts_with("HBFSIM_BPFTIME_") ||
           name.starts_with("HBFSIM_COVERAGE_") ||
           name.starts_with("HBFSIM_PASS_") ||
           name.starts_with("PTX_PASS_") ||
           name.starts_with("PTX_COMPILER_") ||
           name.starts_with("DEFAULT_PTX_");
}

int spawn_daemon(hbfsim_context* context, const hbfsim_options* options,
                 const std::string& executable,
                 const std::optional<UcieLaunchOptions>& ucie,
                 BeforeForkHook before_fork,
                 void* hook_state)
{
    const auto descriptor_flags = ::fcntl(context->control_fd, F_GETFD);
    if (descriptor_flags < 0 || (descriptor_flags & FD_CLOEXEC) == 0) {
        return HBFSIM_IO_ERROR;
    }
    const std::string fd_text = std::to_string(context->control_fd);
    const std::string program_fd_text=std::to_string(context->capacity_program_fd);
    std::vector<char*> arguments{
        const_cast<char*>(executable.c_str()),
        const_cast<char*>("--profile"),
        const_cast<char*>(options->profile_path),
        const_cast<char*>("--control-fd"),
        const_cast<char*>(fd_text.c_str()),
        const_cast<char*>("--report-dir"),
        const_cast<char*>(options->report_dir),
    };
    if(context->capacity_programs) {
        const auto flags=::fcntl(context->capacity_program_fd,F_GETFD);
        if(flags<0 || !(flags&FD_CLOEXEC))return HBFSIM_IO_ERROR;
        arguments.insert(arguments.end(),{
            const_cast<char*>("--capacity-program-fd"),
            const_cast<char*>(program_fd_text.c_str())});
    }
    if (ucie) {
        arguments.insert(arguments.end(), {
            const_cast<char*>("--backend"), const_cast<char*>("ucie"),
            const_cast<char*>("--ucie-top-profile"),
            const_cast<char*>(ucie->top_profile.c_str()),
            const_cast<char*>("--ucie-worker"),
            const_cast<char*>(ucie->worker.c_str()),
            const_cast<char*>("--ucie-placement-manifest"),
            const_cast<char*>(ucie->placement_manifest.c_str()),
            const_cast<char*>("--ucie-wait-mode"),
            const_cast<char*>(ucie->wait_mode.c_str()),
        });
    }
    arguments.push_back(nullptr);
    std::vector<std::string> environment_storage;
    for (char** item = environ; item != nullptr && *item != nullptr; ++item) {
        if (!daemon_environment_variable_is_instrumentation(*item)) {
            environment_storage.emplace_back(*item);
        }
    }
    std::vector<char*> environment;
    environment.reserve(environment_storage.size() + 1);
    for (auto& item : environment_storage) {
        environment.push_back(item.data());
    }
    environment.push_back(nullptr);
    auto* const executable_path = executable.c_str();
    auto* const argument_data = arguments.data();
    auto* const environment_data = environment.data();
    const auto control_fd = context->control_fd;
    const auto program_fd=context->capacity_program_fd;
    if (before_fork != nullptr) {
        before_fork(control_fd, hook_state);
    }
    const auto expected_parent = ::getpid();
    // The child only makes system calls until it runs the service. vfork()
    // leaves this process's page tables alone; after fork() every page the
    // application writes again faults once, which costs a model server with
    // gigabytes of touched memory milliseconds in its next requests.
    const auto child = ::vfork();
    if (child == 0) {
        if (::syscall(SYS_prctl, PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0) != 0 ||
            ::getppid() != expected_parent) {
            ::_exit(125);
        }
        if(program_fd>=0) {
            // Two preselected descriptors; no allocation/locks after fork.
            const auto lower=std::min(control_fd,program_fd);
            const auto upper=std::max(control_fd,program_fd);
#if defined(SYS_close_range)
            bool closed=true;
            if(lower>3)closed=::syscall(SYS_close_range,3U,
                    static_cast<unsigned>(lower-1),0U)==0;
            const auto middle=std::max(3,lower+1);
            if(upper>middle)closed=(::syscall(SYS_close_range,
                    static_cast<unsigned>(middle),static_cast<unsigned>(upper-1),0U)==0)&&closed;
            closed=(::syscall(SYS_close_range,static_cast<unsigned>(std::max(3,upper+1)),
                    std::numeric_limits<unsigned>::max(),0U)==0)&&closed;
#else
            bool closed=false;
#endif
            if(!closed) {
                struct rlimit limit{};
                std::uint64_t maximum=65536;
#if defined(SYS_getrlimit)
                if(::syscall(SYS_getrlimit,RLIMIT_NOFILE,&limit)==0)
                    maximum=limit.rlim_cur==RLIM_INFINITY?1048576:limit.rlim_cur;
#endif
                for(int fd=3;static_cast<std::uint64_t>(fd)<maximum;++fd)
                    if(fd!=control_fd && fd!=program_fd)(void)::close(fd);
            }
            const auto flags=::fcntl(program_fd,F_GETFD);
            if(flags<0 || !(flags&FD_CLOEXEC) ||
                ::fcntl(program_fd,F_SETFD,flags&~FD_CLOEXEC))::_exit(126);
        } else close_inherited_fds_for_test(control_fd, false);
        const auto child_descriptor_flags = ::fcntl(control_fd, F_GETFD);
        if (child_descriptor_flags < 0 ||
            ::fcntl(control_fd, F_SETFD,
                    child_descriptor_flags & ~FD_CLOEXEC) != 0) {
            ::_exit(126);
        }
        ::execve(executable_path, argument_data, environment_data);
        ::_exit(127);
    }
    if (child < 0) {
        return HBFSIM_IO_ERROR;
    }
    context->daemon_pid = child;
    return HBFSIM_OK;
}

int create_context(const hbfsim_options* options, const char* daemon_path,
                   bool register_with_cuda, BeforeForkHook before_fork,
                   void* hook_state, hbfsim_context** out)
{
    if (out != nullptr) {
        *out = nullptr;
    }
    if (!valid_options(options, out)) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    std::optional<HybridQuota> quota;
    if (!hybrid_quota(options->mode, quota)) return HBFSIM_INVALID_ARGUMENT;
    std::optional<UcieLaunchOptions> ucie;
    try {
        ucie = configured_ucie_launch_options();
    } catch (const std::exception&) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    if (ucie && options->mode != HBFSIM_MODEL_REFERENCE &&
        options->mode != HBFSIM_MODEL_HYBRID) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    // The zero-injected FAST control waits nowhere; the reference and hybrid
    // paths (and the UCIe backend, which has its own wait mode) wait in the
    // host service, so the control is rejected there.
    const auto hbf_zero_wait = configured_hbf_zero_injected_wait();
    if (!hbf_zero_wait ||
        (*hbf_zero_wait && (ucie || options->mode != HBFSIM_MODEL_FAST))) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    hbfsim::Profile profile;
    bool shared_hbf_pool = false;
    try {
        profile = hbfsim::load_profile(options->profile_path, &shared_hbf_pool);
    } catch (const hbfsim::ProfileError&) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    // Architecture pools exist only on the GPU-local FAST path; the reference
    // and hybrid paths time requests in the host MQSim service, which knows
    // one device only.
    if (!profile.pools.empty() && options->mode != HBFSIM_MODEL_FAST) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    const auto* shared = std::getenv("HBFSIM_SHARED_POOL");
    if (shared_hbf_pool) {
        if (!shared || shared[0] != '/' || !register_with_cuda ||
            hbfsim::fast_impl::profile_refusal(profile) || !profile.pools.front().link ||
            !hbfsim::fast_impl::choose_from_environment().settle) {
            std::fprintf(stderr, "HBFSim: a5-hbf-pool requires FAST settle and an absolute HBFSIM_SHARED_POOL path\n");
            return HBFSIM_INVALID_ARGUMENT;
        }
    } else if (shared && *shared) {
        std::fprintf(stderr, "HBFSim: HBFSIM_SHARED_POOL requires a5-hbf-pool\n");
        return HBFSIM_INVALID_ARGUMENT;
    }
    const auto executable = resolve_executable(daemon_path);
    if (executable.empty()) {
        return HBFSIM_IO_ERROR;
    }
    std::error_code filesystem_error;
    std::filesystem::create_directories(options->report_dir, filesystem_error);
    if (filesystem_error) {
        return HBFSIM_IO_ERROR;
    }

    auto context = std::unique_ptr<hbfsim_context>(
        new (std::nothrow) hbfsim_context{});
    if (!context) {
        return HBFSIM_IO_ERROR;
    }
    context->request_timeout_ns = options->request_timeout_ns;
    context->report_dir = options->report_dir;
    context->profile = std::unique_ptr<Profile>(
        new (std::nothrow) Profile(profile));
    if (!context->profile) {
        release_context(context.release(), false);
        return HBFSIM_IO_ERROR;
    }
    context->control_bytes =
        host_service::control_region_bytes(options->ring_capacity);
    context->control_fd = create_memfd();
    if (context->control_fd < 0 ||
        ::ftruncate(context->control_fd,
                    static_cast<off_t>(context->control_bytes)) != 0) {
        release_context(context.release(), false);
        return HBFSIM_IO_ERROR;
    }
    constexpr int required_seals =
        F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;
    if (::fcntl(context->control_fd, F_ADD_SEALS, required_seals) != 0) {
        release_context(context.release(), false);
        return HBFSIM_IO_ERROR;
    }
    context->control_mapping =
        ::mmap(nullptr, context->control_bytes, PROT_READ | PROT_WRITE,
               MAP_SHARED, context->control_fd, 0);
    if (context->control_mapping == MAP_FAILED) {
        release_context(context.release(), false);
        return HBFSIM_IO_ERROR;
    }
    ControlView control(context->control_mapping, context->control_bytes);
    if (!control.initialize(options->ring_capacity)) {
        release_context(context.release(), false);
        return HBFSIM_IO_ERROR;
    }
    if (const auto* enabled=std::getenv("HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS");
        enabled && std::string_view(enabled)!="0") {
        if(std::string_view(enabled)!="1" || !options->request_timeout_ns || ucie) {
            release_context(context.release(),false);return HBFSIM_INVALID_ARGUMENT;
        }
        if(!retain_program_context(context.get())) {
            release_context(context.release(),false);return HBFSIM_IO_ERROR;
        }
        using Table=host_service::CapacityProgramObligationTable;
        context->capacity_program_bytes=Table::region_bytes(control.header()->page_capacity);
        context->capacity_program_fd=create_memfd();
        if(context->capacity_program_fd<0 || !context->capacity_program_bytes ||
            ::ftruncate(context->capacity_program_fd,static_cast<off_t>(context->capacity_program_bytes)) ||
            ::fcntl(context->capacity_program_fd,F_ADD_SEALS,required_seals)) {
            release_context(context.release(),false);return HBFSIM_IO_ERROR;
        }
        context->capacity_program_mapping=::mmap(nullptr,context->capacity_program_bytes,
            PROT_READ|PROT_WRITE,MAP_SHARED,context->capacity_program_fd,0);
        if(context->capacity_program_mapping==MAP_FAILED) {
            release_context(context.release(),false);return HBFSIM_IO_ERROR;
        }
        try {
            context->capacity_programs=std::make_unique<Table>(
                context->capacity_program_mapping,context->capacity_program_bytes);
        } catch(...) {release_context(context.release(),false);return HBFSIM_IO_ERROR;}
        // Per-context nonpersistent session identity, never a host/GPU gate.
        std::uint64_t session=0;
        if(::getrandom(&session,sizeof(session),GRND_NONBLOCK)!=static_cast<ssize_t>(sizeof(session)) ||
            !session || !context->capacity_programs->initialize(control.header()->page_capacity,session)) {
            release_context(context.release(),false);return HBFSIM_IO_ERROR;
        }
    }
    if ((ucie && ucie->wait_mode == "zero") || *hbf_zero_wait) {
        hbfsim::host_service::atomic_store(
            control.header()->reserved0,
            hbfsim::host_service::kControlZeroInjectedWait,
            std::memory_order_relaxed);
    }
    control.header()->request_timeout_ns = options->request_timeout_ns;
    control.header()->heartbeat_timeout_ns =
        std::max<std::uint64_t>(options->request_timeout_ns, 50'000'000);
    control.header()->time_scale = profile.time_scale;
    control.header()->read_latency_ns = profile.read_latency_ns;
    control.header()->program_latency_ns = profile.program_latency_ns;
    control.header()->aggregate_bandwidth_bytes_per_s =
        profile.aggregate_bandwidth_bytes_per_s;
    control.header()->reference_warmup_requests =
        profile.reference_warmup_requests;
    control.header()->timing_model = options->mode;
    control.header()->empirical_burst_state = 0;
    std::fill(std::begin(control.header()->empirical_cumulative_ns),
              std::end(control.header()->empirical_cumulative_ns), 0);
    std::fill(std::begin(control.header()->empirical_breakpoint_pages),
              std::end(control.header()->empirical_breakpoint_pages), 0);
    control.header()->empirical_point_count = 0;
    control.header()->empirical_flags = 0;
    if (profile.empirical_vmem) {
        control.header()->empirical_flags = 1;
        control.header()->empirical_point_count =
            static_cast<std::uint32_t>(
                profile.empirical_vmem->read_curve.size());
        for (std::size_t index = 0;
             index < profile.empirical_vmem->read_curve.size(); ++index) {
            control.header()->empirical_breakpoint_pages[index] =
                profile.empirical_vmem->read_curve[index].pages;
            control.header()->empirical_cumulative_ns[index] =
                profile.empirical_vmem->read_curve[index].cumulative_ns;
        }
    }
    control.header()->reference_sample_threshold =
        profile.reference_sample_rate >= 1.0
            ? std::numeric_limits<std::uint64_t>::max()
            : static_cast<std::uint64_t>(
                  profile.reference_sample_rate *
                  static_cast<long double>(
                      std::numeric_limits<std::uint64_t>::max()));
    if (quota) {
        control.header()->reference_sample_threshold = quota->ppm;
        control.header()->reference_warmup_requests = quota->seed;
        control.header()->reserved0 |= hbfsim::control_flags::kHybridQuota;
    }
    try {
        context->ranges = std::make_unique<RangeTable>(
            control, profile.request_unit(), profile.capacity_bytes, profile.page_bytes);
    } catch (const std::bad_alloc&) {
        release_context(context.release(), false);
        return HBFSIM_IO_ERROR;
    }
    if (!context->ranges) {
        release_context(context.release(), false);
        return HBFSIM_IO_ERROR;
    }

    if (register_with_cuda) {
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
        if (::cudaHostRegister(context->control_mapping, context->control_bytes,
                               cudaHostRegisterMapped |
                                   cudaHostRegisterPortable) != cudaSuccess) {
            release_context(context.release(), false);
            return HBFSIM_CUDA_ERROR;
        }
        context->cuda_registered = true;
        if (::cudaHostGetDevicePointer(&context->device_control,
                                       context->control_mapping, 0) !=
            cudaSuccess) {
            release_context(context.release(), false);
            return HBFSIM_CUDA_ERROR;
        }
        CUcontext cuda_context = nullptr;
        CUdevice device = -1;
        if (::cuCtxGetCurrent(&cuda_context) != CUDA_SUCCESS ||
            cuda_context == nullptr ||
            ::cuCtxGetDevice(&device) != CUDA_SUCCESS || device < 0) {
            release_context(context.release(), false);
            return HBFSIM_CUDA_ERROR;
        }
        context->cuda_context =
            reinterpret_cast<std::uintptr_t>(cuda_context);
        context->device_ordinal = static_cast<int>(device);
        int host_native_atomic = 0;
        if (::cudaDeviceGetAttribute(&host_native_atomic,
                cudaDevAttrHostNativeAtomicSupported,
                static_cast<int>(device)) != cudaSuccess) {
            release_context(context.release(), false);
            return HBFSIM_CUDA_ERROR;
        }
        // A shared link requires the FAST launch snapshot even on hosts
        // where native atomics would otherwise bypass device timing state.
        if (shared && *shared) context->shared_pool_path = shared;
        if (host_native_atomic == 0 || !context->shared_pool_path.empty()) {
            hbfsim::host_service::DeviceTimingState initial{};
            initial.magic = hbfsim::host_service::kDeviceTimingStateMagic;
            // The timing state is followed by the device-only wait track,
            // which starts zeroed (no launch, no warp seen).
            const std::vector<std::byte> zero_track(
                sizeof(hbfsim::host_service::DeviceWaitTrack));
            const hbfsim::host_service::ControlSnapshotHead zero_head{};
            if (::cudaMalloc(
                    reinterpret_cast<void**>(&context->device_timing_state),
                    hbfsim::host_service::kDeviceStateBytes) != cudaSuccess ||
                ::cudaMemcpy(context->device_timing_state, &initial,
                             sizeof(initial), cudaMemcpyHostToDevice) !=
                    cudaSuccess ||
                ::cudaMemcpy(context->device_timing_state + 1,
                             zero_track.data(), zero_track.size(),
                             cudaMemcpyHostToDevice) != cudaSuccess ||
                // The range-table copy starts unusable (magic 0).
                ::cudaMemcpy(&hbfsim::runtime::control_snapshot_of(context.get())->head,
                             &zero_head, sizeof(zero_head),
                             cudaMemcpyHostToDevice) != cudaSuccess) {
                context->device_state_poisoned =
                    context->device_timing_state != nullptr;
                release_context(context.release(), false);
                return HBFSIM_CUDA_ERROR;
            }
            if (!publish_launch_pages(*context, control.header()->timing_model)) {
                context->device_state_poisoned = true;
                release_context(context.release(), false);
                return HBFSIM_CUDA_ERROR;
            }
            context->gpu_exclusive_producer = true;
            control.header()->device_state_address =
                reinterpret_cast<std::uintptr_t>(
                    context->device_timing_state);
            control.header()->device_state_bytes =
                hbfsim::host_service::kDeviceStateBytes;
            control.header()->producer_mode =
                hbfsim::host_service::kProducerModeGpuExclusive;
        } else {
            control.header()->producer_mode =
                hbfsim::host_service::kProducerModeHostNativeAtomic;
        }
        using get_api_type = hbfsim::LaunchGateGetApi;
        auto get_api = reinterpret_cast<get_api_type>(
            ::dlsym(RTLD_DEFAULT, "hbfsim_launch_gate_get_api"));
        if (get_api != nullptr) {
#if defined(HBFSIM_ENABLE_TIMING_FUTURES)
            const auto* v4=static_cast<const hbfsim::LaunchGateApiV4*>(
                get_api(hbfsim::kLaunchGateAbiVersionV4));
            if (v4!=nullptr) {
                if (v4->abi_version!=hbfsim::kLaunchGateAbiVersionV4 ||
                    v4->struct_bytes<sizeof(*v4) || !v4->activate_with_capabilities) {
                    release_context(context.release(),false);
                    return HBFSIM_CUDA_ERROR;
                }
                context->launch_gate_api_v4=v4;
                // Copy the v3 prefix rather than aliasing distinct C++ types.
                context->launch_gate_v4_prefix={hbfsim::kLaunchGateAbiVersion,
                    sizeof(hbfsim::LaunchGateApiV3),v4->activate,v4->register_range,
                    v4->unregister_range,v4->begin_retire,v4->invalidate_retire,
                    v4->finish_retire,v4->quarantine_retire,v4->register_range_with_policy};
                context->launch_gate_api_v3=&context->launch_gate_v4_prefix;
            }
#endif
            if (!context->launch_gate_api_v3)
            context->launch_gate_api_v3 =
                static_cast<const hbfsim::LaunchGateApiV3*>(
                    get_api(hbfsim::kLaunchGateAbiVersion));
            if (context->launch_gate_api_v3 == nullptr) {
                context->launch_gate_api_v2 =
                    static_cast<const hbfsim::LaunchGateApiV2*>(
                        get_api(hbfsim::kLaunchGateAbiVersionV2));
            }
        }
        const auto valid_v3 = context->launch_gate_api_v3 != nullptr &&
                              context->launch_gate_api_v3->abi_version ==
                                  hbfsim::kLaunchGateAbiVersion &&
                              context->launch_gate_api_v3->struct_bytes >=
                                  sizeof(hbfsim::LaunchGateApiV3) &&
                              context->launch_gate_api_v3->activate != nullptr &&
                              context->launch_gate_api_v3->register_range !=
                                  nullptr &&
                              context->launch_gate_api_v3->unregister_range !=
                                  nullptr &&
                              context->launch_gate_api_v3->begin_retire !=
                                  nullptr &&
                              context->launch_gate_api_v3->invalidate_retire !=
                                  nullptr &&
                              context->launch_gate_api_v3->finish_retire !=
                                  nullptr &&
                              context->launch_gate_api_v3->quarantine_retire !=
                                  nullptr &&
                              context->launch_gate_api_v3
                                      ->register_range_with_policy != nullptr;
        const auto valid_v2 = context->launch_gate_api_v3 == nullptr &&
                              context->launch_gate_api_v2 != nullptr &&
                              context->launch_gate_api_v2->abi_version ==
                                  hbfsim::kLaunchGateAbiVersionV2 &&
                              context->launch_gate_api_v2->struct_bytes >=
                                  sizeof(hbfsim::LaunchGateApiV2) &&
                              context->launch_gate_api_v2->activate != nullptr &&
                              context->launch_gate_api_v2->register_range !=
                                  nullptr &&
                              context->launch_gate_api_v2->unregister_range !=
                                  nullptr &&
                              context->launch_gate_api_v2->begin_retire !=
                                  nullptr &&
                              context->launch_gate_api_v2->invalidate_retire !=
                                  nullptr &&
                              context->launch_gate_api_v2->finish_retire !=
                                  nullptr &&
                              context->launch_gate_api_v2->quarantine_retire !=
                                  nullptr;
        context->cuda_context=reinterpret_cast<std::uintptr_t>(cuda_context);
        context->device_ordinal=static_cast<int>(device);
        const auto activation=(!valid_v3 && !valid_v2) ? -1 : launch_gate_activate(
                context.get(), reinterpret_cast<std::uintptr_t>(context.get()),
                reinterpret_cast<std::uintptr_t>(context->device_control),
                reinterpret_cast<std::uintptr_t>(cuda_context),
                static_cast<int>(device), &context->control_generation);
        // A v4 initializer may fail to clear an exposed alias. A nonzero
        // generation means the gate retained ownership; retirement must then
        // quarantine this mapping instead of taking the unbound unmap path.
        context->timing_owner_active=context->control_generation!=0;
        if (activation!=0 || context->control_generation==0) {
            release_context(context.release(), false);
            return HBFSIM_CUDA_ERROR;
        }
        context->cuda_context =
            reinterpret_cast<std::uintptr_t>(cuda_context);
        context->device_ordinal = static_cast<int>(device);
        context->timing_owner_active = true;
        control.header()->control_generation = context->control_generation;
        if (context->gpu_exclusive_producer) {
            hbfsim::host_service::DeviceTimingState initial{};
            initial.magic = hbfsim::host_service::kDeviceTimingStateMagic;
            initial.generation = context->control_generation;
            if (::cudaMemcpy(context->device_timing_state, &initial,
                             sizeof(initial), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
                context->device_state_poisoned = true;
                release_context(context.release(), false);
                return HBFSIM_CUDA_ERROR;
            }
            control.header()->device_state_generation =
                context->control_generation;
        }
        if (!profile.pools.empty()) {
            // Table and tag arrays live in device memory and are touched only
            // by device atomics; the header slots tell the helper where.
            std::optional<hbfsim::ArchPoolImage> image;
            try {
                image = hbfsim::make_arch_pool_image(
                    profile, context->control_generation, 0);
            } catch (const hbfsim::ProfileError&) {
                release_context(context.release(), false);
                return HBFSIM_INVALID_ARGUMENT;
            }
            void* allocation = nullptr;
            if (::cudaMalloc(&allocation, image->allocation_bytes) !=
                cudaSuccess) {
                release_context(context.release(), false);
                return HBFSIM_CUDA_ERROR;
            }
            context->arch_pool_table = allocation;
            context->arch_pool_allocation_bytes = image->allocation_bytes;
            image = hbfsim::make_arch_pool_image(
                profile, context->control_generation,
                reinterpret_cast<std::uintptr_t>(allocation));
            if (::cudaMemset(allocation, 0, image->allocation_bytes) !=
                    cudaSuccess ||
                ::cudaMemcpy(allocation, &image->table, sizeof(image->table),
                             cudaMemcpyHostToDevice) != cudaSuccess ||
                ::cudaDeviceSynchronize() != cudaSuccess) {
                release_context(context.release(), false);
                return HBFSIM_CUDA_ERROR;
            }
            control.header()->reserved_device_state
                [hbfsim::arch::kHeaderTableAddressSlot] =
                reinterpret_cast<std::uintptr_t>(allocation);
            control.header()->reserved_device_state
                [hbfsim::arch::kHeaderTableBytesSlot] = sizeof(image->table);
        }
        if (context->gpu_exclusive_producer) {
            // After every fixed header field (pool table slots included) is
            // set. A failure leaves the copy unusable; the helper then reads
            // the host-mapped header and table (slower, same results).
            (void)context->ranges->set_snapshot_writer(
                hbfsim::runtime::write_control_snapshot, context.get());
        }

#else
        release_context(context.release(), false);
        return HBFSIM_CUDA_ERROR;
#endif
    }

    const auto spawn_status = spawn_daemon(context.get(), options, executable,
                                           ucie, before_fork, hook_state);
    if (spawn_status != HBFSIM_OK) {
        release_context(context.release(), false);
        return spawn_status;
    }
    const auto heartbeat_status =
        wait_for_heartbeat(context.get(), ucie ? std::chrono::seconds(180)
                                               : kDaemonStartupTimeout);
    if (heartbeat_status != HBFSIM_OK) {
        release_context(context.release(), true);
        return heartbeat_status == HBFSIM_DAEMON_LOST ? HBFSIM_IO_ERROR
                                                      : heartbeat_status;
    }
    if (ucie &&
        (hbfsim::host_service::atomic_load(
             control.header()->reserved0, std::memory_order_acquire) &
         hbfsim::host_service::kControlCapabilityUcieBackend) == 0) {
        release_context(context.release(), true);
        return HBFSIM_IO_ERROR;
    }
    if (quota &&
        !(host_service::atomic_load(control.header()->reserved0, std::memory_order_acquire) &
          control_flags::kHybridQuota)) {
        release_context(context.release(), true);
        return HBFSIM_IO_ERROR;
    }
    context->daemon_ready = true;
    if(context->capacity_programs) {
        auto* h=context->capacity_programs->header();
        if(!h->peer_ready.load(std::memory_order_acquire) ||
            h->peer_version.load()!=host_service::CapacityProgramObligationTable::version ||
            h->peer_session.load()!=h->session) {
            release_context(context.release(),true);return HBFSIM_IO_ERROR;
        }
    }
    if (!register_context_admission(context.get())) {
        (void)release_context(context.release(), true);
        return HBFSIM_IO_ERROR;
    }
    *out = context.release();
    return HBFSIM_OK;
}

int enqueue_with_deadline(hbfsim_context* context, const HbfRequest& request,
                          std::uint64_t* ticket)
{
    if (context == nullptr || ticket == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    if (context->gpu_exclusive_producer) {
        return HBFSIM_UNSUPPORTED;
    }
    ControlView control(context->control_mapping, context->control_bytes);
    const auto deadline = request_deadline_ns(monotonic_ns(),
                                              context->request_timeout_ns);
    std::chrono::nanoseconds backoff(1'000);
    for (;;) {
        const auto status = retirement_liveness(context);
        if (status != HBFSIM_OK) {
            return status;
        }
        if (control.try_push_request(request, *ticket)) {
            return HBFSIM_OK;
        }
        if (monotonic_ns() >= deadline) {
            return HBFSIM_TIMEOUT;
        }
        std::this_thread::sleep_for(backoff);
        backoff = std::min(backoff * 2, std::chrono::nanoseconds(1'000'000));
    }
}

struct RangeGateInvocation {
    hbfsim_context* context;
    std::uintptr_t control_alias;
    TimingRangeGateHook hook;
    void* hook_state;
};

int publish_range_to_gate(const host_service::SharedRangeRecord& record,
                          PublishRange publish, void* publish_state,
                          void* opaque) noexcept
{
    auto& invocation = *static_cast<RangeGateInvocation*>(opaque);
    return invocation.hook(
        invocation.context, invocation.control_alias, record.base,
        static_cast<std::uintptr_t>(record.base + record.length),
        publish, publish_state, invocation.hook_state);
}

int register_device_with_gate(
    hbfsim_context* context, void* device_ptr, std::size_t length,
    const hbfsim_range_options* options, std::uintptr_t control_alias,
    TimingRangeGateHook gate, void* gate_state) noexcept
{
    if (context == nullptr || device_ptr == nullptr || length == 0 ||
        options == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    if (options->mode != HBFSIM_RANGE_MODE_TIMING) {
        return options->mode == HBFSIM_RANGE_MODE_CAPACITY
                   ? HBFSIM_UNSUPPORTED
                   : HBFSIM_INVALID_ARGUMENT;
    }
    const auto process = process_status(context);
    if (process != HBFSIM_OK) {
        return process;
    }
    if (gate == nullptr || control_alias == 0 || !context->ranges) {
        return HBFSIM_IO_ERROR;
    }
    RangeGateInvocation invocation{
        .context = context,
        .control_alias = control_alias,
        .hook = gate,
        .hook_state = gate_state,
    };
    return context->ranges->add(reinterpret_cast<std::uintptr_t>(device_ptr),
                                length, *options, publish_range_to_gate,
                                &invocation);
}

int validate_device_range_with_cuda(std::uintptr_t expected_context,
                                    int expected_device, void* device_ptr,
                                    std::size_t length) noexcept
{
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    const auto address = reinterpret_cast<std::uintptr_t>(device_ptr);
    if (expected_context == 0 || expected_device < 0 || address == 0 ||
        length == 0 ||
        length > std::numeric_limits<std::uintptr_t>::max() - address) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    CUcontext current_context = nullptr;
    CUdevice current_device = -1;
    CUcontext pointer_context = nullptr;
    int pointer_device = -1;
    CUmemorytype memory_type = CU_MEMORYTYPE_HOST;
    unsigned int is_managed = 1;
    const auto pointer = static_cast<CUdeviceptr>(address);
    if (::cuCtxGetCurrent(&current_context) != CUDA_SUCCESS ||
        reinterpret_cast<std::uintptr_t>(current_context) != expected_context ||
        ::cuCtxGetDevice(&current_device) != CUDA_SUCCESS ||
        static_cast<int>(current_device) != expected_device ||
        ::cuPointerGetAttribute(&pointer_context, CU_POINTER_ATTRIBUTE_CONTEXT,
                                pointer) != CUDA_SUCCESS ||
        reinterpret_cast<std::uintptr_t>(pointer_context) != expected_context ||
        ::cuPointerGetAttribute(&pointer_device,
                                CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                                pointer) != CUDA_SUCCESS ||
        pointer_device != expected_device ||
        ::cuPointerGetAttribute(&memory_type,
                                CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                pointer) != CUDA_SUCCESS ||
        memory_type != CU_MEMORYTYPE_DEVICE ||
        ::cuPointerGetAttribute(&is_managed, CU_POINTER_ATTRIBUTE_IS_MANAGED,
                                pointer) != CUDA_SUCCESS ||
        is_managed != 0) {
        return HBFSIM_CUDA_ERROR;
    }
    CUdeviceptr allocation_base = 0;
    std::size_t allocation_bytes = 0;
    if (::cuMemGetAddressRange(&allocation_base, &allocation_bytes, pointer) !=
        CUDA_SUCCESS) {
        return HBFSIM_CUDA_ERROR;
    }
    const auto base = static_cast<std::uintptr_t>(allocation_base);
    if (address < base || address - base > allocation_bytes ||
        length > allocation_bytes - (address - base)) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    return HBFSIM_OK;
#else
    (void)expected_context;
    (void)expected_device;
    (void)device_ptr;
    (void)length;
    return HBFSIM_CUDA_ERROR;
#endif
}

}  // namespace

int create_cpu_test_context(const hbfsim_options* options,
                            const char* daemon_path,
                            hbfsim_context** out)
{
    return create_context(options, daemon_path, false, nullptr, nullptr, out);
}

int create_cpu_test_context_with_spawn_hook(
    const hbfsim_options* options, const char* daemon_path,
    BeforeForkHook before_fork, void* hook_state, hbfsim_context** out)
{
    return create_context(options, daemon_path, false, before_fork, hook_state,
                          out);
}

pid_t daemon_pid_for_test(hbfsim_context* context) noexcept
{
    return context == nullptr ? -1 : context->daemon_pid;
}

int wait_for_heartbeat_for_test(hbfsim_context* context,
                                std::chrono::milliseconds timeout)
{
    if (context == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    return wait_for_heartbeat(context, timeout);
}

int wait_for_fault_for_test(hbfsim_context* context,
                            std::chrono::milliseconds timeout)
{
    if (context == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        const auto status = process_status(context);
        if (status != HBFSIM_OK) {
            return status;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return HBFSIM_TIMEOUT;
}

std::uint64_t heartbeat_ns_for_test(hbfsim_context* context) noexcept
{
    if (context == nullptr || context->control_mapping == MAP_FAILED) {
        return 0;
    }
    ControlView control(context->control_mapping, context->control_bytes);
    return host_service::atomic_load(control.header()->heartbeat_ns,
                                     std::memory_order_acquire);
}

int submit_without_wait_for_test(hbfsim_context* context,
                                 const HbfRequest& request,
                                 std::uint64_t* ticket)
{
    return enqueue_with_deadline(context, request, ticket);
}

int wait_for_completion_for_test(hbfsim_context* context,
                                 std::uint64_t ticket,
                                 std::uint64_t request_id,
                                 HbfCompletion* completion)
{
    if (context == nullptr || completion == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    if (context->gpu_exclusive_producer) {
        return HBFSIM_UNSUPPORTED;
    }
    ControlView control(context->control_mapping, context->control_bytes);
    const auto deadline = request_deadline_ns(monotonic_ns(),
                                              context->request_timeout_ns);
    std::chrono::nanoseconds backoff(1'000);
    for (;;) {
        if (control.try_consume_completion(ticket, *completion)) {
            if (completion->request_id != request_id) {
                return HBFSIM_IO_ERROR;
            }
            if (completion->status ==
                static_cast<std::uint32_t>(RequestStatus::IoError)) {
                return HBFSIM_IO_ERROR;
            }
            return HBFSIM_OK;
        }
        const auto status = retirement_liveness(context);
        if (status != HBFSIM_OK) {
            if (control.try_consume_completion(ticket, *completion) &&
                completion->request_id == request_id) {
                return completion->status == static_cast<std::uint32_t>(
                                                 RequestStatus::IoError)
                           ? HBFSIM_IO_ERROR
                           : HBFSIM_OK;
            }
            return status;
        }
        if (monotonic_ns() >= deadline) {
            return HBFSIM_TIMEOUT;
        }
        std::this_thread::sleep_for(backoff);
        backoff = std::min(backoff * 2, std::chrono::nanoseconds(1'000'000));
    }
}

int submit_for_test(hbfsim_context* context, const HbfRequest& request,
                    HbfCompletion* completion)
{
    std::uint64_t ticket = 0;
    const auto enqueue_status =
        enqueue_with_deadline(context, request, &ticket);
    if (enqueue_status != HBFSIM_OK) {
        return enqueue_status;
    }
    return wait_for_completion_for_test(context, ticket, request.request_id,
                                        completion);
}

int control_fd_for_test(hbfsim_context* context) noexcept
{
    return context == nullptr ? -1 : context->control_fd;
}

int capacity_program_fd_for_test(hbfsim_context* context) noexcept
{
    return context?context->capacity_program_fd:-1;
}
std::size_t capacity_program_context_count_for_test() noexcept
{
    std::size_t result=0;
    for(const auto& context:program_contexts)if(context.load())++result;
    return result;
}

int register_device_with_gate_for_test(
    hbfsim_context* context, void* device_ptr, std::size_t length,
    const hbfsim_range_options* options, std::uintptr_t control_alias,
    TimingRangeGateHook gate, void* gate_state) noexcept
{
    return register_device_with_gate(context, device_ptr, length, options,
                                     control_alias, gate, gate_state);
}

std::uint32_t range_count_for_test(hbfsim_context* context) noexcept
{
    if (context == nullptr || context->control_mapping == MAP_FAILED) {
        return 0;
    }
    ControlView control(context->control_mapping, context->control_bytes);
    return host_service::atomic_load(control.header()->range_count,
                                     std::memory_order_acquire);
}

void close_inherited_fds_for_test(int control_fd,
                                  bool force_fallback) noexcept
{
    bool closed = false;
#if defined(SYS_close_range)
    if (!force_fallback) {
        bool lower_closed = true;
        if (control_fd > 3) {
            lower_closed =
                ::syscall(SYS_close_range, 3U,
                          static_cast<unsigned int>(control_fd - 1), 0U) == 0;
        }
        const auto upper_start =
            control_fd >= 3 ? static_cast<unsigned int>(control_fd + 1) : 3U;
        const bool upper_closed =
            ::syscall(SYS_close_range, upper_start,
                      std::numeric_limits<unsigned int>::max(), 0U) == 0;
        closed = lower_closed && upper_closed;
    }
#endif
    if (closed) {
        return;
    }
    struct rlimit limit {};
    std::uint64_t maximum = 65'536;
#if defined(SYS_getrlimit)
    if (::syscall(SYS_getrlimit, RLIMIT_NOFILE, &limit) == 0) {
        maximum = limit.rlim_cur == RLIM_INFINITY
                      ? 1'048'576
                      : static_cast<std::uint64_t>(limit.rlim_cur);
    }
#endif
    for (int descriptor = 3;
         static_cast<std::uint64_t>(descriptor) < maximum; ++descriptor) {
        if (descriptor != control_fd) {
            (void)::close(descriptor);
        }
    }
}

void pause_daemon_for_test(hbfsim_context* context, bool paused) noexcept
{
    if (context != nullptr && context->daemon_pid > 0) {
        (void)::kill(context->daemon_pid, paused ? SIGSTOP : SIGCONT);
    }
}

int validate_device_range_with_cuda_for_test(
    std::uintptr_t expected_context, int expected_device, void* device_ptr,
    std::size_t length) noexcept
{
    return validate_device_range_with_cuda(expected_context, expected_device,
                                           device_ptr, length);
}

int begin_retire_with_cuda_for_test(
    std::uintptr_t expected_context, int expected_device,
    std::uintptr_t owner, std::uint64_t generation,
    int (*begin_retire)(std::uintptr_t, std::uint64_t,
                        std::uintptr_t*) noexcept,
    std::uintptr_t* token_out) noexcept
{
    return begin_retire_with_cuda(expected_context, expected_device, owner,
                                  generation, begin_retire, token_out);
}

int normalize_launch_gate_status_for_test(int gate_status) noexcept
{
    return normalize_launch_gate_status(gate_status);
}

int retirement_liveness_for_test(hbfsim_context* context) noexcept
{
    return retirement_liveness(context);
}

bool wait_for_context_closing_for_test(
    hbfsim_context* context, std::chrono::milliseconds timeout) noexcept
{
    auto admission = lookup_context_admission(context);
    if (admission == nullptr) {
        return false;
    }
    std::unique_lock lock(admission->mutex);
    return admission->drained.wait_for(
        lock, timeout, [&] { return admission->closing; });
}

void set_after_begin_retire_hook_for_test(
    hbfsim_context* context, AfterBeginRetireHook hook, void* state) noexcept
{
    if (context != nullptr) {
        context->after_begin_retire = hook;
        context->after_begin_retire_state = state;
    }
}

namespace {

RequestStatus submit_capacity_program(hbfsim_context* context,
                                      std::uint32_t range_id,
                                      std::uint64_t global_page) noexcept
{
    if (context == nullptr || !context->profile || range_id == 0 ||
        context->profile->page_bytes == 0 ||
        global_page > std::numeric_limits<std::uint64_t>::max() /
                          context->profile->page_bytes ||
        context->next_capacity_request_id == 0) {
        return RequestStatus::IoError;
    }
    const auto request_id = context->next_capacity_request_id;
    context->next_capacity_request_id =
        request_id == std::numeric_limits<std::uint64_t>::max()
            ? 0
            : request_id + 1;
    const HbfRequest request{
        .request_id = request_id,
        .sequence = 0,
        .arrival_ns = monotonic_ns(),
        .logical_address =
            global_page * context->profile->page_bytes,
        .deadline_ns = 0,
        .bytes = context->profile->page_bytes,
        .range_id = range_id,
        .stream_id = 0,
        .operation =
            static_cast<std::uint32_t>(RequestOperation::Write),
        .page_generation = 1,
        .flags = host_service::kRequestFlagExplicitCapacityProgram,
    };
    std::uint64_t ticket = 0;
    const auto enqueued = enqueue_with_deadline(context, request, &ticket);
    if (enqueued != HBFSIM_OK) {
        switch (enqueued) {
        case HBFSIM_TIMEOUT:
            return RequestStatus::Timeout;
        case HBFSIM_DAEMON_LOST:
            return RequestStatus::DaemonLost;
        case HBFSIM_UNSUPPORTED:
            return RequestStatus::Unsupported;
        default:
            return RequestStatus::IoError;
        }
    }
    HbfCompletion completion{};
    const auto waited = wait_for_completion_for_test(
        context, ticket, request.request_id, &completion);
    if (waited != HBFSIM_OK) {
        switch (waited) {
        case HBFSIM_TIMEOUT:
            return RequestStatus::Timeout;
        case HBFSIM_DAEMON_LOST:
            return RequestStatus::DaemonLost;
        default:
            return RequestStatus::IoError;
        }
    }
    if (completion.status >
        static_cast<std::uint32_t>(RequestStatus::DaemonLost)) {
        return RequestStatus::IoError;
    }
    return static_cast<RequestStatus>(completion.status);
}

}  // namespace

}  // namespace hbfsim::runtime

extern "C" int hbfsim_context_create(const hbfsim_options* options,
                                      hbfsim_context** out)
{
    const char* daemon = std::getenv("HBFSIM_DAEMON_PATH");
    if (daemon == nullptr || daemon[0] == '\0') {
        daemon = "hbfsimd";
    }
    return hbfsim::runtime::create_context(options, daemon, true, nullptr,
                                           nullptr, out);
}

extern "C" int hbfsim_register_device(
    hbfsim_context* context, void* device_ptr, size_t length,
    const hbfsim_range_options* options)
{
    if (context == nullptr || device_ptr == nullptr || length == 0 ||
        options == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    if (options->mode != HBFSIM_RANGE_MODE_TIMING) {
        return options->mode == HBFSIM_RANGE_MODE_CAPACITY
                   ? HBFSIM_UNSUPPORTED
                   : HBFSIM_INVALID_ARGUMENT;
    }
    hbfsim::runtime::ContextOperation operation(context);
    if (!operation) {
        return HBFSIM_IO_ERROR;
    }
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    if (!context->cuda_registered || context->device_control == nullptr) {
        return HBFSIM_CUDA_ERROR;
    }
    if (context->profile && context->profile->pools.size() == 1 &&
        context->profile->pools.front().native_tsv_utilization &&
        (reinterpret_cast<std::uintptr_t>(device_ptr) % context->profile->page_bytes != 0 ||
         length % context->profile->page_bytes != 0) &&
        hbfsim::fast_impl::choose_from_environment().settle) {
        std::fprintf(stderr, "HBFSim: interleaved settle requires whole aligned pages, "
                             "use HBFSIM_FAST_IMPL=helper for partial ranges\n");
        return HBFSIM_INVALID_ARGUMENT;
    }
    if (options->cache_policy == HBFSIM_CACHE_POLICY_NATIVE &&
        !(context->profile && context->profile->pools.size() == 1 &&
          context->profile->pools.front().native_traffic != hbfsim::NativeTraffic::None &&
          hbfsim::fast_impl::choose_from_environment().settle)) {
        std::fprintf(stderr, "HBFSim: a range in HBM needs a profile with native_traffic and the FAST settle path\n");
        return HBFSIM_INVALID_ARGUMENT;
    }
    // Only the resident part of a capacity space has memory behind it.
    const auto validation =
        hbfsim::runtime::in_resident_space(reinterpret_cast<std::uintptr_t>(device_ptr), length)
            ? HBFSIM_OK
            : hbfsim::runtime::validate_device_range_with_cuda(
                  context->cuda_context, context->device_ordinal, device_ptr, length);
    if (validation != HBFSIM_OK) {
        return validation;
    }
    if (!context->timing_owner_active ||
        !hbfsim::runtime::launch_gate_available(context) ||
        context->control_generation == 0) {
        return HBFSIM_IO_ERROR;
    }
    const auto adapter = +[](void* owner, std::uintptr_t,
                             std::uintptr_t begin, std::uintptr_t end,
                             hbfsim::runtime::PublishRange publish,
                             void* publish_state,
                             void* state) noexcept -> int {
        auto& context = *static_cast<hbfsim_context*>(state);
        struct Publication {
            hbfsim::runtime::PublishRange publish;
            void* state;
        } publication{publish, publish_state};
        const auto acknowledge = +[](void* opaque) noexcept {
            auto& item = *static_cast<Publication*>(opaque);
            item.publish(item.state);
            return 0;
        };
        (void)owner;
        const auto gate_status = hbfsim::runtime::launch_gate_register(
            &context, hbfsim::LaunchGateRangePolicy::TimingBacked, begin, end,
            acknowledge, &publication);
        return hbfsim::runtime::normalize_launch_gate_status(gate_status);
    };
    return hbfsim::runtime::register_device_with_gate(
        context, device_ptr, length, options,
        reinterpret_cast<std::uintptr_t>(context->device_control), adapter,
        context);
#else
    return HBFSIM_CUDA_ERROR;
#endif
}

extern "C" int hbfsim_fast_page_states(hbfsim_context* context, hbfsim_page_states* out)
{
    if (out != nullptr) *out = {};
    if (context == nullptr || out == nullptr) return HBFSIM_INVALID_ARGUMENT;
    hbfsim::runtime::ContextOperation operation(context);
    if (!operation) return HBFSIM_IO_ERROR;
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    if (context->settle_view.page_states == nullptr) return HBFSIM_UNSUPPORTED;
    if (!context->settle_pages_placed) {
        context->settle_pages_placed = true;
        hbfsim::host_service::ControlView control(context->control_mapping, context->control_bytes);
        if (!hbfsim::runtime::publish_wait_view(
                context, reinterpret_cast<std::uintptr_t>(context->settle_area), *control.header())) {
            // A later caller must retry the publication before receiving the array.
            context->settle_pages_placed = false;
            return HBFSIM_CUDA_ERROR;
        }
    }
    *out = context->settle_view;
    return HBFSIM_OK;
#else
    return HBFSIM_UNSUPPORTED;
#endif
}

extern "C" int hbfsim_map_file(hbfsim_context* context, const char* path,
                               uint64_t file_offset, size_t length,
                               const hbfsim_range_options* options,
                               void** logical_device_ptr_out)
{
    if (logical_device_ptr_out != nullptr) {
        *logical_device_ptr_out = nullptr;
    }
    if (context == nullptr || path == nullptr || path[0] == '\0' ||
        length == 0 || options == nullptr || logical_device_ptr_out == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    hbfsim::runtime::ContextOperation operation(context);
    if (!operation) {
        return HBFSIM_IO_ERROR;
    }
    if (options->mode != HBFSIM_RANGE_MODE_CAPACITY) {
        return options->mode == HBFSIM_RANGE_MODE_TIMING
                   ? HBFSIM_UNSUPPORTED
                   : HBFSIM_INVALID_ARGUMENT;
    }
    if ((options->permissions != HBFSIM_RANGE_READ &&
         options->permissions != HBFSIM_RANGE_READ_WRITE) ||
        options->cache_policy != HBFSIM_CACHE_POLICY_NONE ||
        file_offset > std::numeric_limits<std::uint64_t>::max() - length) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    const auto process = hbfsim::runtime::retirement_liveness(context);
    if (process != HBFSIM_OK) {
        return process;
    }
    hbfsim::host_service::ControlView control(context->control_mapping,
                                               context->control_bytes);
    // FAST capacity (include/hbfsim/fast_capacity.hpp): a FAST run whose
    // modules are built with HBFSIM_CAPACITY=1 serves the range on the GPU
    // (device page table, host miss service, settle charges) and needs no
    // MQSim daemon. map_route decides: the reference path when the run's
    // modules are not settle modules built for it (as before), the FAST path,
    // or a refusal (with the reason printed) when the modules are settle
    // modules that cannot read this range.
    hbfsim::fast_capacity::MapDecision route{hbfsim::fast_capacity::MapRoute::Reference, ""};
    if (control.header()->timing_model == HBFSIM_MODEL_FAST &&
        hbfsim::fast_capacity::capacity_declared(std::getenv("HBFSIM_CAPACITY"))) {
        const auto choice = hbfsim::fast_impl::choose_from_environment();
        route = hbfsim::fast_capacity::map_route(
            {.fast_model = true,
             .declared = true,
             .settle = choice.settle,
             .cache = choice.cache,
             .interleaved = choice.interleaved,
             .read_only = options->permissions == HBFSIM_RANGE_READ,
             .programs = context->capacity_programs != nullptr});
    }
    if (route.route == hbfsim::fast_capacity::MapRoute::Refuse) {
        std::fprintf(stderr,
                     "HBFSim: hbfsim_map_file: capacity range refused (%s): this FAST settle run "
                     "declares HBFSIM_CAPACITY=1 and its modules cannot read it; %s\n",
                     route.reason, hbfsim::fast_capacity::map_refusal_hint(route.reason));
        return HBFSIM_UNSUPPORTED;
    }
    if (context->profile && context->profile->request_unit() != context->profile->page_bytes) {
        std::fprintf(stderr, "HBFSim: capacity ranges need request_bytes equal to page_bytes\n");
        return HBFSIM_UNSUPPORTED;
    }
    const bool fast_capacity = route.route == hbfsim::fast_capacity::MapRoute::Fast;
    if (!fast_capacity &&
        (hbfsim::host_service::atomic_load(
             control.header()->reserved0, std::memory_order_acquire) &
         hbfsim::host_service::kControlCapabilityCapacityMedia) == 0) {
        return HBFSIM_UNSUPPORTED;
    }
    if (!context->cuda_registered) {
        return HBFSIM_UNSUPPORTED;
    }
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    if (!context->cuda_registered || context->device_control == nullptr ||
        !context->timing_owner_active ||
        !hbfsim::runtime::launch_gate_available(context) ||
        context->control_generation == 0 || !context->profile ||
        !context->ranges ||
        !hbfsim::runtime::cuda_domain_is_current(context->cuda_context,
                                                 context->device_ordinal)) {
        return HBFSIM_CUDA_ERROR;
    }

    std::lock_guard lifecycle(context->capacity_mutex);
    auto vacant = context->capacity_mappings.end();
    for (auto item = context->capacity_mappings.begin();
         item != context->capacity_mappings.end(); ++item) {
        if (!*item) {
            vacant = item;
            break;
        }
    }
    if (vacant == context->capacity_mappings.end()) {
        return HBFSIM_UNSUPPORTED;
    }

    try {
        auto backing =
            std::make_shared<hbfsim::host_service::BackingStore>(
                path, file_offset, length,
                options->permissions == HBFSIM_RANGE_READ_WRITE);
        if (!context->capacity) {
            context->capacity = hbfsim::runtime::CapacityRuntime::create(
                *context->profile, control, context->cuda_context,
                context->device_ordinal,context->capacity_programs.get());
            if (!context->capacity) {
                return HBFSIM_CUDA_ERROR;
            }
        }
        if (fast_capacity && !context->fast_capacity) {
            auto* runtime = context->capacity.get();
            context->fast_capacity = hbfsim::runtime::FastCapacity::create(
                {.cuda_context = context->cuda_context,
                 .page_bytes = context->profile->page_bytes,
                 .timeout_ns = control.header()->request_timeout_ns},
                [runtime](std::uint64_t logical_page) -> std::optional<std::uint64_t> {
                    const auto resolved = runtime->service().resolve(logical_page, 0);
                    if (resolved.status != hbfsim::RequestStatus::Ready) return std::nullopt;
                    return resolved.frame_address;
                });
            if (!context->fast_capacity) {
                return HBFSIM_CUDA_ERROR;
            }
            auto* engine = context->fast_capacity.get();
            context->fast_capacity_veto = hbfsim::runtime::ScopedEvictionVeto(
                runtime->cache(), [engine](std::uint64_t page, std::uint64_t frame) {
                    return engine->evictable(page, frame);
                });
        }

        auto mapping = std::make_unique<hbfsim::runtime::CapacityMapping>();
        mapping->backing = std::move(backing);
        mapping->logical_range = hbfsim::runtime::VmmRange::reserve_logical(
            context->capacity->vmm(), length, 0, context->device_ordinal);

        struct MapTransaction {
            hbfsim_context* context;
            hbfsim::runtime::CapacityMapping* mapping;
            std::uint32_t permissions;
        } transaction{context, mapping.get(), options->permissions};
        const auto publish = +[](
                                 const hbfsim::host_service::SharedRangeRecord&
                                     record,
                                 hbfsim::runtime::PublishRange publish_range,
                                 void* publish_state,
                                 void* opaque) noexcept -> int {
            auto& item = *static_cast<MapTransaction*>(opaque);
            auto& runtime = *item.context->capacity;
            auto& mapped = *item.mapping;
            const auto page_bytes = record.page_bytes;
            if (page_bytes == 0 || record.file_offset % page_bytes != 0 ||
                record.length >
                    std::numeric_limits<std::uint64_t>::max() -
                        (page_bytes - 1)) {
                return HBFSIM_INVALID_ARGUMENT;
            }
            const auto first_page = record.file_offset / page_bytes;
            const auto page_count =
                (record.length + page_bytes - 1) / page_bytes;
            hbfsim::host_service::CapacityBackingRouter::Token token = 0;
            try {
                token = runtime.router().stage(
                    record.range_id, first_page, page_count,
                    item.permissions == HBFSIM_RANGE_READ_WRITE,
                    mapped.backing);
            } catch (...) {
                return HBFSIM_IO_ERROR;
            }
            if (token == 0) {
                return HBFSIM_IO_ERROR;
            }
            struct GatePublication {
                hbfsim::runtime::CapacityMapping* mapping;
                hbfsim::host_service::CapacityBackingRouter* router;
                hbfsim::runtime::PublishRange publish;
                void* publish_state;
                std::uint32_t range_id;
                std::uint64_t first_page;
                std::uint64_t page_count;
                hbfsim::host_service::CapacityBackingRouter::Token token;
            } publication{&mapped,
                          &runtime.router(),
                          publish_range,
                          publish_state,
                          record.range_id,
                          first_page,
                          page_count,
                          token};
            const auto acknowledge = +[](void* state) noexcept -> int {
                auto& staged = *static_cast<GatePublication*>(state);
                if (!staged.router->activate(staged.token)) {
                    return -1;
                }
                staged.mapping->range_id = staged.range_id;
                staged.mapping->first_page = staged.first_page;
                staged.mapping->page_count = staged.page_count;
                staged.mapping->router_token = staged.token;
                staged.mapping->active = true;
                staged.publish(staged.publish_state);
                return 0;
            };
            const auto gate_status = hbfsim::runtime::launch_gate_register(
                item.context,
                hbfsim::LaunchGateRangePolicy::CapacityUnbacked, record.base,
                record.base + record.length, acknowledge, &publication);
            if (!mapped.active) {
                runtime.router().cancel(token);
            }
            return hbfsim::runtime::normalize_launch_gate_status(gate_status);
        };
        const auto status = context->ranges->add(
            mapping->logical_range.base(), length, *options, publish,
            &transaction);
        if (status != HBFSIM_OK) {
            if (!mapping->logical_range.release()) {
                *vacant = std::move(mapping);
                return HBFSIM_CUDA_ERROR;
            }
            return status;
        }
        *logical_device_ptr_out =
            reinterpret_cast<void*>(mapping->logical_range.base());
        *vacant = std::move(mapping);
        return HBFSIM_OK;
    } catch (const hbfsim::host_service::BackingStoreError&) {
        return HBFSIM_IO_ERROR;
    } catch (const hbfsim::runtime::VmmError&) {
        return HBFSIM_CUDA_ERROR;
    } catch (...) {
        return HBFSIM_IO_ERROR;
    }
#else
    return HBFSIM_CUDA_ERROR;
#endif
}

extern "C" int hbfsim_flush(hbfsim_context* context)
{
    if (context == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    hbfsim::runtime::ContextOperation operation(context);
    if (!operation) {
        return HBFSIM_IO_ERROR;
    }
    const auto process = hbfsim::runtime::retirement_liveness(context);
    if (process != HBFSIM_OK) {
        return process;
    }
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    if (context->cuda_registered &&
        !hbfsim::runtime::cuda_domain_is_current(context->cuda_context,
                                                 context->device_ordinal)) {
        return HBFSIM_CUDA_ERROR;
    }
#endif
    const auto deadline=hbfsim::runtime::program_deadline(context);
    std::unique_lock lifecycle(context->capacity_mutex,std::defer_lock);
    if(!hbfsim::runtime::lock_capacity_until(context,lifecycle,deadline))return HBFSIM_TIMEOUT;
    if (!context->capacity) {
        return HBFSIM_OK;
    }
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    if(context->capacity_programs)
        return hbfsim::runtime::public_capacity_status(
            hbfsim::runtime::flush_capacity_bounded(context,{},
                deadline));
    const auto status = context->capacity->flush(
        [context](std::uint32_t range_id, std::uint64_t global_page) {
            return hbfsim::runtime::submit_capacity_program(
                context, range_id, global_page);
        });
    return hbfsim::runtime::public_capacity_status(status);
#else
    return HBFSIM_CUDA_ERROR;
#endif
}

extern "C" int hbfsim_get_stats(hbfsim_context* context,
                                  hbfsim_stats* out)
{
    if (context == nullptr || out == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    hbfsim::runtime::ContextOperation operation(context);
    if (!operation || context->control_mapping == MAP_FAILED) {
        return HBFSIM_IO_ERROR;
    }
    hbfsim::host_service::ControlView control(context->control_mapping,
                                               context->control_bytes);
    if (!control.valid()) {
        return HBFSIM_IO_ERROR;
    }
    const auto* header = control.header();
    if (context->gpu_exclusive_producer) {
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
        if (context->device_timing_state == nullptr ||
            context->device_state_poisoned ||
            !hbfsim::runtime::cuda_domain_is_current(
                context->cuda_context, context->device_ordinal) ||
            ::cudaDeviceSynchronize() != cudaSuccess) {
            return HBFSIM_CUDA_ERROR;
        }
        hbfsim::host_service::DeviceTimingState state{};
        if (::cudaMemcpy(&state, context->device_timing_state,
                         sizeof(state), cudaMemcpyDeviceToHost) != cudaSuccess ||
            state.magic !=
                hbfsim::host_service::kDeviceTimingStateMagic ||
            state.generation != context->control_generation ||
            state.poisoned != 0 ||
            header->producer_mode !=
                hbfsim::host_service::kProducerModeGpuExclusive ||
            header->device_state_address !=
                reinterpret_cast<std::uintptr_t>(
                    context->device_timing_state) ||
            header->device_state_bytes !=
                hbfsim::host_service::kDeviceStateBytes ||
            header->device_state_generation !=
                context->control_generation) {
            return HBFSIM_CUDA_ERROR;
        }
        hbfsim::runtime::WaitCounts counts{};
        if (!hbfsim::runtime::wait_counts(context, counts)) {
            return HBFSIM_CUDA_ERROR;
        }
        const auto waited = counts[hbfsim::fast_settle::kWaitCountPages];
        *out = {
            .requests_submitted = state.request_producer,
            .requests_completed = state.completion_consumer,
            .fast_requests = state.fast_requests + waited,
            .reference_requests = state.reference_requests,
            .fast_modeled_ns = state.fast_modeled_ns +
                               waited * context->settle_descriptor.unscaled_page_service_ns,
        };
        return HBFSIM_OK;
#else
        return HBFSIM_CUDA_ERROR;
#endif
    }
    *out = {
        .requests_submitted = hbfsim::host_service::atomic_load(
            header->request_producer, std::memory_order_acquire),
        .requests_completed = hbfsim::host_service::atomic_load(
            header->completion_consumer, std::memory_order_acquire),
        .fast_requests = hbfsim::host_service::atomic_load(
            header->fast_requests, std::memory_order_acquire),
        .reference_requests = hbfsim::host_service::atomic_load(
            header->reference_requests, std::memory_order_acquire),
        .fast_modeled_ns = hbfsim::host_service::atomic_load(
            header->fast_modeled_ns, std::memory_order_acquire),
    };
    return HBFSIM_OK;
}

extern "C" int hbfsim_fast_latency_publish(hbfsim_context* context,
                                           const uint64_t* read_latency_ns,
                                           uint32_t classes, uint32_t class_shift)
{
    if (context == nullptr || read_latency_ns == nullptr ||
        !hbfsim::fast_latency::valid_classes(classes) ||
        class_shift > hbfsim::fast_latency::kMaxClassShift) {
        return HBFSIM_INVALID_ARGUMENT;
    }
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    std::lock_guard lock(context->latency_mutex);
    if (!context->latency_ready || context->settle_area == nullptr) {
        return HBFSIM_UNSUPPORTED;
    }
    std::vector<std::uint64_t> entries;
    try {
        entries = hbfsim::fast_latency::service_entries(
            context->latency_pool, context->latency_time_scale,
            std::vector<std::uint64_t>(read_latency_ns, read_latency_ns + classes));
    } catch (const std::exception&) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    auto writer = hbfsim::runtime::latency_writer(context);
    if (!context->latency_publisher.publish(writer, entries, class_shift)) {
        return HBFSIM_CUDA_ERROR;
    }
    context->latency_entries = std::move(entries);
    return HBFSIM_OK;
#else
    return HBFSIM_UNSUPPORTED;
#endif
}

#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
namespace {
bool settle_descriptor(const hbfsim_context* context, hbfsim::fast_settle::Descriptor& d)
{
    return context != nullptr && context->settle_area != nullptr &&
           ::cudaMemcpy(&d, context->settle_area, sizeof(d), cudaMemcpyDeviceToHost) == cudaSuccess &&
           d.magic == hbfsim::fast_settle::kDescriptorMagic;
}
}  // namespace
#endif

extern "C" int hbfsim_flash_configure(hbfsim_context* context, const hbfsim_flash_options* options)
{
    namespace ff = hbfsim::fast_flash;
    if (context == nullptr || options == nullptr || options->struct_bytes != sizeof(*options)) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    const ff::Config config{.banks = options->banks, .stripe_shift = options->stripe_shift,
                            .channels = options->channels, .unit_shift = options->unit_shift,
                            .busy_period_log2 = options->busy_period_log2,
                            .busy_ns = options->busy_ns, .busy_cap_ns = options->busy_cap_ns,
                            .busy_stride_ns = options->busy_stride_ns,
                            .lead_ns = options->lead_ns};
    if (!ff::valid(config) || options->wait_mode > 2) return HBFSIM_INVALID_ARGUMENT;
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    if (::cudaDeviceSynchronize() != cudaSuccess) return HBFSIM_CUDA_ERROR;
    hbfsim::fast_settle::Descriptor d{};
    if (!settle_descriptor(context, d)) return HBFSIM_UNSUPPORTED;
    if (options->page_latency_ns != nullptr && options->page_count != d.hull_pages) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    auto* const target = static_cast<std::byte*>(context->settle_area) +
                         offsetof(hbfsim::fast_settle::Area, flash);
    if (::cudaMemset(target, 0, sizeof(ff::State)) != cudaSuccess) return HBFSIM_CUDA_ERROR;
    for (auto** array : {&context->flash_latency, &context->flash_trace}) {
        if (*array != nullptr) (void)::cudaFree(*array);
        *array = nullptr;
    }
    if (options->page_latency_ns != nullptr) {
        const auto bytes = d.hull_pages * sizeof(std::uint32_t);
        if (::cudaMalloc(&context->flash_latency, bytes) != cudaSuccess ||
            ::cudaMemcpy(context->flash_latency, options->page_latency_ns, bytes,
                         cudaMemcpyHostToDevice) != cudaSuccess) {
            return HBFSIM_CUDA_ERROR;
        }
    }
    if (options->trace != 0) {
        const auto bytes = d.hull_pages * 2 * sizeof(std::uint64_t);
        if (::cudaMalloc(&context->flash_trace, bytes) != cudaSuccess ||
            ::cudaMemset(context->flash_trace, 0, bytes) != cudaSuccess) {
            return HBFSIM_CUDA_ERROR;
        }
    }
    if (options->wait_mode != 0) {
        // The zero-wait control of one context: the header the host keeps and
        // the snapshot the device reads.
        hbfsim::host_service::ControlView control(context->control_mapping, context->control_bytes);
        const auto old = hbfsim::host_service::atomic_load(control.header()->reserved0,
                                                           std::memory_order_acquire);
        const auto flags = options->wait_mode == 2
                               ? old | hbfsim::host_service::kControlZeroInjectedWait
                               : old & ~hbfsim::host_service::kControlZeroInjectedWait;
        hbfsim::host_service::atomic_store(control.header()->reserved0, flags, std::memory_order_release);
        if (::cudaMemcpy(&hbfsim::runtime::control_snapshot_of(context)->header.reserved0, &flags,
                         sizeof(flags), cudaMemcpyHostToDevice) != cudaSuccess) {
            return HBFSIM_CUDA_ERROR;
        }
    }
    auto state = std::make_unique<ff::State>();
    ff::fill(*state, config, reinterpret_cast<std::uintptr_t>(context->flash_latency),
             reinterpret_cast<std::uintptr_t>(context->flash_trace),
             d.stack_transfer_ps / (d.stacks == 0 ? 1 : d.stacks));
    // Reads issued early have moved their transfers too: no bandwidth queue
    // from the claim on (the view's high half, fast_settle::consume_view).
    const auto view = options->lead_ns != 0 ? hbfsim::fast_settle::consume_view(d) & 0xffffffffULL
                                            : hbfsim::fast_settle::consume_view(d);
    context->flash_lead = options->lead_ns != 0;
    {
        // Kernels with the in-kernel wait read both settings from their view.
        hbfsim::host_service::ControlView control(context->control_mapping, context->control_bytes);
        if (!hbfsim::runtime::publish_wait_view(
                context, reinterpret_cast<std::uintptr_t>(context->settle_area), *control.header())) {
            return HBFSIM_CUDA_ERROR;
        }
    }
    return ::cudaMemcpy(target, state.get(), offsetof(ff::State, tail), cudaMemcpyHostToDevice) ==
                       cudaSuccess &&
                   ::cudaMemcpy(target + offsetof(ff::State, lead_ns), &state->lead_ns, sizeof(state->lead_ns),
                                cudaMemcpyHostToDevice) == cudaSuccess &&
                   ::cudaMemcpy(static_cast<std::byte*>(context->settle_area) +
                                    hbfsim::fast_settle::kConsumeViewOffset,
                                &view, sizeof(view), cudaMemcpyHostToDevice) == cudaSuccess
               ? HBFSIM_OK
               : HBFSIM_CUDA_ERROR;
#else
    return HBFSIM_UNSUPPORTED;
#endif
}

extern "C" int hbfsim_flash_hull(hbfsim_context* context, uint64_t* begin, uint64_t* pages,
                                 uint64_t* page_bytes)
{
    if (context == nullptr || begin == nullptr || pages == nullptr || page_bytes == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    hbfsim::fast_settle::Descriptor d{};
    if (!settle_descriptor(context, d)) return HBFSIM_UNSUPPORTED;
    *begin = d.hull_begin;
    *pages = d.hull_pages;
    *page_bytes = 1ULL << d.page_shift;
    return HBFSIM_OK;
#else
    return HBFSIM_UNSUPPORTED;
#endif
}

extern "C" int hbfsim_flash_launches_read(hbfsim_context* context, uint64_t* launches, uint64_t* spans)
{
    if (context == nullptr || launches == nullptr || spans == nullptr) return HBFSIM_INVALID_ARGUMENT;
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    using hbfsim::fast_settle::Area;
    if (::cudaDeviceSynchronize() != cudaSuccess) return HBFSIM_CUDA_ERROR;
    if (context->settle_area == nullptr) return HBFSIM_UNSUPPORTED;
    namespace ff = hbfsim::fast_flash;
    const auto* area = static_cast<const std::byte*>(context->settle_area);
    // Kernels with a settle step write the ring themselves. The others leave a
    // span by launch epoch: put all of them in the order of their entries.
    std::vector<std::array<std::uint64_t, 2>> ring(ff::kLaunchRing), entries;
    std::vector<std::array<std::uint64_t, 4>> waited(ff::kSpanRing);
    static_assert(sizeof(ring[0]) * ff::kLaunchRing == sizeof(ff::State::launch) &&
                  sizeof(waited[0]) * ff::kSpanRing == sizeof(ff::State::span));
    if (::cudaMemcpy(launches, area + offsetof(Area, totals) + offsetof(hbfsim::fast_settle::Totals, launches),
                     sizeof(*launches), cudaMemcpyDeviceToHost) != cudaSuccess ||
        ::cudaMemcpy(ring.data(), area + offsetof(Area, flash) + offsetof(ff::State, launch),
                     sizeof(ff::State::launch), cudaMemcpyDeviceToHost) != cudaSuccess ||
        ::cudaMemcpy(waited.data(), area + offsetof(Area, flash) + offsetof(ff::State, span),
                     sizeof(ff::State::span), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return HBFSIM_CUDA_ERROR;
    }
    for (const auto& s : waited) {
        if (s[0] != 0 && s[2] >= s[1]) entries.push_back({s[1], s[2]});
    }
    if (!entries.empty()) {
        for (const auto& s : ring) {
            if (s[0] != 0) entries.push_back(s);
        }
        std::sort(entries.begin(), entries.end());
        ring.assign(ff::kLaunchRing, {0, 0});
        const auto count = std::min<std::uint64_t>({entries.size(), ff::kLaunchRing, *launches});
        for (std::uint64_t i = 1; i <= count; ++i) {
            ring[(*launches - i) % ff::kLaunchRing] = entries[entries.size() - i];
        }
    }
    std::memcpy(spans, ring.data(), sizeof(ff::State::launch));
    return HBFSIM_OK;
#else
    return HBFSIM_UNSUPPORTED;
#endif
}

extern "C" int hbfsim_flash_trace_read(hbfsim_context* context, uint64_t first, uint64_t count,
                                       uint64_t* times, uint32_t* launches)
{
    if (context == nullptr || count == 0) return HBFSIM_INVALID_ARGUMENT;
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    if (::cudaDeviceSynchronize() != cudaSuccess) return HBFSIM_CUDA_ERROR;
    hbfsim::fast_settle::Descriptor d{};
    if (!settle_descriptor(context, d)) return HBFSIM_UNSUPPORTED;
    if (first > d.hull_pages || count > d.hull_pages - first) return HBFSIM_INVALID_ARGUMENT;
    if (times != nullptr) {
        if (context->flash_trace == nullptr) return HBFSIM_UNSUPPORTED;
        if (::cudaMemcpy(times, static_cast<const std::uint64_t*>(context->flash_trace) + 2 * first,
                         count * 2 * sizeof(std::uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return HBFSIM_CUDA_ERROR;
        }
    }
    if (launches != nullptr) {
        std::vector<hbfsim::fast_settle::PageState> states(count);
        if (::cudaMemcpy(states.data(),
                         static_cast<const hbfsim::fast_settle::PageState*>(context->settle_states) + first,
                         count * sizeof(states[0]), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return HBFSIM_CUDA_ERROR;
        }
        for (std::uint64_t i = 0; i < count; ++i) launches[i] = states[i].epoch;
    }
    return HBFSIM_OK;
#else
    return HBFSIM_UNSUPPORTED;
#endif
}

extern "C" int hbfsim_get_wait_stats(hbfsim_context* context,
                                     hbfsim_wait_stats* out)
{
    if (context == nullptr || out == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    hbfsim::runtime::ContextOperation operation(context);
    if (!operation || context->control_mapping == MAP_FAILED) {
        return HBFSIM_IO_ERROR;
    }
    hbfsim::host_service::ControlView control(context->control_mapping,
                                               context->control_bytes);
    if (!control.valid()) {
        return HBFSIM_IO_ERROR;
    }
    const auto* header = control.header();
    if (!context->gpu_exclusive_producer) {
        // Without a CUDA context no kernel can wait; with host-native atomics
        // the device keeps no wait counters.
        if (context->cuda_context == 0) {
            *out = {};
            return HBFSIM_OK;
        }
        return HBFSIM_UNSUPPORTED;
    }
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    if (context->device_timing_state == nullptr ||
        context->device_state_poisoned ||
        !hbfsim::runtime::cuda_domain_is_current(
            context->cuda_context, context->device_ordinal) ||
        ::cudaDeviceSynchronize() != cudaSuccess) {
        return HBFSIM_CUDA_ERROR;
    }
    hbfsim::host_service::DeviceTimingState state{};
    if (::cudaMemcpy(&state, context->device_timing_state, sizeof(state),
                     cudaMemcpyDeviceToHost) != cudaSuccess ||
        state.magic != hbfsim::host_service::kDeviceTimingStateMagic ||
        state.generation != context->control_generation ||
        state.poisoned != 0 ||
        header->producer_mode !=
            hbfsim::host_service::kProducerModeGpuExclusive ||
        header->device_state_bytes !=
            hbfsim::host_service::kDeviceStateBytes) {
        return HBFSIM_CUDA_ERROR;
    }
    *out = {
        .wait_events = state.wait_events,
        .charged_wait_ns = state.charged_wait_ns,
        .realized_wait_ns = state.realized_wait_ns,
        .critical_wait_ns = state.critical_wait_ns,
    };
    return HBFSIM_OK;
#else
    return HBFSIM_CUDA_ERROR;
#endif
}

extern "C" int hbfsim_get_capacity_stats_v1(
    hbfsim_context* context, hbfsim_capacity_stats_v1* out)
{
    if (context == nullptr || out == nullptr ||
        out->struct_size != sizeof(hbfsim_capacity_stats_v1) ||
        out->version != HBFSIM_CAPACITY_STATS_V1_VERSION) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    hbfsim::runtime::ContextOperation operation(context);
    if (!operation) {
        return HBFSIM_IO_ERROR;
    }
    std::lock_guard lifecycle(context->capacity_mutex);
    if (!context->capacity) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    const auto current = context->capacity->stats();
    const auto service = current.service;
    *out = {
        .struct_size = sizeof(hbfsim_capacity_stats_v1),
        .version = HBFSIM_CAPACITY_STATS_V1_VERSION,
        .enabled = current.enabled ? 1u : 0u,
        .reserved0 = 0,
        .page_bytes = current.page_bytes,
        .vmm_granularity = current.vmm_granularity,
        .pool_allocated_bytes = current.pool_allocated_bytes,
        .logical_frame_count = current.logical_frame_count,
        .service_resolve_calls = service.service_resolve_calls,
        .service_resident_hits = service.service_resident_hits,
        .service_reclaimed_hits = service.service_reclaimed_hits,
        .service_misses = service.service_misses,
        .successful_backing_read_pages =
            service.successful_backing_read_pages,
        .successful_backing_read_bytes =
            service.successful_backing_read_bytes,
        .successful_h2d_fill_pages =
            service.successful_h2d_fill_pages,
        .successful_h2d_fill_bytes =
            service.successful_h2d_fill_bytes,
        .successful_resolve_evictions =
            service.successful_resolve_evictions,
        .service_ready_results = service.service_ready_results,
        .successful_d2h_readback_pages =
            service.successful_d2h_readback_pages,
        .successful_d2h_readback_bytes =
            service.successful_d2h_readback_bytes,
        .successful_backing_write_pages =
            service.successful_backing_write_pages,
        .successful_backing_write_bytes =
            service.successful_backing_write_bytes,
    };
    return HBFSIM_OK;
}

extern "C" int hbfsim_unregister(hbfsim_context* context, void* range_base)
{
    if (context == nullptr || range_base == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    hbfsim::runtime::ContextOperation operation(context);
    if (!operation) {
        return HBFSIM_IO_ERROR;
    }
    const auto process = hbfsim::runtime::retirement_liveness(context);
    if (process != HBFSIM_OK) {
        return process;
    }
    const auto deadline=hbfsim::runtime::program_deadline(context);
    std::unique_lock lifecycle(context->capacity_mutex,std::defer_lock);
    if(!hbfsim::runtime::lock_capacity_until(context,lifecycle,deadline))return HBFSIM_TIMEOUT;
#if defined(HBFSIM_ENABLE_CUDA_RUNTIME)
    if (!hbfsim::runtime::cuda_domain_is_current(context->cuda_context,
                                                 context->device_ordinal) ||
        !hbfsim::runtime::launch_gate_available(context) ||
        context->control_generation == 0) {
        return HBFSIM_CUDA_ERROR;
    }
    const auto base = reinterpret_cast<std::uintptr_t>(range_base);
    const auto existing = context->ranges == nullptr
                              ? hbfsim::runtime::RangeLookup{}
                              : context->ranges->lookup(base, 1);
    if (existing.kind != hbfsim::runtime::RangeLookupKind::Matched ||
        existing.record == nullptr || existing.record->base != base) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    if (existing.record->mode == HBFSIM_RANGE_MODE_TIMING) {
        struct TimingRemoval {
            hbfsim_context* context;
            int failure{HBFSIM_IO_ERROR};
        } transaction{context};
        const auto remove = +[](
                                const hbfsim::host_service::SharedRangeRecord&
                                    record,
                                hbfsim::runtime::PublishRange publish,
                                void* publish_state,
                                void* opaque) noexcept -> int {
            auto& item = *static_cast<TimingRemoval*>(opaque);
            if (record.mode != HBFSIM_RANGE_MODE_TIMING) {
                return HBFSIM_INVALID_ARGUMENT;
            }
            struct GateRemoval {
                hbfsim::runtime::PublishRange publish;
                void* publish_state;
            } removal{publish, publish_state};
            const auto acknowledge = +[](void* state) noexcept -> int {
                auto& pending = *static_cast<GateRemoval*>(state);
                pending.publish(pending.publish_state);
                return 0;
            };
            const auto status = hbfsim::runtime::launch_gate_unregister(
                item.context, record.base, record.base + record.length,
                acknowledge, &removal);
            item.failure = hbfsim::runtime::normalize_launch_gate_status(
                status);
            return item.failure;
        };
        return context->ranges->remove(base, remove, &transaction);
    }
    if (!context->capacity) {
        return HBFSIM_UNSUPPORTED;
    }
    auto found = context->capacity_mappings.end();
    for (auto item = context->capacity_mappings.begin();
         item != context->capacity_mappings.end(); ++item) {
        if (*item && (*item)->logical_range.base() == base) {
            found = item;
            break;
        }
    }
    if (found == context->capacity_mappings.end() || !context->capacity ||
        !context->ranges) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    struct UnregisterTransaction {
        hbfsim_context* context;
        hbfsim::runtime::CapacityMapping* mapping;
        int failure{HBFSIM_IO_ERROR};
        std::chrono::steady_clock::time_point deadline;
    } transaction{context, found->get(),HBFSIM_IO_ERROR,deadline};
    const auto remove = +[](
                            const hbfsim::host_service::SharedRangeRecord&
                                record,
                            hbfsim::runtime::PublishRange publish_range,
                            void* publish_state,
                            void* opaque) noexcept -> int {
        auto& item = *static_cast<UnregisterTransaction*>(opaque);
        struct GateRemoval {
            UnregisterTransaction* transaction;
            hbfsim::runtime::PublishRange publish;
            void* publish_state;
        } removal{&item, publish_range, publish_state};
        const auto acknowledge = +[](void* state) noexcept -> int {
            auto& pending = *static_cast<GateRemoval*>(state);
            auto& transaction = *pending.transaction;
            auto* context = transaction.context;
            const auto flushed = context->capacity_programs ?
                hbfsim::runtime::flush_capacity_bounded(context,
                    transaction.mapping->range_id,
                    transaction.deadline) :
                context->capacity->flush(
                [context](std::uint32_t range_id,
                          std::uint64_t global_page) {
                    return hbfsim::runtime::submit_capacity_program(
                        context, range_id, global_page);
                },
                transaction.mapping->range_id);
            if (flushed != hbfsim::RequestStatus::Ready) {
                transaction.failure =
                    hbfsim::runtime::public_capacity_status(flushed);
                return -1;
            }
            if (!transaction.mapping->logical_range.release()) {
                transaction.failure = HBFSIM_CUDA_ERROR;
                return -1;
            }
            if (context->capacity->router().deactivate(
                    transaction.mapping->range_id) !=
                hbfsim::RequestStatus::Ready) {
                transaction.failure = HBFSIM_IO_ERROR;
                return -1;
            }
            transaction.mapping->active = false;
            pending.publish(pending.publish_state);
            transaction.failure = HBFSIM_OK;
            return 0;
        };
        const auto gate_status = hbfsim::runtime::launch_gate_unregister(
            item.context, record.base, record.base + record.length,
            acknowledge, &removal);
        return gate_status == 0 ? HBFSIM_OK : item.failure;
    };
    const auto status = context->ranges->remove(base, remove, &transaction);
    if (status != HBFSIM_OK) {
        return status;
    }
    found->reset();
    return HBFSIM_OK;
#else
    return HBFSIM_CUDA_ERROR;
#endif
}

extern "C" void hbfsim_context_destroy(hbfsim_context* context)
{
    if (context == nullptr) {
        return;
    }
    std::shared_ptr<hbfsim::runtime::ContextAdmission> admission;
    if(context->capacity_programs) {
        const auto deadline=hbfsim::runtime::program_deadline(context);
        admission=hbfsim::runtime::lookup_context_admission(context);
        if(!admission)return;
        std::unique_lock lock(admission->mutex);
        if(admission->closing || admission->destroying)return;
        context->capacity_close_deadline=deadline;
        admission->closing=true;admission->destroying=true;
        admission->drained.notify_all();
        if(!admission->drained.wait_until(lock,context->capacity_close_deadline,
                [&]{return admission->active_operations==0;})) {
            admission->destroying=false;
            context->capacity_quarantined=true;
            return; // retained context; never invoke a live worker destructor
        }
    } else admission = hbfsim::runtime::close_context_admission(context);
    if (admission == nullptr) {
        return;
    }
    const auto result = hbfsim::runtime::release_context(context, true);
    if (result == hbfsim::runtime::ReleaseResult::retryable) {
        hbfsim::runtime::reopen_context_admission(admission);
    } else if (result == hbfsim::runtime::ReleaseResult::quarantined) {
        hbfsim::runtime::quarantine_context_admission(admission);
    } else {
        hbfsim::runtime::erase_context_admission(context, admission);
    }
}
