#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <optional>
#include <hbfsim/timing_future_abi.hpp>

namespace hbfsim {

class LaunchRangeSynchronizer {
  public:
    [[nodiscard]] std::shared_lock<std::shared_mutex> launch_guard()
    {
        return std::shared_lock(mutex_);
    }
    [[nodiscard]] std::unique_lock<std::shared_mutex> registration_guard()
    {
        std::unique_lock lock(mutex_);
        if (launch_seen_.load(std::memory_order_acquire)) {
            throw std::logic_error(
                "HBF ranges must be registered before the first launch");
        }
        return lock;
    }
    [[nodiscard]] std::unique_lock<std::shared_mutex> retirement_guard()
    {
        return std::unique_lock(mutex_);
    }
    [[nodiscard]] std::unique_lock<std::shared_mutex> mutation_guard()
    {
        return std::unique_lock(mutex_);
    }
    // The caller must hold launch_guard() until the launch has been enqueued.
    void mark_launch_seen() noexcept
    {
        launch_seen_.store(true, std::memory_order_release);
    }
    // The caller must hold retirement_guard().
    void reset_launch_seen() noexcept
    {
        launch_seen_.store(false, std::memory_order_release);
    }

  private:
    std::shared_mutex mutex_;
    std::atomic_bool launch_seen_{false};
};

enum class ParameterKind { Scalar, Pointer, OpaqueAggregate };

struct PointerFieldMetadata {
    std::size_t byte_offset{0};
    std::size_t width{0};
    std::string proof_kind;
    std::string load_opcode;
    std::string conversion_opcode;
    std::size_t load_instruction{0};
    std::size_t conversion_instruction{0};
    bool operator==(const PointerFieldMetadata&) const = default;
};

enum class RangePolicy : std::uint32_t {
    None = 0,
    LegacyStrict = 1,
    TimingBacked = 2,
    CapacityUnbacked = 3,
};

[[nodiscard]] const char* range_policy_name(RangePolicy policy) noexcept;
// Policy of an address inside two ranges.
[[nodiscard]] RangePolicy stricter_range_policy(RangePolicy left,
                                                RangePolicy right) noexcept;

struct RegisteredRange {
    std::uintptr_t begin{0};
    std::uintptr_t end{0};
    RangePolicy policy{RangePolicy::None};
};

struct ParameterMetadata {
    std::size_t index{0};
    std::size_t offset{0};
    std::size_t width{0};
    ParameterKind kind{ParameterKind::Scalar};
    std::vector<PointerFieldMetadata> pointer_fields;
    bool fields_complete{false};
    std::vector<std::string> opaque_reason;
};

struct UnsupportedParameter {
    std::size_t index{0};
    std::string operation;
};

struct FutureKernelContract {
    std::uint32_t static_producers{0}, maximum_block_threads{0};
    std::array<std::uint32_t,3> required_threads{}, maximum_threads{};
    bool operator==(const FutureKernelContract&) const = default;
};

[[nodiscard]] std::string future_contract_json(const std::string& original_sha256,
                                              const std::string& helper_sha256);
[[nodiscard]] std::string future_contract_identity(const std::string& contract);
[[nodiscard]] std::string future_kernel_contract_symbol(const std::string& kernel);

struct ModuleManifest {
    std::string module_id;
    std::string kernel;
    std::string ptx_target;
    bool instrumented{false};
    bool cubin_only{false};
    std::vector<ParameterMetadata> parameters;
    std::vector<UnsupportedParameter> unsupported_parameters;
    std::string transform_mode{"synchronous"};
    std::optional<timing_future::ModuleRequirements> future_requirements;
    std::optional<FutureKernelContract> future_kernel;
    std::string future_contract;
    std::string future_manifest_sha256;
    bool tensor_map{false};
};

struct ArgumentSlot {
    std::size_t offset{0};
    std::uintptr_t value{0};
};

struct LaunchParameter {
    std::size_t index{0};
    std::size_t offset{0};
    std::size_t width{0};
    bool opaque_aggregate{false};
    std::vector<ArgumentSlot> slots;
};

struct KernelLaunch {
    std::string module_id;
    std::string kernel;
    std::vector<LaunchParameter> parameters;
    std::array<std::uint32_t,3> grid{}, block{};
};

struct GateDecision {
    bool allowed{true};
    std::string module_id;
    std::string kernel;
    std::string ptx_target;
    bool cubin_only{false};
    std::string reason{"allowed"};
    std::string operation;
    std::size_t inspected_parameters{0};
    std::size_t parameter_index{0};
    std::size_t parameter_offset{0};
    std::uintptr_t address{0};
    RangePolicy range_policy{RangePolicy::None};
    bool modeled{false};
    bool opaque_unmodeled{false};
    // Strict policy can require transformed execution without claiming that a
    // dynamic address intersected an HBF range.
    bool requires_instrumented_execution{false};
    // CUDA graphs. "capture": the launch was recorded into a graph and did not
    // run. "launch": one replay of a graph; its kernels, and those of them that
    // read HBF ranges. Empty: neither, and the record has none of the three.
    std::string graph;
    std::size_t graph_kernels{0};
    std::size_t graph_modeled{0};
};

[[nodiscard]] ModuleManifest module_manifest_from_json(const std::string& json);
[[nodiscard]] std::string
module_id_from_identity(const std::array<std::uint8_t, 32>& identity);
[[nodiscard]] GateDecision uninspectable_launch_decision(bool has_hbf_ranges,
                                                         std::string kind);
[[nodiscard]] GateDecision
uninspectable_launch_decision(bool has_hbf_ranges, bool has_capacity_ranges,
                              std::string kind);

class CoverageGate {
  public:
    void add_module(ModuleManifest manifest);
    void add_range(std::uintptr_t begin, std::uintptr_t end);
    void add_range(std::uintptr_t begin, std::uintptr_t end,
                   RangePolicy policy);
    void remove_range(std::uintptr_t begin, std::uintptr_t end) noexcept;
    void clear_ranges();
    [[nodiscard]] bool has_ranges() const;
    [[nodiscard]] bool has_capacity_ranges() const;
    [[nodiscard]] bool has_strict_ranges() const;
    [[nodiscard]] std::vector<RegisteredRange> ranges() const;
    [[nodiscard]] GateDecision check_launch(const KernelLaunch& launch) const;
    [[nodiscard]] std::optional<ModuleManifest> manifest(const std::string& module,
                                                       const std::string& kernel) const;
    [[nodiscard]] bool future_module_contract(const std::string& module,
        const timing_future::ModuleRequirements& requirements,const std::string& helper_sha256) const;
    [[nodiscard]] std::vector<ModuleManifest> module_manifests(const std::string& module) const;

  private:
    using AddressRange = RegisteredRange;

    [[nodiscard]] RangePolicy policy_for(std::uintptr_t address) const;

    mutable std::shared_mutex mutex_;
    std::unordered_map<std::string, ModuleManifest> modules_;
    std::vector<AddressRange> ranges_;
};

// Record: every decision is appended and fdatasync'ed before append()
// returns. Buffered: every decision is written to the file (one write(2))
// before append() returns, so it survives _exit, exec and signals; only the
// fdatasync is batched. It happens after flush_records unsynchronized records,
// when the oldest of them is older than flush_interval (on append or from a
// background thread), before a denied decision returns, on flush(), on
// destruction, before fork(), and before switching to a new file when the one
// at the path was removed or replaced. A failed write or fdatasync is
// permanent: every later append() fails, so the gate rejects.
//
// append_allowed(), for the repeated decisions of a kernel, stores 16 bytes in
// a queue instead: a file next to the coverage file (<path>.queue-<pid>),
// mapped shared. The background thread writes the entries to the coverage file
// as text, in order, within flush_interval; append() and flush() write them
// first. An entry survives the process like a written record; when the process
// ends without destroying the writer, scripts/recover_coverage.py moves what
// is left into the coverage file.
enum class CoverageSyncMode { Record, Buffered };

struct CoverageWriterOptions {
    CoverageSyncMode mode{CoverageSyncMode::Record};
    std::size_t flush_records{1024};
    std::chrono::milliseconds flush_interval{200};
};

// HBFSIM_COVERAGE_SYNC=buffered|record (unset or empty: buffered; any other
// value: record, with a warning), HBFSIM_COVERAGE_FLUSH_RECORDS and
// HBFSIM_COVERAGE_FLUSH_MS (positive integers).
[[nodiscard]] CoverageWriterOptions coverage_writer_options_from_environment();

// The record of an allowed decision that is appended again and again: its text
// after the address (coverage_record_tail), and where the writer's queue has it.
struct CoverageText {
    std::string tail;
    std::uint64_t index{0};
    std::uint64_t generation{0};  // 0: not in a queue
};

class CoverageWriter {
  public:
    explicit CoverageWriter(std::filesystem::path path = "coverage.json");
    CoverageWriter(std::filesystem::path path, CoverageWriterOptions options);
    ~CoverageWriter();
    CoverageWriter(const CoverageWriter&) = delete;
    CoverageWriter& operator=(const CoverageWriter&) = delete;
    void append(const GateDecision& decision);
    void append_allowed(std::uintptr_t address, CoverageText& text);
    // Writes and synchronizes every pending record; throws on failure.
    void flush();

    struct Buffer;

  private:
    void append_line(const std::string& line, bool allowed);

    std::filesystem::path path_;
    CoverageWriterOptions options_;
    mutable std::mutex mutex_;
    std::unique_ptr<Buffer> buffer_;
};

// The coverage.jsonl record of one decision (JSON object and newline).
[[nodiscard]] std::string coverage_record_line(const GateDecision& decision);
// The same record without its beginning, {"address":<number>.
[[nodiscard]] std::string coverage_record_tail(const GateDecision& decision);

[[nodiscard]] bool try_append_coverage(CoverageWriter& writer,
                                       const GateDecision& decision) noexcept;
[[nodiscard]] bool
coverage_decision_permits_launch(CoverageWriter& writer,
                                 const GateDecision& decision) noexcept;

}  // namespace hbfsim
