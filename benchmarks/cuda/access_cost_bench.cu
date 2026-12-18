// Access-cost micro-benchmark: kernel time of one rewritten access pattern,
// with and without HBFSim instrumentation, plus the helper's request counters.
//
// The same binary runs in two modes.
//   --mode native        no HBFSim context; run it without the bpftime agent so
//                        the kernel is not rewritten.
//   --mode instrumented  creates an HBFSim context (FAST timing model),
//                        registers the 64 MiB data buffer as a timing range and
//                        must run under scripts/run_with_bpftime.sh.
// Cases (see access_cost_kernels.cu):
//   K1 layout 0 on the registered buffer, request accounting on
//   K2 layout 1 on the registered buffer, request accounting on
//   K3 layout 0 on an unregistered buffer (out of range), accounting on
//   K4 K1 with request accounting off
//   K5 K2 with request accounting off
//   K6 K3 with request accounting off
// Each case: warm-up launches, then timed launches, each bracketed by CUDA
// events. A case stops early once it has --min-launches timed launches and
// has used --case-seconds of GPU time, and stops warming up once the minimum
// number of timed launches would no longer fit in that budget: on the baseline
// helper one launch of some cases takes minutes. The checksum of every launch is compared with a CPU reference.
// scripts/perf/run_access_cost.py drives both modes and derives the costs.

#include <hbfsim/api.h>

#include "access_cost_shape.hpp"
// The kernel is also compiled into this executable: the bpftime agent finds
// the kernels named by its probe in the executable's fatbinary and redirects
// launches of the separately loaded PTX module (same arrangement as
// hbf_microbench.cu).
#include "access_cost_kernels.cu"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace hbfsim::bench;

struct Options {
    std::string mode;
    std::string profile;
    std::string report_dir;
    std::string output;
    std::string cases{"K1,K2,K3,K4,K5,K6"};
    std::uint64_t warmup{5};
    std::uint64_t launches{30};
    std::uint64_t min_launches{2};
    double case_seconds{0};  // 0: no budget, always run every launch
};

[[noreturn]] void fail(const std::string& message)
{
    throw std::runtime_error(message);
}

void cuda_check(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess) {
        fail(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void driver_check(CUresult status, const char* operation)
{
    if (status != CUDA_SUCCESS) {
        const char* text = nullptr;
        (void)cuGetErrorString(status, &text);
        fail(std::string(operation) + ": " +
             (text == nullptr ? "unknown CUDA driver error" : text));
    }
}

std::uint64_t parse_unsigned(const std::string& text, const char* name)
{
    char* end = nullptr;
    errno = 0;
    const auto parsed = std::strtoull(text.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0' || text.empty()) {
        fail(std::string("invalid ") + name);
    }
    return parsed;
}

Options parse_options(int argc, char** argv)
{
    Options result;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (index + 1 >= argc) fail("missing value for " + argument);
        const std::string value = argv[++index];
        if (argument == "--mode") result.mode = value;
        else if (argument == "--profile") result.profile = value;
        else if (argument == "--report-dir") result.report_dir = value;
        else if (argument == "--output") result.output = value;
        else if (argument == "--cases") result.cases = value;
        else if (argument == "--warmup") result.warmup = parse_unsigned(value, "warmup");
        else if (argument == "--launches") result.launches = parse_unsigned(value, "launches");
        else if (argument == "--min-launches")
            result.min_launches = parse_unsigned(value, "min launches");
        else if (argument == "--case-seconds")
            result.case_seconds = static_cast<double>(parse_unsigned(value, "case seconds"));
        else fail("unknown option " + argument);
    }
    if ((result.mode != "native" && result.mode != "instrumented") ||
        result.output.empty() || result.launches == 0 ||
        result.min_launches == 0 || result.min_launches > result.launches ||
        (result.mode == "instrumented" &&
         (result.profile.empty() || result.report_dir.empty()))) {
        fail("usage: access_cost_bench --mode native|instrumented --output FILE"
             " [--profile FILE --report-dir DIR] [--cases K1,...,K6]"
             " [--warmup N] [--launches N]"
             " [--min-launches N] [--case-seconds S]");
    }
    return result;
}

std::vector<std::string> split_cases(const std::string& text)
{
    std::vector<std::string> cases;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (item.size() != 2 || item[0] != 'K' || item[1] < '1' || item[1] > '6') {
            fail("unknown case " + item);
        }
        cases.push_back(item);
    }
    if (cases.empty()) fail("no cases selected");
    return cases;
}

std::vector<std::uint32_t> expected_warp_sums(std::uint32_t layout)
{
    std::vector<std::uint32_t> sums(kWarps, 0);
    for (std::uint32_t thread = 0; thread < kWarps * 32U; ++thread) {
        std::uint32_t sum = 0;
        for (std::uint32_t k = 0; k < kIterations; ++k) {
            sum += access_cost_value(access_cost_word(layout, thread, k)) ^ k;
        }
        sums[thread >> 5U] += sum;
    }
    return sums;
}

// The launch gate exports request accounting; it is present only when the
// process runs under run_with_bpftime.sh (LD_PRELOAD).
struct Accounting {
    using begin_type = int (*)(std::uint64_t);
    using snapshot_type = long long (*)(char*, std::size_t);
    using abort_type = int (*)();
    begin_type begin{reinterpret_cast<begin_type>(
        dlsym(RTLD_DEFAULT, "hbfsim_access_accounting_begin_v2"))};
    snapshot_type snapshot{reinterpret_cast<snapshot_type>(
        dlsym(RTLD_DEFAULT, "hbfsim_access_accounting_snapshot_v2"))};
    abort_type abort{reinterpret_cast<abort_type>(
        dlsym(RTLD_DEFAULT, "hbfsim_access_accounting_abort_v2"))};
    [[nodiscard]] bool available() const
    {
        return begin != nullptr && snapshot != nullptr && abort != nullptr;
    }
};

std::string take_snapshot(const Accounting& accounting)
{
    std::vector<char> buffer(1U << 20);
    const auto length = accounting.snapshot(buffer.data(), buffer.size());
    if (length <= 0 || static_cast<std::size_t>(length) > buffer.size()) {
        fail("request accounting snapshot failed: " + std::to_string(length));
    }
    // The returned length counts the terminating NUL.
    return std::string(buffer.data(), static_cast<std::size_t>(length) - 1);
}

struct CaseResult {
    std::string name;
    std::uint32_t layout{0};
    bool registered{true};
    bool accounting{false};
    std::uint64_t warmup{0};
    std::uint64_t launches{0};
    std::vector<double> kernel_ms;
    std::uint64_t checksum_mismatches{0};
    hbfsim_stats stats_before{};
    hbfsim_stats stats_after{};
    std::string accounting_json{"null"};
    // Per timed launch: change of the context's FAST wait counters
    // (hbfsim_get_wait_stats) across that launch; empty without a context.
    std::vector<hbfsim_wait_stats> wait_per_launch;
};

void write_stats(std::ostream& output, const hbfsim_stats& stats)
{
    output << "{\"requests_submitted\": " << stats.requests_submitted
           << ", \"requests_completed\": " << stats.requests_completed
           << ", \"fast_requests\": " << stats.fast_requests
           << ", \"reference_requests\": " << stats.reference_requests
           << ", \"fast_modeled_ns\": " << stats.fast_modeled_ns << "}";
}

// Rewritten after every case, so an interrupted run keeps the finished cases.
void write_report(const Options& options, const std::vector<CaseResult>& results)
{
    std::ofstream output(options.output, std::ios::trunc);
    if (!output) fail("cannot open output " + options.output);
    output.precision(9);
    output << "{\n  \"schema_version\": 1,\n"
           << "  \"mode\": \"" << options.mode << "\",\n"
           << "  \"warps\": " << kWarps << ",\n"
           << "  \"threads_per_block\": " << kThreadsPerBlock << ",\n"
           << "  \"iterations_per_lane\": " << kIterations << ",\n"
           << "  \"bytes_per_launch\": " << kBytes << ",\n"
           << "  \"page_bytes\": " << kPageBytes << ",\n"
           << "  \"lane_accesses_per_launch\": " << kLaneAccessesPerLaunch << ",\n"
           << "  \"warmup_launches\": " << options.warmup << ",\n"
           << "  \"max_timed_launches\": " << options.launches << ",\n"
           << "  \"min_timed_launches\": " << options.min_launches << ",\n"
           << "  \"case_seconds\": " << options.case_seconds << ",\n"
           << "  \"cases\": [\n";
    for (std::size_t index = 0; index < results.size(); ++index) {
        const auto& result = results[index];
        output << "    {\"name\": \"" << result.name << "\", \"layout\": "
               << result.layout << ", \"registered\": "
               << (result.registered ? "true" : "false")
               << ", \"accounting\": " << (result.accounting ? "true" : "false")
               << ", \"warmup_launches\": " << result.warmup
               << ", \"timed_launches\": " << result.launches
               << ", \"checksum_mismatches\": " << result.checksum_mismatches
               << ",\n     \"kernel_ms\": [";
        for (std::size_t i = 0; i < result.kernel_ms.size(); ++i) {
            output << (i ? ", " : "") << result.kernel_ms[i];
        }
        output << "],\n     \"stats_before\": ";
        write_stats(output, result.stats_before);
        output << ",\n     \"stats_after\": ";
        write_stats(output, result.stats_after);
        output << ",\n     \"wait_per_launch\": [";
        for (std::size_t i = 0; i < result.wait_per_launch.size(); ++i) {
            const auto& wait = result.wait_per_launch[i];
            output << (i ? ", " : "") << "{\"events\": " << wait.wait_events
                   << ", \"charged_ns\": " << wait.charged_wait_ns
                   << ", \"realized_ns\": " << wait.realized_wait_ns
                   << ", \"critical_ns\": " << wait.critical_wait_ns << "}";
        }
        output << "]";
        output << ",\n     \"access_accounting\": " << result.accounting_json
               << "}" << (index + 1 < results.size() ? "," : "") << "\n";
    }
    output << "  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv)
{
    hbfsim_context* context = nullptr;
    void* data = nullptr;
    void* unregistered = nullptr;
    std::uint32_t* warp_sums = nullptr;
    CUmodule cu_module = nullptr;
    try {
        const auto options = parse_options(argc, argv);
        const auto cases = split_cases(options.cases);
        const bool instrumented = options.mode == "instrumented";
        cuda_check(cudaFree(nullptr), "initialize CUDA");

        if (instrumented) {
            hbfsim_options context_options{
                .profile_path = options.profile.c_str(),
                .report_dir = options.report_dir.c_str(),
                .mode = HBFSIM_MODEL_FAST,
                .ring_capacity = 256,
                .request_timeout_ns = 30'000'000'000ULL,
            };
            if (hbfsim_context_create(&context_options, &context) != HBFSIM_OK) {
                fail("hbfsim_context_create failed");
            }
        }

        std::vector<std::uint32_t> host(kBytes / 4U);
        for (std::uint32_t word = 0; word < host.size(); ++word) {
            host[word] = access_cost_value(word);
        }
        cuda_check(cudaMalloc(&data, kBytes), "cudaMalloc data");
        cuda_check(cudaMalloc(&unregistered, kBytes), "cudaMalloc unregistered");
        cuda_check(cudaMemcpy(data, host.data(), kBytes, cudaMemcpyHostToDevice),
                   "initialize data");
        cuda_check(cudaMemcpy(unregistered, host.data(), kBytes,
                              cudaMemcpyHostToDevice),
                   "initialize unregistered");
        cuda_check(cudaMalloc(&warp_sums, kWarps * sizeof(std::uint32_t)),
                   "cudaMalloc warp sums");
        if (instrumented) {
            const hbfsim_range_options range{
                .mode = HBFSIM_RANGE_MODE_TIMING,
                .permissions = HBFSIM_RANGE_READ,
                .cache_policy = HBFSIM_CACHE_POLICY_NONE,
                .stream_id = 0,
            };
            if (hbfsim_register_device(context, data, kBytes, &range) != HBFSIM_OK) {
                fail("hbfsim_register_device failed");
            }
        }

        std::ifstream ptx_input(HBFSIM_ACCESS_COST_PTX_PATH, std::ios::binary);
        if (!ptx_input) fail("cannot open access-cost PTX");
        const std::string ptx{std::istreambuf_iterator<char>(ptx_input), {}};
        driver_check(cuModuleLoadDataEx(&cu_module, ptx.c_str(), 0, nullptr, nullptr),
                     "cuModuleLoadDataEx");
        CUfunction function = nullptr;
        driver_check(cuModuleGetFunction(&function, cu_module, "hbf_access_cost_kernel"),
                     "cuModuleGetFunction");

        const Accounting accounting;
        if (instrumented && !accounting.available()) {
            fail("instrumented mode needs the launch gate (run under run_with_bpftime.sh)");
        }
        const std::vector<std::uint32_t> expected[2]{expected_warp_sums(0),
                                                     expected_warp_sums(1)};
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        cuda_check(cudaEventCreate(&start), "cudaEventCreate start");
        cuda_check(cudaEventCreate(&stop), "cudaEventCreate stop");
        std::vector<std::uint32_t> observed(kWarps);
        std::vector<CaseResult> results;
        std::uint64_t epoch = 1;
        for (const auto& name : cases) {
            CaseResult result;
            result.name = name;
            result.layout = name == "K2" || name == "K5" ? 1U : 0U;
            result.registered = name != "K3" && name != "K6";
            result.accounting = instrumented &&
                                (name == "K1" || name == "K2" || name == "K3");
            std::uint64_t warmup_target = options.warmup;
            double used_ms = 0;
            const void* pointer = result.registered ? data : unregistered;
            void* arguments[]{&pointer, &result.layout, &warp_sums};
            if (context != nullptr &&
                hbfsim_get_stats(context, &result.stats_before) != HBFSIM_OK) {
                fail("hbfsim_get_stats failed");
            }
            if (result.accounting) {
                const int status = accounting.begin(epoch++);
                if (status != 0) {
                    fail("request accounting begin failed: " + std::to_string(status));
                }
            }
            for (std::uint64_t launch = 0;; ++launch) {
                const bool warming = launch < warmup_target;
                if (!warming && (result.kernel_ms.size() >= options.launches ||
                                 (result.kernel_ms.size() >= options.min_launches &&
                                  options.case_seconds > 0 &&
                                  used_ms > options.case_seconds * 1000.0))) {
                    break;
                }
                cuda_check(cudaMemset(warp_sums, 0, kWarps * sizeof(std::uint32_t)),
                           "clear warp sums");
                hbfsim_wait_stats wait_before{};
                const bool waits = context != nullptr &&
                                   hbfsim_get_wait_stats(context, &wait_before) == HBFSIM_OK;
                cuda_check(cudaEventRecord(start, nullptr), "cudaEventRecord start");
                driver_check(cuLaunchKernel(function, kBlocks, 1, 1, kThreadsPerBlock,
                                            1, 1, 0, nullptr, arguments, nullptr),
                             "cuLaunchKernel hbf_access_cost_kernel");
                cuda_check(cudaEventRecord(stop, nullptr), "cudaEventRecord stop");
                cuda_check(cudaEventSynchronize(stop), "synchronize kernel");
                cuda_check(cudaMemcpy(observed.data(), warp_sums,
                                      kWarps * sizeof(std::uint32_t),
                                      cudaMemcpyDeviceToHost),
                           "copy warp sums");
                if (observed != expected[result.layout]) ++result.checksum_mismatches;
                float milliseconds = 0;
                cuda_check(cudaEventElapsedTime(&milliseconds, start, stop),
                           "cudaEventElapsedTime");
                used_ms += milliseconds;
                if (warming) {
                    ++result.warmup;
                    // Stop warming up once the remaining minimum of timed
                    // launches would no longer fit in the budget.
                    if (options.case_seconds > 0 &&
                        used_ms + milliseconds * static_cast<double>(options.min_launches) >
                            options.case_seconds * 1000.0) {
                        warmup_target = launch + 1;
                    }
                } else {
                    result.kernel_ms.push_back(milliseconds);
                    result.launches = result.kernel_ms.size();
                    hbfsim_wait_stats wait_after{};
                    if (waits && hbfsim_get_wait_stats(context, &wait_after) == HBFSIM_OK) {
                        result.wait_per_launch.push_back({
                            .wait_events = wait_after.wait_events - wait_before.wait_events,
                            .charged_wait_ns =
                                wait_after.charged_wait_ns - wait_before.charged_wait_ns,
                            .realized_wait_ns =
                                wait_after.realized_wait_ns - wait_before.realized_wait_ns,
                            .critical_wait_ns =
                                wait_after.critical_wait_ns - wait_before.critical_wait_ns,
                        });
                    }
                }
                std::fprintf(stderr, "access_cost_bench: %s launch %llu %.3f ms%s\n",
                             name.c_str(), static_cast<unsigned long long>(launch + 1),
                             milliseconds, warming ? " (warm-up)" : "");
            }
            if (result.accounting) result.accounting_json = take_snapshot(accounting);
            if (context != nullptr &&
                hbfsim_get_stats(context, &result.stats_after) != HBFSIM_OK) {
                fail("hbfsim_get_stats failed");
            }
            results.push_back(std::move(result));
            write_report(options, results);
        }
        (void)cudaEventDestroy(start);
        (void)cudaEventDestroy(stop);
        driver_check(cuModuleUnload(cu_module), "cuModuleUnload");
        cu_module = nullptr;
        if (context != nullptr) {
            hbfsim_context_destroy(context);
            context = nullptr;
        }
        cuda_check(cudaFree(warp_sums), "cudaFree warp sums");
        cuda_check(cudaFree(unregistered), "cudaFree unregistered");
        cuda_check(cudaFree(data), "cudaFree data");
        for (const auto& result : results) {
            if (result.checksum_mismatches != 0) {
                std::fprintf(stderr, "access_cost_bench: %s checksum differs in %llu launches\n",
                             result.name.c_str(),
                             static_cast<unsigned long long>(result.checksum_mismatches));
                return 2;
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "access_cost_bench: %s\n", error.what());
        if (cu_module != nullptr) (void)cuModuleUnload(cu_module);
        if (context != nullptr) hbfsim_context_destroy(context);
        if (warp_sums != nullptr) (void)cudaFree(warp_sums);
        if (unregistered != nullptr) (void)cudaFree(unregistered);
        if (data != nullptr) (void)cudaFree(data);
        return 1;
    }
}