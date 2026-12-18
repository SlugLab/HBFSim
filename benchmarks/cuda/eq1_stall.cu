// EQ1 fidelity microkernel (HBF architecture evaluation, scripts/eval/arch).
//
// Question: does HBFSim charge the exposed stall a real device would show when
// a load's value is consumed t_ind after issue?  Five arms, one PTX image:
//   native           eq1_target, untransformed: the no-delay baseline
//   oracle_issue     eq1_oracle_issue: spins to issue+L right after the loads
//                    (what a wait-at-issue instrumentation would charge)
//   oracle_deferred  eq1_oracle_deferred: spins to issue+L right before the first
//                    consumer (what a device with latency L exposes: max(0, L - t_ind))
//   hbf_sync         eq1_target through the HBFSim PTX pass, transform_mode
//                    "synchronous" (helper waits before the load returns)
//   hbf_future       eq1_target through the pass, transform_mode
//                    "timing_load_future_v1" (wait at the first consumer)
// Exposed stall of an arm = median warp elapsed(arm) - median warp elapsed(native).
//
// eq1_target's measured region is straight-line code: R loads (EQ1_LOADS), an
// unrolled integer MAD chain of EQ1_WORK_STEPS steps that does not depend on the
// loads, then one consumer per load.  No branches, so the futures transform can
// place the wait at the consumer.  Timestamps come from %globaltimer.
//
// Build (run_eq1_micro.sh does this):
//   kernels: nvcc --ptx -O3 --gpu-architecture=compute_120 -DEQ1_KERNEL_ONLY=1
//            -DEQ1_WORK_STEPS=<n> -DEQ1_LOADS=<r> eq1_stall.cu -o eq1-<n>-<r>.ptx
//   host:    nvcc -std=c++20 -O2 -DEQ1_HOST_ONLY=1 -I include
//            -I third_party/bpftime/third_party eq1_stall.cu <hbfsim_core> -lcuda -ldl
// STATUS: written on a host without nvcc or a GPU; never compiled or run.

#include <cstddef>
#include <cstdint>

#ifndef EQ1_WORK_STEPS
#define EQ1_WORK_STEPS 0
#endif
#ifndef EQ1_LOADS
#define EQ1_LOADS 1
#endif
#if EQ1_LOADS != 1 && EQ1_LOADS != 2 && EQ1_LOADS != 4
#error "EQ1_LOADS must be 1, 2 or 4"
#endif

struct alignas(8) Eq1Record {
    std::uint64_t start_ns;      // before the first load
    std::uint64_t work_begin_ns; // after the loads were issued
    std::uint64_t work_end_ns;   // after the independent MAD chain
    std::uint64_t consumed_ns;   // after the last consumer
    std::uint32_t value;
    std::uint32_t lane;
};
static_assert(sizeof(Eq1Record) == 40, "record layout is part of the host contract");

#if !defined(EQ1_HOST_ONLY)
// Build markers the host checks against --work-steps / --loads.
extern "C" __device__ __constant__ unsigned int eq1_work_steps = EQ1_WORK_STEPS;
extern "C" __device__ __constant__ unsigned int eq1_loads = EQ1_LOADS;

#define EQ1_TIMER(var) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(var) : : "memory")
#define EQ1_LOAD(dst, ptr) \
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(dst) : "l"(ptr) : "memory")
#define EQ1_CONSUME(acc, loaded) \
    asm volatile("xor.b32 %0, %0, %1;" : "+r"(acc) : "r"(loaded) : "memory")

__device__ __forceinline__ void eq1_spin_until(std::uint64_t target)
{
    std::uint64_t now;
    do {
        EQ1_TIMER(now);
    } while (now < target);
}

// One page per load per warp: lanes read consecutive words of page (warp*R + r).
#define EQ1_PROLOGUE                                                              \
    const std::uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;           \
    const std::uint32_t lane = threadIdx.x & 31U;                                 \
    const std::uint32_t warp = thread >> 5;                                       \
    const std::uint32_t* base = input + std::size_t{warp} * EQ1_LOADS * page_words + lane; \
    std::uint32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;                                 \
    std::uint64_t start, work_begin, work_end, consumed;                          \
    (void)l1; (void)l2; (void)l3;                                                 \
    EQ1_TIMER(start);

#if EQ1_LOADS == 1
#define EQ1_ISSUE EQ1_LOAD(l0, base);
#define EQ1_CONSUME_ALL EQ1_CONSUME(acc, l0);
#elif EQ1_LOADS == 2
#define EQ1_ISSUE EQ1_LOAD(l0, base); EQ1_LOAD(l1, base + page_words);
#define EQ1_CONSUME_ALL EQ1_CONSUME(acc, l0); EQ1_CONSUME(acc, l1);
#else
#define EQ1_ISSUE EQ1_LOAD(l0, base); EQ1_LOAD(l1, base + page_words); \
    EQ1_LOAD(l2, base + 2 * page_words); EQ1_LOAD(l3, base + 3 * page_words);
#define EQ1_CONSUME_ALL EQ1_CONSUME(acc, l0); EQ1_CONSUME(acc, l1); \
    EQ1_CONSUME(acc, l2); EQ1_CONSUME(acc, l3);
#endif

// Scalar st.global only: the timing-future transform accepts one straight-line
// region and rejects vector stores such as st.global.v2.u32 [a], {x, y};
// (src/ptxpass_hbf/ptx_ir.cpp), which a plain struct store compiles into.
#define EQ1_ST64(ptr, v) \
    asm volatile("st.global.u64 [%0], %1;" : : "l"(__cvta_generic_to_global(ptr)), "l"(v) : "memory")
#define EQ1_ST32(ptr, v) \
    asm volatile("st.global.u32 [%0], %1;" : : "l"(__cvta_generic_to_global(ptr)), "r"(v) : "memory")
#define EQ1_EPILOGUE                                                              \
    Eq1Record* const rec = records + thread;                                      \
    EQ1_ST64(&rec->start_ns, start);                                              \
    EQ1_ST64(&rec->work_begin_ns, work_begin);                                    \
    EQ1_ST64(&rec->work_end_ns, work_end);                                        \
    EQ1_ST64(&rec->consumed_ns, consumed);                                        \
    EQ1_ST32(&rec->value, acc);                                                   \
    EQ1_ST32(&rec->lane, lane);                                                   \
    EQ1_ST32(output + thread, acc);

__device__ __forceinline__ std::uint32_t eq1_work(std::uint32_t seed, std::uint32_t lane)
{
    std::uint32_t work = seed ^ (lane * 0x9e3779b9U + 0x85ebca6bU);
    const std::uint32_t addend = 0x3c6ef35fU + lane;
#pragma unroll
    for (int step = 0; step < EQ1_WORK_STEPS; ++step) {
        asm volatile("mad.lo.u32 %0, %0, 0x0019660d, %1;" : "+r"(work) : "r"(addend) : "memory");
    }
    return work;
}

extern "C" __global__ void eq1_target(const std::uint32_t* input, std::uint32_t* output,
                                      Eq1Record* records, std::uint32_t page_words,
                                      std::uint32_t seed)
{
    EQ1_PROLOGUE
    EQ1_ISSUE
    EQ1_TIMER(work_begin);
    std::uint32_t acc = eq1_work(seed, lane);
    EQ1_TIMER(work_end);
    EQ1_CONSUME_ALL
    EQ1_TIMER(consumed);
    EQ1_EPILOGUE
}

extern "C" __global__ void eq1_oracle_issue(const std::uint32_t* input, std::uint32_t* output,
                                            Eq1Record* records, std::uint32_t page_words,
                                            std::uint32_t seed, std::uint64_t latency_ns)
{
    EQ1_PROLOGUE
    EQ1_ISSUE
    eq1_spin_until(start + latency_ns);
    EQ1_TIMER(work_begin);
    std::uint32_t acc = eq1_work(seed, lane);
    EQ1_TIMER(work_end);
    EQ1_CONSUME_ALL
    EQ1_TIMER(consumed);
    EQ1_EPILOGUE
}

extern "C" __global__ void eq1_oracle_deferred(const std::uint32_t* input, std::uint32_t* output,
                                               Eq1Record* records, std::uint32_t page_words,
                                               std::uint32_t seed, std::uint64_t latency_ns)
{
    EQ1_PROLOGUE
    EQ1_ISSUE
    EQ1_TIMER(work_begin);
    std::uint32_t acc = eq1_work(seed, lane);
    EQ1_TIMER(work_end);
    eq1_spin_until(start + latency_ns);
    EQ1_CONSUME_ALL
    EQ1_TIMER(consumed);
    EQ1_EPILOGUE
}
#endif  // !EQ1_HOST_ONLY

#if !defined(EQ1_KERNEL_ONLY)
#include <hbfsim/api.h>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using nlohmann::json;
constexpr std::uint32_t kPageBytes = 4096;
constexpr std::uint32_t kPageWords = kPageBytes / sizeof(std::uint32_t);

void require(bool ok, const std::string& message)
{
    if (!ok) throw std::runtime_error(message);
}
void driver(CUresult result, const char* what)
{
    const char* message = nullptr;
    (void)cuGetErrorString(result, &message);
    require(result == CUDA_SUCCESS, std::string(what) + ": " + (message ? message : "CUDA error"));
}
void runtime(cudaError_t result, const char* what)
{
    require(result == cudaSuccess, std::string(what) + ": " + cudaGetErrorString(result));
}
std::string read_file(const std::string& path)
{
    std::ifstream stream(path, std::ios::binary);
    require(bool(stream), "cannot read " + path);
    return {std::istreambuf_iterator<char>(stream), {}};
}

struct Options {
    std::string arm, ptx, profile, plugin, report_dir, output, grid;
    double latency_us = 0, t_ind_us = 0;
    unsigned work_steps = 0, loads = 1, warps = 1, blocks = 1, samples = 10, warmups = 1;
};

Options parse(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        require(i + 1 < argc, "missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--arm") o.arm = value;
        else if (key == "--ptx") o.ptx = value;
        else if (key == "--profile") o.profile = value;
        else if (key == "--plugin") o.plugin = value;
        else if (key == "--report-dir") o.report_dir = value;
        else if (key == "--output") o.output = value;
        else if (key == "--grid") o.grid = value;
        else if (key == "--latency-us") o.latency_us = std::stod(value);
        else if (key == "--t-ind-us") o.t_ind_us = std::stod(value);
        else if (key == "--work-steps") o.work_steps = std::stoul(value);
        else if (key == "--loads") o.loads = std::stoul(value);
        else if (key == "--warps") o.warps = std::stoul(value);
        else if (key == "--blocks") o.blocks = std::stoul(value);
        else if (key == "--samples") o.samples = std::stoul(value);
        else if (key == "--warmups") o.warmups = std::stoul(value);
        else throw std::runtime_error("unknown option " + key);
    }
    const bool known = o.arm == "native" || o.arm == "oracle_issue" || o.arm == "oracle_deferred" ||
                       o.arm == "hbf_sync" || o.arm == "hbf_future";
    require(known, "--arm must be native|oracle_issue|oracle_deferred|hbf_sync|hbf_future");
    require(!o.ptx.empty() && !o.output.empty(), "--ptx and --output are required");
    require(o.grid == "single_warp" || o.grid == "full_grid", "--grid single_warp|full_grid");
    require(o.warps >= 1 && o.warps <= 32 && o.samples >= 1, "invalid warps or samples");
    const bool hbf = o.arm.rfind("hbf_", 0) == 0;
    require(!hbf || (!o.profile.empty() && !o.plugin.empty() && !o.report_dir.empty()),
            "hbf arms need --profile, --plugin and --report-dir");
    require(o.arm == "native" || o.latency_us > 0, "--latency-us is required for delayed arms");
    return o;
}

double median(std::vector<double> values)
{
    require(!values.empty(), "median of nothing");
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}
}  // namespace

int main(int argc, char** argv)
{
    hbfsim_context* context = nullptr;
    std::uint32_t* input = nullptr;
    try {
        const auto o = parse(argc, argv);
        const bool hbf = o.arm.rfind("hbf_", 0) == 0;
        std::string ptx = read_file(o.ptx);
        json transform = nullptr;
        std::uint64_t (*begin_load)(const char*, std::size_t) = nullptr;
        void (*end_load)(std::uint64_t) = nullptr;
        if (hbf) {
            const auto profile = json::parse(read_file(o.profile));
            require(profile.at("page_bytes").get<std::uint32_t>() == kPageBytes &&
                        profile.at("time_scale").get<std::uint32_t>() == 1,
                    "EQ1 needs a 4096-byte, time_scale 1 profile");
            require(std::llround(o.latency_us * 1000.0) ==
                        static_cast<long long>(profile.at("read_latency_ns").get<std::uint64_t>()),
                    "--latency-us differs from the profile read_latency_ns");
            void* plugin = dlopen(o.plugin.c_str(), RTLD_NOW | RTLD_GLOBAL);
            require(plugin != nullptr, "cannot load PTX pass plugin");
            auto process = reinterpret_cast<int (*)(const char*, int, char*)>(dlsym(plugin, "process_input"));
            begin_load = reinterpret_cast<decltype(begin_load)>(dlsym(RTLD_DEFAULT, "hbfsim_begin_module_load_from_ptx"));
            end_load = reinterpret_cast<decltype(end_load)>(dlsym(RTLD_DEFAULT, "hbfsim_end_module_load"));
            require(process && begin_load && end_load, "PTX pass or loader API unavailable");
            const std::string mode = o.arm == "hbf_future" ? "timing_load_future_v1" : "synchronous";
            const auto request = json({{"input", {{"full_ptx", ptx}, {"to_patch_kernel", "eq1_target"},
                                                  {"transform_mode", mode}}}}).dump();
            std::vector<char> response(32 * 1024 * 1024);
            const int status = process(request.c_str(), static_cast<int>(response.size()), response.data());
            transform = json::parse(response.data());
            require(status == 0 && transform.value("modified", false),
                    "PTX transform failed: " + transform.dump());
            ptx = transform.at("output_ptx").get<std::string>();
            std::ofstream(o.output + ".transformed.ptx") << ptx;
        }
        runtime(cudaFree(nullptr), "initialize CUDA");
        cudaDeviceProp props{};
        runtime(cudaGetDeviceProperties(&props, 0), "device properties");
        const unsigned blocks = o.blocks ? o.blocks : static_cast<unsigned>(props.multiProcessorCount);
        const unsigned threads = o.warps * 32;
        const std::size_t total_threads = std::size_t{blocks} * threads;
        const std::size_t total_warps = total_threads / 32;
        const std::size_t words = total_warps * o.loads * kPageWords;
        std::vector<std::uint32_t> host_input(words);
        for (std::size_t i = 0; i < words; ++i) host_input[i] = static_cast<std::uint32_t>(i * 0x45d9f3bU ^ 0xa5a55a5aU);
        // 4 KiB-aligned so each warp's page is one modeled page.
        std::uint32_t* backing = nullptr;
        runtime(cudaMalloc(&backing, words * sizeof(std::uint32_t) + kPageBytes), "allocate input");
        input = reinterpret_cast<std::uint32_t*>((reinterpret_cast<std::uintptr_t>(backing) + kPageBytes - 1) &
                                                 ~std::uintptr_t{kPageBytes - 1});
        runtime(cudaMemcpy(input, host_input.data(), words * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
                "copy input");
        std::uint32_t* output = nullptr;
        Eq1Record* records = nullptr;
        runtime(cudaMalloc(&output, total_threads * sizeof(std::uint32_t)), "allocate output");
        runtime(cudaMalloc(&records, total_threads * sizeof(Eq1Record)), "allocate records");
        if (hbf) {
            hbfsim_options opts{.profile_path = o.profile.c_str(), .report_dir = o.report_dir.c_str(),
                                .mode = HBFSIM_MODEL_FAST, .ring_capacity = 256,
                                .request_timeout_ns = 1000000000};
            require(hbfsim_context_create(&opts, &context) == HBFSIM_OK, "context creation failed");
            hbfsim_range_options range{.mode = HBFSIM_RANGE_MODE_TIMING, .permissions = HBFSIM_RANGE_READ,
                                       .cache_policy = HBFSIM_CACHE_POLICY_NONE, .stream_id = 0};
            require(hbfsim_register_device(context, input, words * sizeof(std::uint32_t), &range) == HBFSIM_OK,
                    "timing range registration failed");
        }
        CUmodule module = nullptr;
        const auto token = hbf ? begin_load(ptx.data(), ptx.size()) : 0;
        require(!hbf || token != 0, "launch gate rejected the transformed module");
        const auto loaded = cuModuleLoadDataEx(&module, ptx.c_str(), 0, nullptr, nullptr);
        if (hbf) end_load(token);
        driver(loaded, "load module");
        auto marker = [&](const char* name) {
            CUdeviceptr address = 0;
            std::size_t bytes = 0;
            driver(cuModuleGetGlobal(&address, &bytes, module, name), name);
            unsigned value = 0;
            driver(cuMemcpyDtoH(&value, address, sizeof(value)), name);
            return value;
        };
        require(marker("eq1_work_steps") == o.work_steps && marker("eq1_loads") == o.loads,
                "PTX build markers differ from --work-steps/--loads");
        const char* name = o.arm == "oracle_issue" ? "eq1_oracle_issue"
                         : o.arm == "oracle_deferred" ? "eq1_oracle_deferred" : "eq1_target";
        CUfunction kernel = nullptr;
        driver(cuModuleGetFunction(&kernel, module, name), "kernel lookup");
        std::uint32_t page_words = kPageWords, seed = 0x9e3779b9U;
        std::uint64_t latency_ns = static_cast<std::uint64_t>(std::llround(o.latency_us * 1000.0));
        void* target_args[] = {&input, &output, &records, &page_words, &seed};
        void* oracle_args[] = {&input, &output, &records, &page_words, &seed, &latency_ns};
        void** args = o.arm.rfind("oracle_", 0) == 0 ? oracle_args : target_args;
        json samples = json::array();
        std::vector<Eq1Record> host_records(total_threads);
        for (unsigned launch = 0; launch < o.warmups + o.samples; ++launch) {
            driver(cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, nullptr, args, nullptr), "launch");
            runtime(cudaDeviceSynchronize(), "synchronize");
            if (launch < o.warmups) continue;
            runtime(cudaMemcpy(host_records.data(), records, total_threads * sizeof(Eq1Record),
                               cudaMemcpyDeviceToHost), "copy records");
            std::vector<double> elapsed, work;
            for (std::size_t w = 0; w < total_warps; ++w) {
                const auto& r = host_records[w * 32];
                require(r.consumed_ns >= r.start_ns && r.work_end_ns >= r.work_begin_ns, "timer order");
                elapsed.push_back(static_cast<double>(r.consumed_ns - r.start_ns));
                work.push_back(static_cast<double>(r.work_end_ns - r.work_begin_ns));
            }
            samples.push_back({{"elapsed_ns_median", median(elapsed)},
                               {"elapsed_ns_max", *std::max_element(elapsed.begin(), elapsed.end())},
                               {"work_ns_median", median(work)}});
        }
        json result = {{"schema", "hbfsim.eq1_stall.v1"}, {"arm", o.arm},
                       {"latency_ns", o.arm == "native" ? 0 : latency_ns},
                       {"latency_target_us", o.latency_us}, {"t_ind_us", o.t_ind_us},
                       {"work_steps", o.work_steps}, {"loads_per_thread", o.loads},
                       {"warps_per_block", o.warps}, {"blocks", blocks}, {"grid", o.grid},
                       {"gpu", props.name}, {"ptx", o.ptx}, {"samples", samples}};
        if (hbf) {
            hbfsim_stats stats{};
            if (hbfsim_get_stats(context, &stats) == HBFSIM_OK) {
                result["hbfsim_stats"] = {{"requests_submitted", stats.requests_submitted},
                                          {"requests_completed", stats.requests_completed},
                                          {"fast_requests", stats.fast_requests},
                                          {"fast_modeled_ns", stats.fast_modeled_ns}};
            }
            result["transform_coverage"] = transform.value("coverage", json());
        }
        std::ofstream(o.output) << result.dump(1) << '\n';
        if (context) {
            hbfsim_unregister(context, input);
            hbfsim_context_destroy(context);
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "eq1_stall: %s\n", error.what());
        if (context) hbfsim_context_destroy(context);
        return 1;
    }
}
#endif  // !EQ1_KERNEL_ONLY
