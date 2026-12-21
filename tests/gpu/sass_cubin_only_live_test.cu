// Host half of tests/gpu/sass_cubin_only_live_test.py.
//
// Loads a cubin (no PTX) with the Module or Library API, registers the input buffer as
// an HBF timing range and launches hbfsim_cubin_copy(out, in, n) with
// cuLaunchKernel. Writes a JSON report: the SHA-256 of the output bytes, the
// HBF statistics and wait counters, and the launch result.
//   sass_cubin_only_live_test --cubin K --output R.json [--profile P --report-dir D | --baseline]
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <openssl/sha.h>

#include <hbfsim/api.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kBlocks = 256;
constexpr unsigned kElements = kThreads * kBlocks;

std::string hex_sha256(const void* data, std::size_t size)
{
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(static_cast<const unsigned char*>(data), size, digest);
    static const char* digits = "0123456789abcdef";
    std::string out;
    for (auto byte : digest) {
        out += digits[byte >> 4];
        out += digits[byte & 15];
    }
    return out;
}

void cuda_check(cudaError_t status, const char* what)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

}  // namespace

int main(int argc, char** argv)
{
    std::string cubin_path, output_path, profile, report_dir;
    bool baseline = false, library = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--cubin") cubin_path = value();
        else if (arg == "--output") output_path = value();
        else if (arg == "--profile") profile = value();
        else if (arg == "--report-dir") report_dir = value();
        else if (arg == "--library") library = true;
        else if (arg == "--baseline") baseline = true;
        else { std::fprintf(stderr, "unknown argument %s\n", arg.c_str()); return 64; }
    }
    hbfsim_context* context = nullptr;
    try {
        if (cubin_path.empty() || output_path.empty() || (!baseline && profile.empty()))
            throw std::runtime_error("need --cubin, --output and --profile or --baseline");
        std::ifstream input(cubin_path, std::ios::binary);
        if (!input) throw std::runtime_error("cannot open " + cubin_path);
        const std::vector<char> image{std::istreambuf_iterator<char>(input), {}};
        cuda_check(cudaFree(nullptr), "initialize CUDA");
        if (!baseline) {
            hbfsim_options options{
                .profile_path = profile.c_str(),
                .report_dir = report_dir.c_str(),
                .mode = HBFSIM_MODEL_FAST,
                .ring_capacity = 256,
                .request_timeout_ns = 30'000'000'000ULL,
            };
            if (hbfsim_context_create(&options, &context) != HBFSIM_OK)
                throw std::runtime_error("hbfsim_context_create failed");
        }
        std::vector<std::uint32_t> host_in(kElements);
        for (unsigned i = 0; i < kElements; ++i)
            host_in[i] = i * 2654435761u ^ 0x5bd1e995u;
        void* in = nullptr;
        void* out = nullptr;
        cuda_check(cudaMalloc(&in, kElements * 4), "cudaMalloc in");
        cuda_check(cudaMalloc(&out, kElements * 4), "cudaMalloc out");
        cuda_check(cudaMemcpy(in, host_in.data(), kElements * 4, cudaMemcpyHostToDevice), "copy in");
        cuda_check(cudaMemset(out, 0, kElements * 4), "clear out");
        if (context != nullptr) {
            const hbfsim_range_options range{
                .mode = HBFSIM_RANGE_MODE_TIMING,
                .permissions = HBFSIM_RANGE_READ,
                .cache_policy = HBFSIM_CACHE_POLICY_NONE,
                .stream_id = 0,
            };
            if (hbfsim_register_device(context, in, kElements * 4, &range) != HBFSIM_OK)
                throw std::runtime_error("hbfsim_register_device failed");
        }
        hbfsim_wait_stats wait_before{};
        if (context != nullptr) (void)hbfsim_get_wait_stats(context, &wait_before);
        const char* name = "hbfsim_cubin_copy";
        unsigned n = kElements;
        void* arguments[]{&out, &in, &n};
        auto launch_copy = [&](CUfunction function) {
            return cuLaunchKernel(function, kBlocks, 1, 1, kThreads, 1, 1, 0,
                                  nullptr, arguments, nullptr);
        };
        CUresult launch = CUDA_SUCCESS;
        std::uint64_t first_requests = 0;
        CUmodule module = nullptr;
        CUfunction function = nullptr;
        if (library) {
            // A CUkernel can be launched directly or resolved in the current context.
            // Reload between calls so a stale binding cannot satisfy both launches.
            for (int pass = 0; pass < 2 && launch == CUDA_SUCCESS; ++pass) {
                CUlibrary lib = nullptr;
                CUkernel kernel = nullptr;
                if (cuLibraryLoadData(&lib, image.data(), nullptr, nullptr, 0,
                                      nullptr, nullptr, 0) != CUDA_SUCCESS ||
                    cuLibraryGetKernel(&kernel, lib, name) != CUDA_SUCCESS)
                    throw std::runtime_error("library load or kernel lookup failed");
                if (pass == 0) {
                    // Libraries can use the driver handle instead of the process-global symbol.
                    void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
                    auto direct = driver ? reinterpret_cast<decltype(&cuLaunchKernel)>(
                        dlsym(driver, "cuLaunchKernel")) : nullptr;
                    if (!direct) throw std::runtime_error("cuLaunchKernel unavailable");
                    launch = direct(reinterpret_cast<CUfunction>(kernel), kBlocks, 1, 1,
                                    kThreads, 1, 1, 0, nullptr, arguments, nullptr);
                    dlclose(driver);
                } else {
                    if (cuKernelGetFunction(&function, kernel) != CUDA_SUCCESS)
                        throw std::runtime_error("cuKernelGetFunction failed");
                    CUlaunchConfig cfg{};
                    cfg.gridDimX = kBlocks;
                    cfg.blockDimX = kThreads;
                    cfg.gridDimY = cfg.gridDimZ = cfg.blockDimY = cfg.blockDimZ = 1;
                    launch = cuLaunchKernelEx(&cfg, function, arguments, nullptr);
                }
                cuda_check(cudaDeviceSynchronize(), "library kernel");
                if (cuLibraryUnload(lib) != CUDA_SUCCESS)
                    throw std::runtime_error("cuLibraryUnload failed");
                if (pass == 0 && launch == CUDA_SUCCESS) {
                    hbfsim_stats partial{};
                    if (context) (void)hbfsim_get_stats(context, &partial);
                    first_requests = partial.fast_requests;
                    std::vector<std::uint32_t> first(kElements);
                    cuda_check(cudaMemcpy(first.data(), out, kElements * 4, cudaMemcpyDeviceToHost), "first copy");
                    for (unsigned i = 0; i < kElements; ++i)
                        if (first[i] != host_in[i] + 0x9e3779b9u)
                            throw std::runtime_error("direct CUkernel output differs");
                    cuda_check(cudaMemset(out, 0, kElements * 4), "clear before reload");
                }
            }
        } else {
            if (cuModuleLoadData(&module, image.data()) != CUDA_SUCCESS ||
                cuModuleGetFunction(&function, module, name) != CUDA_SUCCESS)
                throw std::runtime_error("module load or function lookup failed");
            launch = launch_copy(function);
        }
        const cudaError_t sync = cudaDeviceSynchronize();
        std::vector<std::uint32_t> host_out(kElements);
        cuda_check(cudaMemcpy(host_out.data(), out, kElements * 4, cudaMemcpyDeviceToHost), "copy out");
        hbfsim_stats stats{};
        hbfsim_wait_stats wait_after{};
        if (context != nullptr) {
            (void)hbfsim_get_stats(context, &stats);
            (void)hbfsim_get_wait_stats(context, &wait_after);
        }
        std::uint32_t mismatches = 0;
        for (unsigned i = 0; i < kElements; ++i)
            mismatches += host_out[i] != host_in[i] + 0x9e3779b9u;
        std::ofstream report(output_path);
        report << "{\"launch_result\": " << static_cast<int>(launch)
               << ", \"sync_result\": " << static_cast<int>(sync)
               << ", \"out_sha256\": \"" << hex_sha256(host_out.data(), kElements * 4) << "\""
               << ", \"mismatches_vs_cpu\": " << mismatches
               << ", \"first_requests\": " << first_requests
               << ", \"fast_requests\": " << stats.fast_requests
               << ", \"fast_modeled_ns\": " << stats.fast_modeled_ns
               << ", \"requests_completed\": " << stats.requests_completed
               << ", \"wait_events\": " << (wait_after.wait_events - wait_before.wait_events)
               << ", \"charged_wait_ns\": " << (wait_after.charged_wait_ns - wait_before.charged_wait_ns)
               << ", \"realized_wait_ns\": " << (wait_after.realized_wait_ns - wait_before.realized_wait_ns)
               << "}\n";
        if (module) (void)cuModuleUnload(module);
        if (context != nullptr) {
            hbfsim_context_destroy(context);
            context = nullptr;
        }
        cudaFree(in);
        cudaFree(out);
        return launch == CUDA_SUCCESS && sync == cudaSuccess ? 0 : 3;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "sass_cubin_only_live_test: %s\n", error.what());
        if (context != nullptr) hbfsim_context_destroy(context);
        return 1;
    }
}
