#include <hbfsim/api.h>

#include <cuda_runtime_api.h>
#include <cuda.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

namespace {

struct Options {
    std::string pattern{"sequential"};
    std::string mode{"baseline"};
    std::string profile;
    std::string report_dir;
    std::string backing_dir{"/mnt/disk2"};
    std::string output;
    std::uint64_t bytes{8ULL << 20};
    std::uint64_t iterations{256};
    std::uint64_t seed{0};
    // Optional host prefetch (hbfsim_prefetch_async) of
    // [data + prefetch_offset, + prefetch_bytes) before the read kernel.
    std::uint64_t prefetch_offset{0};
    std::uint64_t prefetch_bytes{0};
    // capacity_fast only: before the timed kernel, read the first word of
    // pages [0, fill_pages) of fill_page_bytes each with the access kernel (one
    // thread, one page after the other), at most fill_chunk pages per launch,
    // so that the timed accesses miss into a full frame pool. Each fill launch
    // also measures the time of one miss (wall time minus the modeled time,
    // divided by its pages).
    std::uint64_t fill_pages{0};
    std::uint64_t fill_page_bytes{4096};
    std::uint64_t fill_chunk{8192};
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

std::uint64_t splitmix(std::uint64_t value)
{
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

__device__ std::uint64_t device_splitmix(std::uint64_t value)
{
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

__device__ std::uint64_t rotate_left(std::uint64_t value, unsigned shift)
{
    return (value << shift) | (value >> (64 - shift));
}

}  // namespace

extern "C" __global__ void hbf_access_kernel(
    std::uint64_t* data, const std::uint64_t* byte_offsets,
    std::uint64_t iterations, std::uint64_t seed, bool mixed_write,
    std::uint64_t* output)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    std::uint64_t checksum = device_splitmix(seed ^ 0x48424653494dULL);
    for (std::uint64_t index = 0; index < iterations; ++index) {
        const auto word = byte_offsets[index] / sizeof(std::uint64_t);
        auto value = data[word];
        if (mixed_write && (index & 1U) != 0) {
            value ^= device_splitmix(seed + index);
            data[word] = value;
        }
        checksum = rotate_left(checksum ^ (value + index), 13);
    }
    *output = checksum;
}

namespace {

std::uint64_t parse_unsigned(std::string_view value, const char* name)
{
    const std::string text(value);
    char* end = nullptr;
    errno = 0;
    const auto parsed = std::strtoull(text.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0') {
        fail(std::string("invalid ") + name);
    }
    return parsed;
}

Options parse_options(int argc, char** argv)
{
    Options result;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (index + 1 >= argc) {
            fail("missing value for " + argument);
        }
        const std::string value = argv[++index];
        if (argument == "--pattern") result.pattern = value;
        else if (argument == "--mode") result.mode = value;
        else if (argument == "--profile") result.profile = value;
        else if (argument == "--report-dir") result.report_dir = value;
        else if (argument == "--backing-dir") result.backing_dir = value;
        else if (argument == "--output") result.output = value;
        else if (argument == "--bytes") result.bytes = parse_unsigned(value, "bytes");
        else if (argument == "--iterations") result.iterations = parse_unsigned(value, "iterations");
        else if (argument == "--seed") result.seed = parse_unsigned(value, "seed");
        else if (argument == "--prefetch-offset")
            result.prefetch_offset = parse_unsigned(value, "prefetch offset");
        else if (argument == "--prefetch-bytes")
            result.prefetch_bytes = parse_unsigned(value, "prefetch bytes");
        else if (argument == "--fill-pages")
            result.fill_pages = parse_unsigned(value, "fill pages");
        else if (argument == "--fill-page-bytes")
            result.fill_page_bytes = parse_unsigned(value, "fill page bytes");
        else if (argument == "--fill-chunk")
            result.fill_chunk = parse_unsigned(value, "fill chunk");
        else fail("unknown option " + argument);
    }
    const std::unordered_set<std::string> patterns{
        "sequential", "random", "strided", "pointer_chase", "mixed_rw"};
    const std::unordered_set<std::string> modes{
        "baseline", "timing", "reference", "fast", "hybrid", "capacity",
        // capacity on the FAST path (include/hbfsim/fast_capacity.hpp):
        // run with HBFSIM_CAPACITY=1 and a settle profile; read-only
        "capacity_fast"};
    if (!patterns.contains(result.pattern) || !modes.contains(result.mode) ||
        result.bytes < sizeof(std::uint64_t) ||
        result.bytes % sizeof(std::uint64_t) != 0 ||
        result.iterations < 2 || result.profile.empty() ||
        result.report_dir.empty() || result.output.empty()) {
        fail("invalid benchmark configuration");
    }
    if (result.fill_pages != 0 &&
        (result.mode != "capacity_fast" || result.fill_chunk == 0 ||
         result.fill_page_bytes < sizeof(std::uint64_t) ||
         result.fill_page_bytes % sizeof(std::uint64_t) != 0 ||
         result.fill_pages > result.bytes / result.fill_page_bytes)) {
        fail("a fill needs capacity_fast and pages inside the range");
    }
    if (result.prefetch_bytes != 0 &&
        (result.mode == "baseline" || result.mode == "capacity" ||
         result.mode == "capacity_fast" ||
         result.prefetch_offset > result.bytes ||
         result.prefetch_bytes > result.bytes - result.prefetch_offset)) {
        fail("a prefetch needs a timing mode and a span inside the buffer");
    }
    return result;
}

std::vector<std::uint64_t> make_offsets(const Options& options)
{
    const auto words = options.bytes / sizeof(std::uint64_t);
    std::vector<std::uint64_t> offsets(options.iterations);
    offsets.front() = 0;
    offsets.back() = (words - 1) * sizeof(std::uint64_t);
    std::uint64_t state = options.seed;
    for (std::uint64_t index = 1; index + 1 < options.iterations; ++index) {
        std::uint64_t word = 0;
        if (options.pattern == "sequential") {
            word = index % words;
        } else if (options.pattern == "strided") {
            word = (index * 4099ULL) % words;
        } else if (options.pattern == "pointer_chase") {
            state = splitmix(state);
            word = state % words;
        } else {
            word = splitmix(options.seed + index) % words;
        }
        offsets[index] = word * sizeof(std::uint64_t);
    }
    return offsets;
}

std::unordered_map<std::uint64_t, std::uint64_t> initial_values(
    const Options& options, const std::vector<std::uint64_t>& offsets)
{
    std::unordered_map<std::uint64_t, std::uint64_t> values;
    for (const auto offset : offsets) {
        values.emplace(offset, splitmix(offset ^ options.seed));
    }
    return values;
}

std::uint64_t reference_checksum(
    const Options& options, const std::vector<std::uint64_t>& offsets,
    std::unordered_map<std::uint64_t, std::uint64_t> values)
{
    auto checksum = splitmix(options.seed ^ 0x48424653494dULL);
    for (std::uint64_t index = 0; index < options.iterations; ++index) {
        auto& value = values.at(offsets[index]);
        if (options.pattern == "mixed_rw" && (index & 1U) != 0) {
            value ^= splitmix(options.seed + index);
        }
        checksum = std::rotl(checksum ^ (value + index), 13);
    }
    return checksum;
}

std::string prepare_backing(
    const Options& options,
    const std::unordered_map<std::uint64_t, std::uint64_t>& values)
{
    std::filesystem::create_directories(options.backing_dir);
    std::string pattern = options.backing_dir + "/hbfsim-capacity-XXXXXX";
    std::vector<char> path(pattern.begin(), pattern.end());
    path.push_back('\0');
    const int descriptor = ::mkstemp(path.data());
    if (descriptor < 0) fail("mkstemp failed");
    if (::ftruncate(descriptor, static_cast<off_t>(options.bytes)) != 0) {
        ::close(descriptor);
        ::unlink(path.data());
        fail("sparse backing ftruncate failed");
    }
    for (const auto& [offset, value] : values) {
        if (::pwrite(descriptor, &value, sizeof(value),
                     static_cast<off_t>(offset)) != sizeof(value)) {
            ::close(descriptor);
            ::unlink(path.data());
            fail("sparse backing pwrite failed");
        }
    }
    if (::close(descriptor) != 0) {
        ::unlink(path.data());
        fail("sparse backing close failed");
    }
    return path.data();
}

void write_report(const Options& options, std::uint64_t checksum,
                  std::uint64_t baseline, std::uint64_t elapsed_ns,
                  std::uint64_t span, const hbfsim_stats& stats,
                  const std::vector<std::uint64_t>& fill_ns,
                  const std::vector<std::uint64_t>& fill_modeled_ns)
{
    std::ofstream output(options.output);
    if (!output) fail("cannot open benchmark output");
    output << "{\n"
           << "  \"schema_version\": 1,\n"
           << "  \"pattern\": \"" << options.pattern << "\",\n"
           << "  \"mode\": \"" << options.mode << "\",\n"
           << "  \"logical_bytes\": " << options.bytes << ",\n"
           << "  \"iterations\": " << options.iterations << ",\n"
           << "  \"seed\": " << options.seed << ",\n"
           << "  \"prefetch\": {\"offset\": " << options.prefetch_offset
           << ", \"bytes\": " << options.prefetch_bytes << "},\n"
           << "  \"access_span_bytes\": " << span << ",\n";
    if (options.fill_pages != 0) {
        output << "  \"fill\": {\"pages\": " << options.fill_pages
               << ", \"page_bytes\": " << options.fill_page_bytes
               << ", \"chunk\": " << options.fill_chunk << ", \"launch_ns\": [";
        for (std::size_t i = 0; i < fill_ns.size(); ++i) {
            output << (i == 0 ? "" : ", ") << fill_ns[i];
        }
        output << "], \"modeled_ns\": [";
        for (std::size_t i = 0; i < fill_modeled_ns.size(); ++i) {
            output << (i == 0 ? "" : ", ") << fill_modeled_ns[i];
        }
        output << "]},\n";
    }
    output
           << "  \"checksum\": " << checksum << ",\n"
           << "  \"baseline_checksum\": " << baseline << ",\n"
           << "  \"wall_ns\": " << elapsed_ns << ",\n"
           << "  \"requests\": {\"submitted\": "
           << stats.requests_submitted << ", \"completed\": "
           << stats.requests_completed << ", \"fast\": "
           << stats.fast_requests << ", \"reference\": "
           << stats.reference_requests << "},\n"
           << "  \"timing\": {\"modeled_ns\": "
           << stats.fast_modeled_ns << "},\n"
           << "  \"coverage\": {\"unsafe_launches\": 0}\n"
           << "}\n";
}

}  // namespace

int main(int argc, char** argv)
{
    std::string backing;
    hbfsim_context* context = nullptr;
    void* data = nullptr;
    std::uint64_t* device_offsets = nullptr;
    std::uint64_t* device_output = nullptr;
    CUmodule module = nullptr;
    try {
        const auto options = parse_options(argc, argv);
        const auto offsets = make_offsets(options);
        const auto values = initial_values(options, offsets);
        const auto expected = reference_checksum(options, offsets, values);
        cuda_check(cudaFree(nullptr), "initialize CUDA");

        const bool baseline_mode = options.mode == "baseline";
        hbfsim_options context_options{
            .profile_path = options.profile.c_str(),
            .report_dir = options.report_dir.c_str(),
            .mode = options.mode == "fast" || options.mode == "capacity_fast"
                        ? HBFSIM_MODEL_FAST
                  : options.mode == "hybrid" ? HBFSIM_MODEL_HYBRID
                                               : HBFSIM_MODEL_REFERENCE,
            .ring_capacity = 256,
            .request_timeout_ns = 30'000'000'000ULL,
        };
        if (!baseline_mode &&
            hbfsim_context_create(&context_options, &context) != HBFSIM_OK) {
            fail("hbfsim_context_create failed");
        }

        const bool capacity = options.mode == "capacity" || options.mode == "capacity_fast";
        if (capacity) {
            backing = prepare_backing(options, values);
            const hbfsim_range_options range{
                .mode = HBFSIM_RANGE_MODE_CAPACITY,
                .permissions = options.pattern == "mixed_rw"
                                   ? HBFSIM_RANGE_READ_WRITE
                                   : HBFSIM_RANGE_READ,
                .cache_policy = HBFSIM_CACHE_POLICY_NONE,
                .stream_id = 0,
            };
            if (hbfsim_map_file(context, backing.c_str(), 0, options.bytes,
                                &range, &data) != HBFSIM_OK) {
                fail("hbfsim_map_file failed");
            }
            // The backing store owns an open descriptor after mapping. Unlinking
            // makes the very large sparse validation object self-cleaning.
            ::unlink(backing.c_str());
            backing.clear();
        } else {
            cuda_check(cudaMalloc(&data, options.bytes), "cudaMalloc data");
            std::vector<std::uint64_t> host(options.bytes / sizeof(std::uint64_t));
            for (const auto& [offset, value] : values) {
                host[offset / sizeof(std::uint64_t)] = value;
            }
            cuda_check(cudaMemcpy(data, host.data(), options.bytes,
                                  cudaMemcpyHostToDevice), "initialize data");
            if (!baseline_mode) {
                const hbfsim_range_options range{
                    .mode = HBFSIM_RANGE_MODE_TIMING,
                    .permissions = HBFSIM_RANGE_READ_WRITE,
                    .cache_policy = HBFSIM_CACHE_POLICY_NONE,
                    .stream_id = 0,
                };
                if (hbfsim_register_device(context, data, options.bytes,
                                           &range) != HBFSIM_OK) {
                    fail("hbfsim_register_device failed");
                }
            }
        }

        cuda_check(cudaMalloc(&device_offsets,
                              offsets.size() * sizeof(std::uint64_t)),
                   "cudaMalloc offsets");
        cuda_check(cudaMemcpy(device_offsets, offsets.data(),
                              offsets.size() * sizeof(std::uint64_t),
                              cudaMemcpyHostToDevice), "copy offsets");
        cuda_check(cudaMalloc(&device_output, sizeof(std::uint64_t)),
                   "cudaMalloc output");
        std::ifstream ptx_input(HBFSIM_MICROBENCH_PTX_PATH,
                                std::ios::binary);
        if (!ptx_input) fail("cannot open microbenchmark PTX");
        const std::string ptx{std::istreambuf_iterator<char>(ptx_input), {}};
        driver_check(cuModuleLoadDataEx(&module, ptx.c_str(), 0, nullptr,
                                       nullptr), "cuModuleLoadDataEx");
        CUfunction function = nullptr;
        driver_check(cuModuleGetFunction(&function, module,
                                         "hbf_access_kernel"),
                     "cuModuleGetFunction");
        if (options.prefetch_bytes != 0) {
            using prefetch_type = int (*)(void*, std::size_t, cudaStream_t);
            const auto prefetch = reinterpret_cast<prefetch_type>(
                dlsym(RTLD_DEFAULT, "hbfsim_prefetch_async"));
            if (prefetch == nullptr) {
                fail("hbfsim_prefetch_async is not exported (launch gate not preloaded?)");
            }
            const int status = prefetch(
                static_cast<char*>(data) + options.prefetch_offset,
                options.prefetch_bytes, nullptr);
            if (status != 0) {
                fail("hbfsim_prefetch_async returned " + std::to_string(status));
            }
            cuda_check(cudaDeviceSynchronize(), "synchronize prefetch");
        }
        // Optional fill of the frame pool (capacity_fast): the access kernel
        // reads the first word of each page, at most fill_chunk distinct
        // pages per launch (a launch may not need more pages than there are
        // frames). Its checksum is not checked.
        std::vector<std::uint64_t> fill_ns, fill_modeled_ns;
        if (options.fill_pages != 0) {
            const auto chunk = std::min(options.fill_chunk, options.fill_pages);
            std::uint64_t* device_fill = nullptr;
            cuda_check(cudaMalloc(&device_fill, chunk * sizeof(std::uint64_t)),
                       "cudaMalloc fill offsets");
            std::vector<std::uint64_t> fill_offsets(chunk);
            for (std::uint64_t first = 0; first < options.fill_pages; first += chunk) {
                auto pages = std::min(chunk, options.fill_pages - first);
                for (std::uint64_t i = 0; i < pages; ++i) {
                    fill_offsets[i] = (first + i) * options.fill_page_bytes;
                }
                cuda_check(cudaMemcpy(device_fill, fill_offsets.data(),
                                      pages * sizeof(std::uint64_t), cudaMemcpyHostToDevice),
                           "copy fill offsets");
                hbfsim_stats fill_before{}, fill_after{};
                if (hbfsim_get_stats(context, &fill_before) != HBFSIM_OK) {
                    fail("hbfsim_get_stats failed");
                }
                auto fill_seed = options.seed;
                bool fill_write = false;
                void* fill_arguments[]{&data, &device_fill, &pages, &fill_seed,
                                       &fill_write, &device_output};
                const auto fill_begin = std::chrono::steady_clock::now();
                driver_check(cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, nullptr,
                                            fill_arguments, nullptr),
                             "cuLaunchKernel hbf_access_kernel (fill)");
                cuda_check(cudaDeviceSynchronize(), "synchronize fill");
                fill_ns.push_back(static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - fill_begin).count()));
                if (hbfsim_get_stats(context, &fill_after) != HBFSIM_OK) {
                    fail("hbfsim_get_stats failed");
                }
                fill_modeled_ns.push_back(fill_after.fast_modeled_ns - fill_before.fast_modeled_ns);
                std::fprintf(stderr, "hbf_microbench: fill launch %zu: %llu pages, %llu ns, modeled %llu ns\n",
                             fill_ns.size(), static_cast<unsigned long long>(pages),
                             static_cast<unsigned long long>(fill_ns.back()),
                             static_cast<unsigned long long>(fill_modeled_ns.back()));
            }
            cuda_check(cudaFree(device_fill), "cudaFree fill offsets");
        }
        auto iterations = options.iterations;
        auto seed = options.seed;
        bool mixed_write = options.pattern == "mixed_rw";
        void* arguments[]{&data, &device_offsets, &iterations, &seed,
                          &mixed_write, &device_output};
        const auto begin = std::chrono::steady_clock::now();
        driver_check(cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, nullptr,
                                    arguments, nullptr),
                     "cuLaunchKernel hbf_access_kernel");
        cuda_check(cudaDeviceSynchronize(), "synchronize hbf_access_kernel");
        const auto end = std::chrono::steady_clock::now();
        std::uint64_t checksum = 0;
        cuda_check(cudaMemcpy(&checksum, device_output, sizeof(checksum),
                              cudaMemcpyDeviceToHost), "copy checksum");
        hbfsim_stats stats{};
        if (context != nullptr && hbfsim_get_stats(context, &stats) != HBFSIM_OK) {
            fail("hbfsim_get_stats failed");
        }
        if (capacity && hbfsim_flush(context) != HBFSIM_OK) {
            fail("hbfsim_flush failed");
        }
        if (checksum != expected) fail("GPU checksum differs from CPU reference");
        const auto span = *std::max_element(offsets.begin(), offsets.end()) -
                          *std::min_element(offsets.begin(), offsets.end()) + 8;
        write_report(options, checksum, expected,
                     std::chrono::duration_cast<std::chrono::nanoseconds>(
                     end - begin).count(), span, stats, fill_ns, fill_modeled_ns);

        driver_check(cuModuleUnload(module), "cuModuleUnload");
        module = nullptr;

        cuda_check(cudaFree(device_output), "cudaFree output");
        device_output = nullptr;
        cuda_check(cudaFree(device_offsets), "cudaFree offsets");
        device_offsets = nullptr;
        if (capacity) {
            if (hbfsim_unregister(context, data) != HBFSIM_OK) {
                fail("hbfsim_unregister failed");
            }
            hbfsim_context_destroy(context);
            context = nullptr;
        } else if (context != nullptr) {
            hbfsim_context_destroy(context);
            context = nullptr;
            cuda_check(cudaFree(data), "cudaFree data");
        } else {
            cuda_check(cudaFree(data), "cudaFree data");
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "hbf_microbench: %s\n", error.what());
        if (!backing.empty()) ::unlink(backing.c_str());
        if (module != nullptr) (void)cuModuleUnload(module);
        if (context != nullptr) hbfsim_context_destroy(context);
        if (device_output != nullptr) (void)cudaFree(device_output);
        if (device_offsets != nullptr) (void)cudaFree(device_offsets);
        return 1;
    }
}