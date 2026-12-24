// hbfsim_prefetch_async through the launch gate on the fake driver.
// usage: prefetch_entry_test <launch-gate.so> <work-dir>
//
// Requirement: the gate exports hbfsim_prefetch_async(ptr, bytes, stream).
// With a timing owner active in the current context and [ptr, ptr + bytes)
// inside one registered range, it launches exactly one warp-sized kernel on
// the caller's stream (arguments: address, bytes) from a module that is bound
// through the timing-binding flow (control alias and generation written), and
// returns 0. Otherwise it returns non-zero and launches nothing.
#include <cuda.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>

#include <hbfsim/launch_gate_abi.hpp>
#include <hbfsim/prefetch.h>

extern "C" {
void fakeCudaSetCurrentDomain(std::uintptr_t context, int device);
int fakeCudaLaunchCount();
std::uint64_t fakeCudaControlAlias();
std::uint64_t fakeCudaControlGeneration();
int fakeCudaModuleLoadCount();
void fakeCudaCaptureLaunchArguments(int count);
int fakeCudaLastLaunch(void** function, unsigned int* grid, unsigned int* block,
                       void** stream, std::uint64_t* arguments, int capacity);
const char* fakeCudaLastFunctionName();
}

namespace {

int failures = 0;

void check(bool condition, const char* expression, int line)
{
    if (!condition) {
        std::cerr << "prefetch_entry CHECK failed at line " << line << ": "
                  << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

int publish_ok(void*) noexcept { return 0; }

constexpr std::uintptr_t kOwner = 0xA11CE;
constexpr std::uintptr_t kContext = 0xCA00;
constexpr int kDevice = 3;
constexpr std::uintptr_t kRangeBegin = 0x40000000;
constexpr std::uintptr_t kRangeEnd = kRangeBegin + (1u << 20);

int child()
{
    using prefetch_type = int (*)(void*, std::size_t, struct CUstream_st*);
    auto prefetch = reinterpret_cast<prefetch_type>(
        dlsym(RTLD_DEFAULT, "hbfsim_prefetch_async"));
    auto get_api = reinterpret_cast<hbfsim::LaunchGateGetApi>(
        dlsym(RTLD_DEFAULT, "hbfsim_launch_gate_get_api"));
    using routed_type = int (*)(void*, std::size_t, unsigned, const int*, unsigned, CUstream_st*);
    auto routed = reinterpret_cast<routed_type>(dlsym(RTLD_DEFAULT, "hbfsim_prefetch_routed_async"));
    CHECK(routed != nullptr);
    if (!routed) return 1;
    CHECK(prefetch != nullptr);
    CHECK(get_api != nullptr);
    if (prefetch == nullptr || get_api == nullptr) return 1;
    const auto* api = static_cast<const hbfsim::LaunchGateApiV3*>(
        get_api(hbfsim::kLaunchGateAbiVersion));
    CHECK(api != nullptr);
    if (api == nullptr) return 1;
    fakeCudaCaptureLaunchArguments(2);
    auto* stream = reinterpret_cast<struct CUstream_st*>(0x5EA);
    auto* inside = reinterpret_cast<void*>(kRangeBegin + 8192);

    // No current CUDA context: refused, nothing launched or loaded.
    fakeCudaSetCurrentDomain(0, -1);
    int launches = fakeCudaLaunchCount();
    CHECK(prefetch(inside, 4096, stream) == HBFSIM_PREFETCH_NO_CONTEXT);
    CHECK(fakeCudaLaunchCount() == launches);
    CHECK(fakeCudaModuleLoadCount() == 0);

    // A context, but no timing owner active in it.
    fakeCudaSetCurrentDomain(kContext, kDevice);
    CHECK(prefetch(inside, 4096, stream) == HBFSIM_PREFETCH_NOT_BOUND);
    CHECK(fakeCudaLaunchCount() == launches);

    // Owner active; range not yet registered.
    std::uint64_t control_word = 0;
    const auto alias = reinterpret_cast<std::uintptr_t>(&control_word);
    std::uint64_t generation = 0;
    CHECK(api->activate(kOwner, alias, kContext, kDevice, &generation) == 0);
    CHECK(generation != 0);
    CHECK(prefetch(inside, 4096, stream) == HBFSIM_PREFETCH_OUTSIDE_RANGE);
    CHECK(fakeCudaLaunchCount() == launches);

    CHECK(api->register_range_with_policy(kOwner, generation, kRangeBegin,
              kRangeEnd, hbfsim::LaunchGateRangePolicy::TimingBacked,
              publish_ok, nullptr) == 0);

    // Arguments.
    CHECK(prefetch(nullptr, 4096, stream) == HBFSIM_PREFETCH_INVALID_ARGUMENT);
    CHECK(prefetch(inside, 0, stream) == HBFSIM_PREFETCH_INVALID_ARGUMENT);
    CHECK(prefetch(reinterpret_cast<void*>(UINTPTR_MAX - 16), 4096, stream) ==
          HBFSIM_PREFETCH_INVALID_ARGUMENT);
    CHECK(fakeCudaLaunchCount() == launches);

    // Outside every range, and straddling the end of the range.
    CHECK(prefetch(reinterpret_cast<void*>(kRangeEnd + 4096), 4096, stream) ==
          HBFSIM_PREFETCH_OUTSIDE_RANGE);
    CHECK(prefetch(reinterpret_cast<void*>(kRangeEnd - 4096), 8192, stream) ==
          HBFSIM_PREFETCH_OUTSIDE_RANGE);
    CHECK(fakeCudaLaunchCount() == launches);
    CHECK(fakeCudaModuleLoadCount() == 0);

#if defined(HBFSIM_TEST_PREFETCH_PTX_ABSENT)
    // The gate was built without the prefetch kernel: a valid call is
    // refused as unavailable and nothing is loaded or launched.
    CHECK(prefetch(inside, 4096, stream) == HBFSIM_PREFETCH_UNAVAILABLE);
    CHECK(fakeCudaLaunchCount() == launches);
    CHECK(fakeCudaModuleLoadCount() == 0);
    const int prefetch_launches = 0;
#else
    // A registered span: one kernel, one warp, on the given stream.
    CHECK(prefetch(inside, 4096, stream) == HBFSIM_PREFETCH_OK);
    CHECK(fakeCudaLaunchCount() == launches + 1);
    CHECK(fakeCudaModuleLoadCount() == 1);
    void* function = nullptr;
    void* launched_stream = nullptr;
    unsigned int grid[3]{}, block[3]{};
    std::uint64_t arguments[2]{};
    CHECK(fakeCudaLastLaunch(&function, grid, block, &launched_stream,
                             arguments, 2) == 2);
    CHECK(function != nullptr);
    CHECK(launched_stream == stream);
    CHECK(grid[0] == 1 && grid[1] == 1 && grid[2] == 1);
    CHECK(block[0] == 32 && block[1] == 1 && block[2] == 1);
    CHECK(arguments[0] == kRangeBegin + 8192);
    CHECK(arguments[1] == 4096);
    const char* name = fakeCudaLastFunctionName();
    CHECK(name != nullptr && std::strcmp(name, "__hbfsim_prefetch_kernel_v1") == 0);
    const auto plain_function = function;
    // The module rides the timing-binding flow: alias and generation written.
    CHECK(fakeCudaControlAlias() == alias);
    CHECK(fakeCudaControlGeneration() == generation);

    // The whole range is one span; a second call reuses the loaded module.
    CHECK(prefetch(reinterpret_cast<void*>(kRangeBegin), kRangeEnd - kRangeBegin,
                   nullptr) == HBFSIM_PREFETCH_OK);
    CHECK(fakeCudaLaunchCount() == launches + 2);
    CHECK(fakeCudaModuleLoadCount() == 1);
    CHECK(fakeCudaLastLaunch(&function, grid, block, &launched_stream,
                             arguments, 2) == 2);
    CHECK(function == plain_function);
    CHECK(launched_stream == nullptr);
    CHECK(arguments[1] == kRangeEnd - kRangeBegin);
    const auto* ids = reinterpret_cast<const int*>(0x70000000);
    CHECK(routed(inside, 4096, 2, nullptr, 1, stream) == HBFSIM_PREFETCH_INVALID_ARGUMENT);
    CHECK(routed(inside, 4096, 256, ids, 1, stream) == HBFSIM_PREFETCH_OUTSIDE_RANGE);
    CHECK(routed(inside, 4096, 2, ids, 1, stream) == HBFSIM_PREFETCH_OK);
    CHECK(fakeCudaLastLaunch(&function, grid, block, &launched_stream,
                             arguments, 2) == 2);
    CHECK(function != nullptr && function != plain_function);
    const char* routed_name = fakeCudaLastFunctionName();
    CHECK(routed_name != nullptr && std::strcmp(routed_name, "__hbfsim_prefetch_routed_v1") == 0);
    CHECK(launched_stream == stream && grid[0] == 1 && grid[1] == 1 && block[0] == 512);
    CHECK(arguments[0] == kRangeBegin + 8192 && arguments[1] == 4096);
    // Two matrices of the same rows: one launch for both. Each lies in one
    // registered range, and the second is either whole or absent.
    using rows_type = int (*)(void*, std::size_t, void*, std::size_t, unsigned, const int*, unsigned,
                              CUstream_st*);
    auto two = reinterpret_cast<rows_type>(dlsym(RTLD_DEFAULT, "hbfsim_prefetch_rows_async"));
    CHECK(two != nullptr);
    if (!two) return 1;
    auto* second = reinterpret_cast<void*>(kRangeBegin + 65536);
    CHECK(two(inside, 4096, second, 0, 2, ids, 1, stream) == HBFSIM_PREFETCH_INVALID_ARGUMENT);
    CHECK(two(inside, 4096, nullptr, 4096, 2, ids, 1, stream) == HBFSIM_PREFETCH_INVALID_ARGUMENT);
    CHECK(two(inside, 4096, reinterpret_cast<void*>(kRangeEnd - 4096), 4096, 2, ids, 1, stream) ==
          HBFSIM_PREFETCH_OUTSIDE_RANGE);
    CHECK(two(inside, 4096, second, 8192, 2, ids, 1, stream) == HBFSIM_PREFETCH_OK);
    CHECK(std::strcmp(fakeCudaLastFunctionName(), "__hbfsim_prefetch_routed_v1") == 0);
    // Router scores instead of indices: the kernel picks each token's rows.
    using best_type = int (*)(void*, std::size_t, void*, std::size_t, unsigned, const void*, unsigned,
                              unsigned, CUstream_st*);
    auto best = reinterpret_cast<best_type>(dlsym(RTLD_DEFAULT, "hbfsim_prefetch_best_rows_async"));
    CHECK(best != nullptr);
    if (!best) return 1;
    CHECK(best(inside, 4096, second, 8192, 2, ids, 1, 0, stream) == HBFSIM_PREFETCH_INVALID_ARGUMENT);
    CHECK(best(inside, 4096, second, 8192, 2, ids, 1, 3, stream) == HBFSIM_PREFETCH_INVALID_ARGUMENT);
    CHECK(best(inside, 4096, second, 8192, 2, ids, 1, 1, stream) == HBFSIM_PREFETCH_OK);
    const int prefetch_launches = 5;
#endif

    // After the owner retires, the module's alias is cleared and calls fail.
    std::uintptr_t token = 0;
    CHECK(api->begin_retire(kOwner, generation, &token) == 0);
    CHECK(api->invalidate_retire(token) == 0);
    CHECK(api->finish_retire(token) == 0);
    CHECK(fakeCudaControlAlias() == 0);
    CHECK(prefetch(inside, 4096, stream) == HBFSIM_PREFETCH_NOT_BOUND);
    CHECK(fakeCudaLaunchCount() == launches + prefetch_launches);

    if (failures != 0) return 1;
    std::cout << "prefetch_entry: all checks passed\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    if (std::getenv("HBFSIM_PREFETCH_ENTRY_CHILD") != nullptr) return child();
    if (argc != 3) {
        std::cerr << "usage: " << argv[0] << " <launch-gate.so> <work-dir>\n";
        return 2;
    }
    const std::filesystem::path directory = argv[2];
    std::filesystem::create_directories(directory);
    std::string preload = std::filesystem::absolute(argv[1]).string();
    if (const char* existing = std::getenv("LD_PRELOAD"); existing && *existing) {
        preload += ":";
        preload += existing;
    }
    ::setenv("LD_PRELOAD", preload.c_str(), 1);
    ::setenv("HBFSIM_PREFETCH_ENTRY_CHILD", "1", 1);
    ::unsetenv("HBFSIM_PASS_MANIFEST_PATH");
    ::setenv("HBFSIM_COVERAGE_PATH", (directory / "coverage.jsonl").c_str(), 1);
    ::execv("/proc/self/exe", argv);
    std::perror("execv");
    return 2;
}
