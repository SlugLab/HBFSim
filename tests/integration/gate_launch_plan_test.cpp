// The launch gate remembers its decision on a kernel instead of inspecting
// every launch. A remembered decision must be the one the full inspection
// would reach: it follows the pointer arguments of each launch and is dropped
// when ranges, the instrumentation policy or the timing owner change. And a
// remembered launch makes no system call and reads no environment variable.
// Fake driver, no GPU.
//
// usage: gate_launch_plan_test <launch-gate.so> <work-dir>
#include <cuda.h>
#include <dlfcn.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include <hbfsim/launch_gate_abi.hpp>

extern "C" {
void fakeCudaSetCurrentDomain(std::uintptr_t context, int device);
int fakeCudaLaunchCount();
extern char** environ;
}

// The executable's definitions come before libc's for the gate as well.
std::atomic<long> system_calls{0};
std::atomic<long> environment_reads{0};

extern "C" int flock(int fd, int operation) noexcept
{
    ++system_calls;
    return static_cast<int>(::syscall(SYS_flock, fd, operation));
}
extern "C" ssize_t write(int fd, const void* data, size_t bytes)
{
    ++system_calls;
    return ::syscall(SYS_write, fd, data, bytes);
}
extern "C" char* getenv(const char* name) noexcept
{
    ++environment_reads;
    const auto length = std::strlen(name);
    for (char** entry = environ; entry != nullptr && *entry != nullptr; ++entry)
        if (std::strncmp(*entry, name, length) == 0 && (*entry)[length] == '=')
            return *entry + length + 1;
    return nullptr;
}

namespace {

int failures = 0;

void check(bool condition, const char* expression, int line)
{
    if (!condition) {
        std::cerr << "gate_launch_plan CHECK failed at line " << line << ": "
                  << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

int publish_ok(void*) noexcept { return 0; }

constexpr std::uintptr_t kOwner = 0xA11CE;
constexpr std::uintptr_t kContext = 0xCA00;
constexpr int kDevice = 3;
constexpr std::uintptr_t kBegin = 0x40000000;
constexpr std::uintptr_t kEnd = kBegin + (1u << 20);

CUresult launch(std::uintptr_t pointer)
{
    void* parameters[] = {&pointer};
    return cuLaunchKernel(reinterpret_cast<CUfunction>(0x5000), 2, 1, 1, 1, 1, 1,
                          0, nullptr, parameters, nullptr);
}

std::vector<std::string> records()
{
    reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "hbfsim_coverage_flush_v1"))();
    std::ifstream input(std::getenv("HBFSIM_COVERAGE_PATH"));
    std::vector<std::string> lines;
    for (std::string line; std::getline(input, line);) lines.push_back(line);
    return lines;
}

bool has(const std::string& line, const std::string& text)
{
    return line.find(text) != std::string::npos;
}

int child()
{
    const auto* api = static_cast<const hbfsim::LaunchGateApiV3*>(
        reinterpret_cast<hbfsim::LaunchGateGetApi>(
            dlsym(RTLD_DEFAULT, "hbfsim_launch_gate_get_api"))(
            hbfsim::kLaunchGateAbiVersion));
    CHECK(api != nullptr);
    if (api == nullptr) return 1;
    fakeCudaSetCurrentDomain(kContext, kDevice);
    CUmodule module = nullptr;
    CHECK(cuModuleLoadDataEx(&module, "plain-module", 0, nullptr, nullptr) == CUDA_SUCCESS);

    // No range: everything runs, whatever the pointer.
    for (int i = 0; i < 3; ++i) CHECK(launch(kBegin) == CUDA_SUCCESS);

    std::uint64_t control_word = 0;
    std::uint64_t generation = 0;
    const auto alias = reinterpret_cast<std::uintptr_t>(&control_word);
    CHECK(api->activate(kOwner, alias, kContext, kDevice, &generation) == 0);

    // A strict range: the kernel is remembered as harmless outside of it and
    // still refused, every time, with a pointer inside. An uninstrumented
    // kernel inside the range is what the gate exists to refuse.
    CHECK(api->register_range_with_policy(kOwner, generation, kBegin, kEnd,
              hbfsim::LaunchGateRangePolicy::LegacyStrict, publish_ok, nullptr) == 0);
    int before = fakeCudaLaunchCount();
    for (int i = 0; i < 3; ++i) {
        CHECK(launch(kEnd) == CUDA_SUCCESS);
        CHECK(launch(kBegin - 1) == CUDA_SUCCESS);
        CHECK(launch(kBegin) == CUDA_ERROR_NOT_SUPPORTED);
        CHECK(launch(kEnd - 1) == CUDA_ERROR_NOT_SUPPORTED);
    }
    CHECK(fakeCudaLaunchCount() == before + 6);
    CHECK(api->unregister_range(kOwner, generation, kBegin, kEnd, publish_ok,
                                nullptr) == 0);
    CHECK(launch(kBegin) == CUDA_SUCCESS);
    CHECK(launch(kBegin) == CUDA_SUCCESS);

    // Retirement and a new owner with a timing-backed range: allowed but not
    // modeled, and the record of a remembered launch is the inspected one.
    std::uintptr_t token = 0;
    CHECK(api->begin_retire(kOwner, generation, &token) == 0);
    CHECK(api->invalidate_retire(token) == 0);
    CHECK(api->finish_retire(token) == 0);
    CHECK(launch(kBegin) == CUDA_SUCCESS);
    const auto retired = records().size();
    CHECK(api->activate(kOwner, alias, kContext, kDevice, &generation) == 0);
    CHECK(api->register_range_with_policy(kOwner, generation, kBegin, kEnd,
              hbfsim::LaunchGateRangePolicy::TimingBacked, publish_ok, nullptr) == 0);
    for (unsigned i = 0; i < 4; ++i) CHECK(launch(kBegin + 64 * i) == CUDA_SUCCESS);
    CHECK(launch(kEnd + 64) == CUDA_SUCCESS);
    auto lines = records();
    CHECK(lines.size() == retired + 5);
    if (lines.size() == retired + 5) {
        for (unsigned i = 0; i < 4; ++i) {
            const auto& line = lines[retired + i];
            CHECK(has(line, "\"opaque_unmodeled\":true"));
            CHECK(has(line, "\"reason\":\"opaque_unmodeled_timing\""));
        }
        CHECK(has(lines.back(), "{\"address\":0,"));
        CHECK(has(lines.back(), "\"reason\":\"allowed\""));
        CHECK(lines[retired] == lines[retired + 1] && lines[retired] == lines[retired + 3]);
    }

    // The policy set while the process runs applies to the next launch.
    CHECK(::setenv("HBFSIM_INSTRUMENTATION_POLICY", "strict", 1) == 0);
    CHECK(launch(kBegin) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(launch(kEnd + 64) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(::setenv("HBFSIM_INSTRUMENTATION_POLICY", "partial", 1) == 0);
    CHECK(launch(kBegin) == CUDA_SUCCESS);
    CHECK(::unsetenv("HBFSIM_INSTRUMENTATION_POLICY") == 0);
    CHECK(launch(kBegin) == CUDA_SUCCESS);

    // Another thread keeps its own decisions.
    std::thread([] {
        CHECK(launch(kBegin) == CUDA_SUCCESS);
        CHECK(launch(kEnd) == CUDA_SUCCESS);
    }).join();

    // Cost of remembered launches.
    CHECK(launch(kEnd + 64) == CUDA_SUCCESS);
    const long calls = system_calls.load(), reads = environment_reads.load();
    constexpr int kLaunches = 100;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kLaunches; ++i) launch(i % 2 ? kBegin + i : kEnd + i);
    const std::chrono::duration<double, std::nano> spent =
        std::chrono::steady_clock::now() - start;
    std::cout << "gate_launch_plan: " << kLaunches << " remembered launches: "
              << system_calls.load() - calls << " write/flock, "
              << environment_reads.load() - reads << " getenv, "
              << spent.count() / kLaunches << " ns each\n";
    CHECK(environment_reads.load() == reads);
    CHECK(system_calls.load() == calls);
    CHECK(records().size() == lines.size() + 7 + kLaunches);

    // A module unloaded through the gate takes its decisions along.
    CHECK(cuModuleUnload(module) == CUDA_SUCCESS);
    CHECK(launch(kBegin) == CUDA_SUCCESS);  // unknown kernel, timing-backed range
    if (failures != 0) return 1;
    std::cout << "gate_launch_plan: all checks passed\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    if (std::getenv("HBFSIM_LAUNCH_PLAN_CHILD") != nullptr) return child();
    if (argc != 3) {
        std::cerr << "usage: " << argv[0] << " <launch-gate.so> <work-dir>\n";
        return 2;
    }
    const std::filesystem::path directory = argv[2];
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    std::string preload = std::filesystem::absolute(argv[1]).string();
    if (const char* existing = std::getenv("LD_PRELOAD"); existing && *existing) {
        preload += ":";
        preload += existing;
    }
    ::setenv("LD_PRELOAD", preload.c_str(), 1);
    ::setenv("HBFSIM_LAUNCH_PLAN_CHILD", "1", 1);
    ::unsetenv("HBFSIM_PASS_MANIFEST_PATH");
    ::unsetenv("HBFSIM_INSTRUMENTATION_POLICY");
    ::unsetenv("HBFSIM_COVERAGE_SYNC");
    ::setenv("HBFSIM_COVERAGE_PATH", (directory / "coverage.jsonl").c_str(), 1);
    ::execv("/proc/self/exe", argv);
    std::perror("execv");
    return 2;
}
