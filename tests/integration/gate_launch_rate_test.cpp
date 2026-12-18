// Launch rate of the gate on the fake driver: N gated launches of a kernel the
// pass manifest does not model, with a pass manifest of M lines present.
//
// usage: gate_launch_rate_test <launch-gate.so> <work-dir> [launches] [manifest-lines] [--measure-only]
// The process re-executes itself with the gate preloaded. Without
// --measure-only it also checks that each manifest line was parsed once and
// that every decision reaches the coverage file after an explicit flush.
#include <cuda.h>
#include <dlfcn.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* expression, int line)
{
    if (!condition) {
        std::cerr << "gate_launch_rate CHECK failed at line " << line << ": "
                  << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

std::string hex64(unsigned value)
{
    char buffer[65];
    std::snprintf(buffer, sizeof(buffer), "%064x", value);
    return buffer;
}

void write_manifest(const std::filesystem::path& path, unsigned lines)
{
    std::ofstream output(path, std::ios::trunc);
    for (unsigned index = 0; index < lines; ++index) {
        output << R"({"module_id":"ptx:sha256:)" << hex64(index + 1)
               << R"(","kernel":"kernel_)" << index
               << R"(","ptx_target":"sm_120","instrumented":true,"cubin_only":false,"parameters":[{"index":0,"offset":0,"width":8,"kind":"pointer"}],"unsupported_parameters":[]})"
               << '\n';
    }
}

std::size_t count_lines(const std::filesystem::path& path)
{
    std::ifstream input(path);
    std::size_t lines = 0;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty()) ++lines;
    }
    return lines;
}

int child(unsigned launches, unsigned manifest_lines, bool measure_only)
{
    const char* manifest = std::getenv("HBFSIM_PASS_MANIFEST_PATH");
    const char* coverage = std::getenv("HBFSIM_COVERAGE_PATH");
    CHECK(manifest != nullptr && coverage != nullptr);
    if (manifest == nullptr || coverage == nullptr) return 1;
    write_manifest(manifest, manifest_lines);
    std::filesystem::remove(coverage);

    auto function = reinterpret_cast<CUfunction>(0x5000);
    std::uintptr_t argument = 0x1234;
    void* parameters[] = {&argument};
    unsigned failed = 0;
    const auto start = std::chrono::steady_clock::now();
    for (unsigned index = 0; index < launches; ++index) {
        if (cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, nullptr, parameters,
                           nullptr) != CUDA_SUCCESS) {
            ++failed;
        }
    }
    const auto stop = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(stop - start).count();
    const char* sync = std::getenv("HBFSIM_COVERAGE_SYNC");
    std::cout << "gate_launch_rate: launches=" << launches
              << " rejected=" << failed << " manifest_lines=" << manifest_lines
              << " coverage_sync=" << (sync != nullptr ? sync : "(unset)")
              << " seconds=" << seconds
              << " launches_per_second=" << (seconds > 0 ? launches / seconds : 0)
              << std::endl;
    CHECK(failed == 0);

    if (!measure_only) {
        using flush_type = int (*)();
        auto flush = reinterpret_cast<flush_type>(
            dlsym(RTLD_DEFAULT, "hbfsim_coverage_flush_v1"));
        CHECK(flush != nullptr);
        if (flush != nullptr) CHECK(flush() == 0);
        CHECK(count_lines(coverage) == launches);
        using parsed_type = unsigned long long (*)();
        auto parsed = reinterpret_cast<parsed_type>(
            dlsym(RTLD_DEFAULT, "hbfsim_test_manifest_lines_parsed_v1"));
        CHECK(parsed != nullptr);
        if (parsed != nullptr) {
            const auto value = parsed();
            std::cout << "gate_launch_rate: manifest lines parsed=" << value
                      << std::endl;
            CHECK(value == manifest_lines);
        }
    }
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::cerr << "usage: " << argv[0]
                  << " <launch-gate.so> <work-dir> [launches] [manifest-lines] [--measure-only]\n";
        return 2;
    }
    const unsigned launches = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 10000;
    const unsigned manifest_lines = argc > 4 ? std::strtoul(argv[4], nullptr, 10) : 3;
    const bool measure_only = argc > 5 && std::strcmp(argv[5], "--measure-only") == 0;
    if (std::getenv("HBFSIM_GATE_RATE_CHILD") != nullptr) {
        return child(launches, manifest_lines, measure_only);
    }
    const std::filesystem::path directory = argv[2];
    std::filesystem::create_directories(directory);
    const auto gate = std::filesystem::absolute(argv[1]).string();
    std::string preload = gate;
    if (const char* existing = std::getenv("LD_PRELOAD"); existing && *existing) {
        preload += ":";
        preload += existing;
    }
    ::setenv("LD_PRELOAD", preload.c_str(), 1);
    ::setenv("HBFSIM_GATE_RATE_CHILD", "1", 1);
    ::setenv("HBFSIM_PASS_MANIFEST_PATH", (directory / "manifest.jsonl").c_str(), 1);
    ::setenv("HBFSIM_COVERAGE_PATH", (directory / "coverage.jsonl").c_str(), 1);
    ::execv("/proc/self/exe", argv);
    std::perror("execv");
    return 2;
}
