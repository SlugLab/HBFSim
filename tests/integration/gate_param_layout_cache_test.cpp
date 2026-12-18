// The launch gate asks the driver for a kernel's parameter layout
// (cuFuncGetParamInfo, one call per parameter) on every launch.  The layout
// of a CUfunction does not change while its module stays loaded, so repeated
// launches of one kernel must not query it again, and their decisions must
// stay the same.  Fake driver, no GPU.
//
// usage: gate_param_layout_cache_test <launch-gate.so> <work-dir> [launches]
#include <cuda.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

extern "C" int fakeCudaParamInfoCalls();

namespace {

int failures = 0;

void check(bool condition, const char* expression, int line)
{
    if (!condition) {
        std::cerr << "gate_param_layout_cache CHECK failed at line " << line
                  << ": " << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

std::vector<std::string> read_lines(const std::filesystem::path& path)
{
    std::ifstream input(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line))
        if (!line.empty()) lines.push_back(line);
    return lines;
}

int child(unsigned launches)
{
    const char* coverage = std::getenv("HBFSIM_COVERAGE_PATH");
    CHECK(coverage != nullptr);
    if (coverage == nullptr) return 1;
    std::filesystem::remove(coverage);
    CUmodule module = nullptr;
    CHECK(cuModuleLoadDataEx(&module, "plain-module", 0, nullptr, nullptr) ==
          CUDA_SUCCESS);
    auto function = reinterpret_cast<CUfunction>(0x5000);
    std::uintptr_t argument = 0x1234;
    void* parameters[] = {&argument};
    const int before = fakeCudaParamInfoCalls();
    unsigned failed = 0;
    for (unsigned index = 0; index < launches; ++index) {
        if (cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, nullptr, parameters,
                           nullptr) != CUDA_SUCCESS)
            ++failed;
    }
    const int calls = fakeCudaParamInfoCalls() - before;
    std::cout << "gate_param_layout_cache: launches=" << launches
              << " cuFuncGetParamInfo calls=" << calls << std::endl;
    CHECK(failed == 0);
    // The fake kernel has one parameter: a layout query is two calls (the
    // parameter, then CUDA_ERROR_INVALID_VALUE past the end).
    CHECK(calls <= 2);
    using flush_type = int (*)();
    auto flush = reinterpret_cast<flush_type>(dlsym(RTLD_DEFAULT, "hbfsim_coverage_flush_v1"));
    CHECK(flush != nullptr);
    if (flush != nullptr) CHECK(flush() == 0);
    const auto lines = read_lines(coverage);
    CHECK(lines.size() == launches);
    if (!lines.empty()) {
        CHECK(lines.front().find("\"inspected_parameters\":1") != std::string::npos);
        bool same = true;
        for (const auto& line : lines) same = same && line == lines.front();
        CHECK(same);
    }
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <launch-gate.so> <work-dir> [launches]\n";
        return 2;
    }
    const unsigned launches = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 1000;
    if (std::getenv("HBFSIM_PARAM_LAYOUT_CHILD") != nullptr) return child(launches);
    const std::filesystem::path directory = argv[2];
    std::filesystem::create_directories(directory);
    std::string preload = std::filesystem::absolute(argv[1]).string();
    if (const char* existing = std::getenv("LD_PRELOAD"); existing && *existing) {
        preload += ":";
        preload += existing;
    }
    ::setenv("LD_PRELOAD", preload.c_str(), 1);
    ::setenv("HBFSIM_PARAM_LAYOUT_CHILD", "1", 1);
    ::unsetenv("HBFSIM_PASS_MANIFEST_PATH");
    ::setenv("HBFSIM_COVERAGE_PATH", (directory / "coverage.jsonl").c_str(), 1);
    ::execv("/proc/self/exe", argv);
    std::perror("execv");
    return 2;
}
