// Launch hooks through the launch gate on the fake driver.
// usage: launch_hooks_gate_test <launch-gate.so> <work-dir>
#include <cuda.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../../src/cuda_runtime/launch_hooks.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* expression, int line)
{
    if (!condition) {
        std::cerr << "launch_hooks_gate CHECK failed at line " << line << ": "
                  << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

using parsed_type = unsigned long long (*)();
parsed_type manifest_lines_parsed = nullptr;

struct Seen {
    int calls{0};
    std::uint32_t struct_bytes{0};
    std::uint32_t has_geometry{0};
    std::uint32_t grid[3]{};
    std::uint32_t block[3]{};
    unsigned long long parsed_at_first_call{0};
};

int counting(const hbfsim_launch_hook_info_v1* info, void* state)
{
    auto* seen = static_cast<Seen*>(state);
    if (seen->calls == 0 && manifest_lines_parsed != nullptr)
        seen->parsed_at_first_call = manifest_lines_parsed();
    ++seen->calls;
    seen->struct_bytes = info->struct_bytes;
    seen->has_geometry = info->has_geometry;
    std::memcpy(seen->grid, info->grid, sizeof(seen->grid));
    std::memcpy(seen->block, info->block, sizeof(seen->block));
    return 0;
}

int refusing(const hbfsim_launch_hook_info_v1*, void*) { return 5; }

std::vector<std::string> coverage_lines(const char* path)
{
    std::ifstream input(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

CUresult launch(unsigned g0, unsigned g1, unsigned g2, unsigned b0, unsigned b1,
                unsigned b2)
{
    static std::uintptr_t argument = 0x1234;
    static void* parameters[] = {&argument};
    return cuLaunchKernel(reinterpret_cast<CUfunction>(0x5000), g0, g1, g2, b0,
                          b1, b2, 0, nullptr, parameters, nullptr);
}

int child()
{
    const char* manifest = std::getenv("HBFSIM_PASS_MANIFEST_PATH");
    const char* coverage = std::getenv("HBFSIM_COVERAGE_PATH");
    {
        std::ofstream output(manifest, std::ios::trunc);
        output << R"({"module_id":"ptx:sha256:)" << std::string(64, 'a')
               << R"(","kernel":"other","ptx_target":"sm_120","instrumented":true,"cubin_only":false,"parameters":[{"index":0,"offset":0,"width":8,"kind":"pointer"}],"unsupported_parameters":[]})"
               << '\n';
    }
    std::filesystem::remove(coverage);

    using register_type = int (*)(const char*, hbfsim_launch_hook_v1, void*,
                                  std::uint64_t*);
    using unregister_type = int (*)(std::uint64_t);
    using flush_type = int (*)();
    auto add = reinterpret_cast<register_type>(
        dlsym(RTLD_DEFAULT, "hbfsim_launch_hook_register_v1"));
    auto remove = reinterpret_cast<unregister_type>(
        dlsym(RTLD_DEFAULT, "hbfsim_launch_hook_unregister_v1"));
    auto flush = reinterpret_cast<flush_type>(
        dlsym(RTLD_DEFAULT, "hbfsim_coverage_flush_v1"));
    manifest_lines_parsed = reinterpret_cast<parsed_type>(
        dlsym(RTLD_DEFAULT, "hbfsim_test_manifest_lines_parsed_v1"));
    CHECK(add != nullptr && remove != nullptr && flush != nullptr &&
          manifest_lines_parsed != nullptr);
    if (add == nullptr || remove == nullptr || flush == nullptr ||
        manifest_lines_parsed == nullptr)
        return 1;

    Seen seen;
    std::uint64_t counter_id = 0;
    CHECK(add("counter", counting, &seen, &counter_id) == 0);

    // An opaque launch: the gate refreshes the manifest before the hook.
    CHECK(cuLaunch(reinterpret_cast<CUfunction>(0x5000)) == CUDA_SUCCESS);
    CHECK(seen.calls == 1);
    CHECK(seen.parsed_at_first_call == 1);
    CHECK(seen.struct_bytes == sizeof(hbfsim_launch_hook_info_v1));

    CHECK(launch(2, 3, 4, 5, 6, 7) == CUDA_SUCCESS);
    CHECK(seen.calls == 2);
    CHECK(seen.has_geometry == 1);
    CHECK(seen.grid[0] == 2 && seen.grid[1] == 3 && seen.grid[2] == 4);
    CHECK(seen.block[0] == 5 && seen.block[1] == 6 && seen.block[2] == 7);

    // A failing hook denies the launch and the denial is recorded.
    std::uint64_t refuser_id = 0;
    CHECK(add("refuser", refusing, nullptr, &refuser_id) == 0);
    CHECK(launch(1, 1, 1, 1, 1, 1) != CUDA_SUCCESS);
    CHECK(seen.calls == 3);
    CHECK(flush() == 0);
    auto lines = coverage_lines(coverage);
    CHECK(lines.size() == 3);
    if (!lines.empty()) {
        const auto& last = lines.back();
        CHECK(last.find("\"allowed\":false") != std::string::npos);
        CHECK(last.find("\"reason\":\"launch_hook_failed\"") != std::string::npos);
        CHECK(last.find("\"operation\":\"refuser\"") != std::string::npos);
    }

    CHECK(remove(refuser_id) == 0);
    CHECK(launch(1, 1, 1, 1, 1, 1) == CUDA_SUCCESS);
    CHECK(seen.calls == 4);
    CHECK(remove(counter_id) == 0);
    CHECK(launch(1, 1, 1, 1, 1, 1) == CUDA_SUCCESS);
    CHECK(seen.calls == 4);
    CHECK(flush() == 0);
    CHECK(coverage_lines(coverage).size() == 5);
    if (failures != 0) return 1;
    std::cout << "launch_hooks_gate: all checks passed\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    if (std::getenv("HBFSIM_LAUNCH_HOOKS_CHILD") != nullptr) return child();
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
    ::setenv("HBFSIM_LAUNCH_HOOKS_CHILD", "1", 1);
    ::setenv("HBFSIM_PASS_MANIFEST_PATH", (directory / "manifest.jsonl").c_str(), 1);
    ::setenv("HBFSIM_COVERAGE_PATH", (directory / "coverage.jsonl").c_str(), 1);
    ::execv("/proc/self/exe", argv);
    std::perror("execv");
    return 2;
}
