// Comprehensive with requests of 64 B to 4 KiB and the slowed clock: same
// output, one request per unit and launch, one array read per page, and the
// launch lasts at least one array read of the slowed device.
#include "settle_live_fixture.hpp"

#include <hbfsim/api.h>
#include <hbfsim/launch_gate_abi.hpp>

#include <json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace settle_live;

namespace {
// The test is its own launch gate: one context, one module, no agent.
std::uintptr_t alias{}, current{};
int activate(std::uintptr_t owner, std::uintptr_t device, std::uintptr_t, int, std::uint64_t* generation) noexcept
{
    if (current || !device || !owner) return -1;
    alias = device;
    current = owner;
    *generation = kGeneration;
    return 0;
}
int publish(std::uintptr_t owner, std::uint64_t generation, std::uintptr_t begin, std::uintptr_t end,
            hbfsim::LaunchGatePublishRange callback, void* argument) noexcept
{
    return current == owner && generation == kGeneration && callback && end > begin ? callback(argument) : -1;
}
int retire(std::uintptr_t owner, std::uint64_t generation, std::uintptr_t* token) noexcept
{
    if (current != owner || generation != kGeneration || cuCtxSynchronize() != CUDA_SUCCESS) return -1;
    *token = owner;
    return 0;
}
int invalidate(std::uintptr_t token) noexcept { return token == current ? (alias = 0, 0) : -1; }
int finish(std::uintptr_t token) noexcept { return token == current ? (current = 0, 0) : -1; }
int quarantine(std::uintptr_t) noexcept { return -1; }
const hbfsim::LaunchGateApiV2 api{2, sizeof(hbfsim::LaunchGateApiV2), activate, publish, publish,
                                  retire, invalidate, finish, quarantine};
void need(bool ok, const char* what)
{
    if (!ok) throw std::runtime_error(what);
}
}  // namespace
extern "C" const void* hbfsim_launch_gate_get_api(std::uint32_t version) noexcept
{
    return version == 2 ? &api : nullptr;
}

int main(int argc, char** argv)
{
    if (argc != 4) return 2;  // kernels.ptx profile.json report-dir
    int devices = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&devices) != CUDA_SUCCESS || devices == 0) {
        std::cout << "no CUDA device\n";
        return 77;
    }
    CUdevice device{};
    CUcontext context{};
    ck(cuDeviceGet(&device, 0), "device");
    ck(cuDevicePrimaryCtxRetain(&context, device), "context");
    ck(cuCtxSetCurrent(context), "current");
    const auto ptx = read_file(argv[1]);
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = ptx;
    const auto transformed = hbfsim::ptx::transform_ptx(request);
    need(transformed.modified, "the pass did not modify the module");
    CUmodule native{}, module{};
    ck(cuModuleLoadData(&native, ptx.c_str()), "native");
    ck(cuModuleLoadData(&module, transformed.output_ptx.c_str()), "instrumented");
    // merge_read: 256 threads of 8 warps read each 4 KiB page of a block.
    constexpr unsigned blocks = 128, launches = 3;  // all resident at once
    const std::size_t bytes = std::size_t{blocks} * kPage;
    CUdeviceptr raw{}, out{};
    ck(cuMemAlloc(&raw, bytes + kPage), "data");
    ck(cuMemAlloc(&out, bytes), "out");
    const auto data = (raw + kPage - 1) / kPage * kPage;
    std::vector<unsigned> input(bytes / 4), output(bytes / 4);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<unsigned>(i * 2654435761u);
    ck(cuMemcpyHtoD(data, input.data(), bytes), "fill");

    constexpr unsigned scale = 20'000;
    setenv("HBFSIM_COMPREHENSIVE_MERGE", "launch_page", 1);
    setenv("HBFSIM_COMPREHENSIVE_CLOCK", "scaled", 1);
    for (const unsigned unit : {64U, 512U, 1024U, 4096U}) {
        auto profile = nlohmann::json::parse(std::ifstream(argv[2]));
        profile["request_bytes"] = unit;
        profile["time_scale"] = scale;
        const std::filesystem::path report = std::filesystem::path(argv[3]) / std::to_string(unit);
        std::filesystem::create_directories(report);
        const auto path = (report / "profile.json").string();
        std::ofstream(path) << profile;
        const auto folder = report.string();
        hbfsim_options options{path.c_str(), folder.c_str(), HBFSIM_MODEL_REFERENCE, 65'536, 60'000'000'000ULL};
        hbfsim_context* simulator{};
        need(hbfsim_context_create(&options, &simulator) == HBFSIM_OK, "create");
        hbfsim_range_options range{HBFSIM_RANGE_MODE_TIMING, HBFSIM_RANGE_READ, HBFSIM_CACHE_POLICY_NONE, 0};
        need(hbfsim_register_device(simulator, reinterpret_cast<void*>(data), bytes, &range) == HBFSIM_OK, "register");
        const auto put = [&](const char* name, unsigned long long value) {
            CUdeviceptr at{};
            std::size_t size{};
            ck(cuModuleGetGlobal(&at, &size, module, name), name);
            ck(cuMemcpyHtoD(at, &value, sizeof(value)), name);
        };
        put("__hbfsim_control", alias);
        put("__hbfsim_control_generation", kGeneration);
        CUfunction kernel{};
        ck(cuModuleGetFunction(&kernel, module, unit == 64 ? "wide_read" : "merge_read"), "kernel");
        const unsigned grid = unit == 64 ? blocks / 4 : blocks;  // the same bytes
        void* args[] = {const_cast<CUdeviceptr*>(&data), &out};
        for (unsigned i = 0; i < launches; ++i) {
            ck(cuMemsetD8(out, 0, bytes), "clear");
            const auto begin = std::chrono::steady_clock::now();
            ck(cuLaunchKernel(kernel, grid, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr), "launch");
            ck(cuCtxSynchronize(), "synchronize");
            const std::chrono::duration<double, std::micro> wall = std::chrono::steady_clock::now() - begin;
            std::cout << unit << " B: device time " << wall.count() / scale << " us" << std::endl;
            // The first launch senses its pages, one per bank, at the same time.
            need(i != 0 || (wall.count() >= 20.0 * scale && wall.count() < 40.0 * scale), "device time");
            ck(cuMemcpyDtoH(output.data(), out, bytes), "read");
            need(output == input, "output differs from the data");
        }
        need(hbfsim_flush(simulator) == HBFSIM_OK, "flush");
        hbfsim_stats stats{};
        need(hbfsim_get_stats(simulator, &stats) == HBFSIM_OK, "stats");
        need(stats.requests_submitted == stats.requests_completed, "a request did not complete");
        need(stats.requests_submitted == std::uint64_t{blocks} * launches * (kPage / unit), "request count");
        need(hbfsim_unregister(simulator, reinterpret_cast<void*>(data)) == HBFSIM_OK, "unregister");
        hbfsim_context_destroy(simulator);
        need(current == 0, "the context did not retire");
        const auto r = nlohmann::json::parse(std::ifstream(report / "comprehensive-report.json"));
        std::cout << r << std::endl;
        need(r["requests"] == stats.requests_submitted && r["request_bytes"] == unit, "report");
        // The pages stay in the two buffers of their banks between the launches.
        need(r["array_reads"] == blocks, "array reads");
        // A burst reaches the host over some 100 us; in device time that is a few ns.
        need(r["max_late_ns"] <= 500, "late requests");
        need(r["max_delivery_ns"] < 5000 * scale, "requests of a warp left one after the other");
    }
    return 0;
}
