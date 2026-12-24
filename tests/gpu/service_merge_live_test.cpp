// Comprehensive with and without HBFSIM_COMPREHENSIVE_MERGE=launch_page on one
// kernel whose pages are read by several warps: same output, one MQSim request
// per page and launch, every request completed.
#include "settle_live_fixture.hpp"

#include <hbfsim/api.h>
#include <hbfsim/launch_gate_abi.hpp>

#include <cstdlib>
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
    constexpr unsigned blocks = 512, launches = 3;
    const std::size_t bytes = std::size_t{blocks} * kPage;
    CUdeviceptr raw{}, out{};
    ck(cuMemAlloc(&raw, bytes + kPage), "data");
    ck(cuMemAlloc(&out, bytes), "out");
    const auto data = (raw + kPage - 1) / kPage * kPage;
    std::vector<unsigned> input(bytes / 4), output(bytes / 4);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<unsigned>(i * 2654435761u);
    ck(cuMemcpyHtoD(data, input.data(), bytes), "fill");

    for (const bool merge : {false, true}) {
        setenv("HBFSIM_COMPREHENSIVE_MERGE", merge ? "launch_page" : "off", 1);
        hbfsim_options options{argv[2], argv[3], HBFSIM_MODEL_REFERENCE, 4096, 5'000'000'000ULL};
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
        ck(cuModuleGetFunction(&kernel, module, "merge_read"), "kernel");
        void* args[] = {const_cast<CUdeviceptr*>(&data), &out};
        for (unsigned i = 0; i < launches; ++i) {
            ck(cuMemsetD8(out, 0, bytes), "clear");
            ck(cuLaunchKernel(kernel, blocks, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr), "launch");
            ck(cuCtxSynchronize(), "synchronize");
            ck(cuMemcpyDtoH(output.data(), out, bytes), "read");
            need(output == input, "output differs from the data");
        }
        need(hbfsim_flush(simulator) == HBFSIM_OK, "flush");
        hbfsim_stats stats{};
        need(hbfsim_get_stats(simulator, &stats) == HBFSIM_OK, "stats");
        std::cout << (merge ? "launch_page " : "off ") << stats.requests_submitted << " submitted, "
                  << stats.requests_completed << " completed\n";
        need(stats.requests_submitted == stats.requests_completed, "a request did not complete");
        need(stats.requests_submitted == std::uint64_t{blocks} * launches * (merge ? 1 : 8), "request count");
        need(hbfsim_unregister(simulator, reinterpret_cast<void*>(data)) == HBFSIM_OK, "unregister");
        hbfsim_context_destroy(simulator);
        need(current == 0, "the context did not retire");
    }
    return 0;
}
