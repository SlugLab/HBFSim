// On-device wait counters: the host and device copies of the timing state
// agree on the layout, and hbfsim_get_wait_stats reads them per context.
#include <hbfsim/api.h>

#include "../../src/cuda_runtime/context.hpp"
#include "../../src/cuda_runtime/device/hbf_device.cuh"
#include "../../src/host_service/control_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <unistd.h>

extern "C" void fakeCudaSetCurrentDomain(std::uintptr_t context, int device);
extern "C" void fakeCudaSetHostNativeAtomicSupported(int supported);
extern "C" std::size_t fakeCudaLiveDeviceAllocations();

namespace {

[[noreturn]] void fail(const char* expression, int line)
{
    std::fprintf(stderr, "wait stats CHECK failed at line %d: %s\n", line,
                 expression);
    std::exit(1);
}

#define CHECK(expression)                                                       \
    do {                                                                        \
        if (!(expression)) {                                                    \
            fail(#expression, __LINE__);                                        \
        }                                                                       \
    } while (false)

using DeviceState = hbfsim::device::DeviceTimingState;
using HostState = hbfsim::host_service::DeviceTimingState;

#define SAME_OFFSET(field)                                                      \
    static_assert(offsetof(DeviceState, field) == offsetof(HostState, field), \
                  #field)

SAME_OFFSET(wait_events);
SAME_OFFSET(charged_wait_ns);
SAME_OFFSET(realized_wait_ns);
SAME_OFFSET(critical_wait_ns);
SAME_OFFSET(poisoned);
static_assert(sizeof(DeviceState) == 128 && sizeof(HostState) == 128);
static_assert(sizeof(hbfsim::device::DeviceWaitTrack) ==
              sizeof(hbfsim::host_service::DeviceWaitTrack));
static_assert(hbfsim::device::kDeviceStateBytes ==
              hbfsim::host_service::kDeviceStateBytes);
static_assert(hbfsim::host_service::kDeviceStateBytes ==
              sizeof(HostState) + sizeof(hbfsim::host_service::DeviceWaitTrack) +
                  sizeof(hbfsim::host_service::ControlSnapshot) +
                  sizeof(hbfsim::launch_pages::Table));

bool zero(const hbfsim_wait_stats& stats)
{
    return stats.wait_events == 0 && stats.charged_wait_ns == 0 &&
           stats.realized_wait_ns == 0 && stats.critical_wait_ns == 0;
}

}  // namespace

int main(int argc, char** argv)
{
    CHECK(argc == 3);
    char report_template[] = "/tmp/hbfsim-wait-stats-XXXXXX";
    char* report = ::mkdtemp(report_template);
    CHECK(report != nullptr);
    const hbfsim_options configuration{.profile_path = argv[1],
                                       .report_dir = report,
                                       .mode = HBFSIM_MODEL_FAST,
                                       .ring_capacity = 8,
                                       .request_timeout_ns = 1'000'000'000};
    hbfsim_wait_stats stats{1, 2, 3, 4};
    CHECK(hbfsim_get_wait_stats(nullptr, &stats) == HBFSIM_INVALID_ARGUMENT);

    // GPU-exclusive producer (no host-native atomics): the counters live in
    // the device timing state and read back as zero on a fresh context.
    fakeCudaSetCurrentDomain(0xCA00, 3);
    fakeCudaSetHostNativeAtomicSupported(0);
    hbfsim_context* context = nullptr;
#if defined(HBFSIM_TEST_CUDA_DISABLED)
    // Built with HBFSIM_ENABLE_CUDA=OFF: no device timing state can exist and
    // hbfsim_context_create refuses; only the CPU transport seam runs below.
    CHECK(hbfsim_context_create(&configuration, &context) == HBFSIM_CUDA_ERROR);
    CHECK(context == nullptr);
    CHECK(fakeCudaLiveDeviceAllocations() == 0);
#else
    CHECK(hbfsim_context_create(&configuration, &context) == HBFSIM_OK);
    CHECK(fakeCudaLiveDeviceAllocations() == 1);
    CHECK(hbfsim_get_wait_stats(context, nullptr) == HBFSIM_INVALID_ARGUMENT);
    CHECK(hbfsim_get_wait_stats(context, &stats) == HBFSIM_OK);
    CHECK(zero(stats));
    hbfsim_context_destroy(context);
    CHECK(fakeCudaLiveDeviceAllocations() == 0);

    // Host-native atomics: the device keeps no wait counters there, so the
    // call says so instead of returning zeros that look measured.
    fakeCudaSetHostNativeAtomicSupported(1);
    context = nullptr;
    CHECK(hbfsim_context_create(&configuration, &context) == HBFSIM_OK);
    stats = {1, 2, 3, 4};
    CHECK(hbfsim_get_wait_stats(context, &stats) == HBFSIM_UNSUPPORTED);
    hbfsim_context_destroy(context);
    fakeCudaSetHostNativeAtomicSupported(0);
#endif

    // CPU transport seam without CUDA: no kernel can wait, all zero.
    context = nullptr;
    CHECK(hbfsim::runtime::create_cpu_test_context(&configuration, argv[2],
                                                   &context) == HBFSIM_OK);
    stats = {1, 2, 3, 4};
    CHECK(hbfsim_get_wait_stats(context, &stats) == HBFSIM_OK);
    CHECK(zero(stats));
    hbfsim_context_destroy(context);

    std::filesystem::remove_all(report);
    std::puts("wait_stats_layout PASS");
    return 0;
}