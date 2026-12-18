// Context creation on a device without host-native atomics (the usual PCIe
// host), where the timing state lives in device memory, against the fake
// driver: the state is allocated once, read back by hbfsim_get_stats, freed by
// hbfsim_context_destroy, and an allocation failure leaves nothing behind.
#include <hbfsim/api.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <unistd.h>

extern "C" void fakeCudaSetCurrentDomain(std::uintptr_t context, int device);
extern "C" void fakeCudaSetHostNativeAtomicSupported(int supported);
extern "C" void fakeCudaSetDeviceMallocFailure(int fail);
extern "C" std::size_t fakeCudaLiveDeviceAllocations();

namespace {

[[noreturn]] void fail(const char* expression, int line)
{
    std::fprintf(stderr, "device state CHECK failed at line %d: %s\n", line,
                 expression);
    std::exit(1);
}

#define CHECK(expression)                                                       \
    do {                                                                        \
        if (!(expression)) {                                                    \
            fail(#expression, __LINE__);                                        \
        }                                                                       \
    } while (false)

}  // namespace

int main(int argc, char** argv)
{
    CHECK(argc == 2);
    char report_template[] = "/tmp/hbfsim-device-state-XXXXXX";
    char* report = ::mkdtemp(report_template);
    CHECK(report != nullptr);
    const hbfsim_options configuration{.profile_path = argv[1],
                                       .report_dir = report,
                                       .mode = 0,
                                       .ring_capacity = 8,
                                       .request_timeout_ns = 1'000'000'000};
    fakeCudaSetCurrentDomain(0xCA00, 3);

#if defined(HBFSIM_TEST_CUDA_DISABLED)
    // Built with HBFSIM_ENABLE_CUDA=OFF: the runtime has no CUDA calls, so
    // hbfsim_context_create refuses and allocates nothing on the device.
    {
        hbfsim_context* refused = nullptr;
        CHECK(hbfsim_context_create(&configuration, &refused) ==
              HBFSIM_CUDA_ERROR);
        CHECK(refused == nullptr);
        CHECK(fakeCudaLiveDeviceAllocations() == 0);
        std::filesystem::remove_all(report);
        return 0;
    }
#endif

    // No host-native atomics: one device allocation holds the timing state.
    fakeCudaSetHostNativeAtomicSupported(0);
    hbfsim_context* context = nullptr;
    CHECK(hbfsim_context_create(&configuration, &context) == HBFSIM_OK);
    CHECK(context != nullptr);
    CHECK(fakeCudaLiveDeviceAllocations() == 1);
    hbfsim_stats stats{};
    CHECK(hbfsim_get_stats(context, &stats) == HBFSIM_OK);
    CHECK(stats.requests_submitted == 0);
    CHECK(stats.requests_completed == 0);
    hbfsim_context_destroy(context);
    CHECK(fakeCudaLiveDeviceAllocations() == 0);

    // The allocation fails: creation reports a CUDA error and leaks nothing.
    fakeCudaSetDeviceMallocFailure(1);
    context = nullptr;
    CHECK(hbfsim_context_create(&configuration, &context) == HBFSIM_CUDA_ERROR);
    CHECK(context == nullptr);
    CHECK(fakeCudaLiveDeviceAllocations() == 0);
    fakeCudaSetDeviceMallocFailure(0);

    // Host-native atomics: the state stays in the mapped control region.
    fakeCudaSetHostNativeAtomicSupported(1);
    CHECK(hbfsim_context_create(&configuration, &context) == HBFSIM_OK);
    CHECK(fakeCudaLiveDeviceAllocations() == 0);
    CHECK(hbfsim_get_stats(context, &stats) == HBFSIM_OK);
    hbfsim_context_destroy(context);

    std::filesystem::remove_all(report);
    return 0;
}
