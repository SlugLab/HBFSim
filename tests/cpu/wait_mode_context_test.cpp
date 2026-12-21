// HBFSIM_HBF_WAIT_MODE selects the zero-injected control on the GPU-local
// FAST path: the device runs the whole timing path but skips the wait.
//
// Test tier: tier-complex (cmake/packages/zz_test_tiers.cmake).  Besides the
// wait-mode bit it asserts that the daemon publishes the capacity-media
// capability (kCapacityMedia), which only a build with HBFSIM_ENABLE_MQSIM=ON
// publishes; in the FAST-path build (MQSim off) that check fails at the
// kCapacityMedia CHECK in expect_created().
#include <hbfsim/api.h>
#include <hbfsim/control_flags.hpp>

#include "../../src/cuda_runtime/context.hpp"
#include "../../src/host_service/control_layout.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

[[noreturn]] void fail(const char* expression, int line)
{
    std::fprintf(stderr, "wait mode CHECK failed at line %d: %s\n", line,
                 expression);
    std::exit(1);
}

#define CHECK(expression)                                                       \
    do {                                                                        \
        if (!(expression)) {                                                    \
            fail(#expression, __LINE__);                                        \
        }                                                                       \
    } while (false)

hbfsim_options options_for(const std::string& profile,
                           const std::filesystem::path& report_dir,
                           std::uint32_t mode)
{
    return hbfsim_options{
        .profile_path = profile.c_str(),
        .report_dir = report_dir.c_str(),
        .mode = mode,
        .ring_capacity = 8,
        .request_timeout_ns = 50'000'000,
    };
}

// Reads the control flags the device sees, after the daemon has published
// its capabilities (first heartbeat).
std::uint32_t published_flags(hbfsim_context* context)
{
    CHECK(hbfsim::runtime::wait_for_heartbeat_for_test(
              context, std::chrono::seconds(60)) == HBFSIM_OK);
    const int fd = hbfsim::runtime::control_fd_for_test(context);
    CHECK(fd >= 0);
    struct stat st {};
    CHECK(::fstat(fd, &st) == 0 && st.st_size > 0);
    void* mapping = ::mmap(nullptr, static_cast<std::size_t>(st.st_size),
                           PROT_READ, MAP_SHARED, fd, 0);
    CHECK(mapping != MAP_FAILED);
    const auto* header =
        static_cast<const hbfsim::host_service::SharedControlHeader*>(mapping);
    const auto flags = __atomic_load_n(&header->reserved0, __ATOMIC_ACQUIRE);
    ::munmap(mapping, static_cast<std::size_t>(st.st_size));
    return flags;
}

void expect_created(const std::string& profile,
                    const std::filesystem::path& report_dir,
                    const char* daemon, bool zero_bit)
{
    const auto options = options_for(profile, report_dir, HBFSIM_MODEL_FAST);
    hbfsim_context* context = nullptr;
    CHECK(hbfsim::runtime::create_cpu_test_context(&options, daemon,
                                                   &context) == HBFSIM_OK);
    CHECK(context != nullptr);
    const auto flags = published_flags(context);
    CHECK(((flags & hbfsim::control_flags::kZeroInjectedWait) != 0) ==
          zero_bit);
#if defined(HBFSIM_TEST_MQSIM_DISABLED)
    // A daemon built without MQSim keeps the requested wait bit and does not
    // claim capacity media.
    CHECK((flags & hbfsim::control_flags::kCapacityMedia) == 0);
#else
    CHECK((flags & hbfsim::control_flags::kCapacityMedia) != 0);
#endif
    hbfsim_context_destroy(context);
}

int expect_status(const std::string& profile,
                  const std::filesystem::path& report_dir,
                  const char* daemon, std::uint32_t mode)
{
    const auto options = options_for(profile, report_dir, mode);
    hbfsim_context* context = nullptr;
    const int status =
        hbfsim::runtime::create_cpu_test_context(&options, daemon, &context);
    if (context != nullptr) {
        hbfsim_context_destroy(context);
    }
    return status;
}

}  // namespace

int main(int argc, char** argv)
{
    CHECK(argc == 4);
    const char* daemon = argv[1];
    const std::string nominal = argv[2];
    const std::string pooled = argv[3];
    const auto report_dir =
        std::filesystem::temp_directory_path() /
        ("hbfsim-wait-mode-" + std::to_string(::getpid()));
    std::filesystem::create_directories(report_dir);

    ::setenv("HBFSIM_COMPREHENSIVE_RATIO", "nan", 1);
    CHECK(expect_status(nominal, report_dir, daemon, HBFSIM_MODEL_HYBRID) ==
          HBFSIM_INVALID_ARGUMENT);
    ::setenv("HBFSIM_COMPREHENSIVE_RATIO", "0.1", 1);
    CHECK(expect_status(nominal, report_dir, daemon, HBFSIM_MODEL_FAST) ==
          HBFSIM_INVALID_ARGUMENT);
    ::setenv("HBFSIM_HYBRID_SEED", "42", 1);
    CHECK(expect_status(nominal, report_dir, daemon, HBFSIM_MODEL_HYBRID) ==
          HBFSIM_OK);
    ::unsetenv("HBFSIM_HYBRID_SEED");
    ::unsetenv("HBFSIM_COMPREHENSIVE_RATIO");

    // Default (unset) and explicit nominal keep the wait.
    ::unsetenv("HBFSIM_HBF_WAIT_MODE");
    expect_created(nominal, report_dir, daemon, false);
    CHECK(::setenv("HBFSIM_HBF_WAIT_MODE", "nominal", 1) == 0);
    expect_created(nominal, report_dir, daemon, false);

    // zero_injected: single-channel FAST profile and an architecture-pool
    // profile both get the zero-wait bit, and the daemon keeps it.
    CHECK(::setenv("HBFSIM_HBF_WAIT_MODE", "zero_injected", 1) == 0);
    expect_created(nominal, report_dir, daemon, true);
    expect_created(pooled, report_dir, daemon, true);

    // The zero-injected control exists only on the GPU-local FAST path; the
    // reference and hybrid paths wait inside the host service.
    CHECK(expect_status(nominal, report_dir, daemon, HBFSIM_MODEL_REFERENCE) ==
          HBFSIM_INVALID_ARGUMENT);
    CHECK(expect_status(nominal, report_dir, daemon, HBFSIM_MODEL_HYBRID) ==
          HBFSIM_INVALID_ARGUMENT);

    // Unknown values are rejected instead of silently timing.
    CHECK(::setenv("HBFSIM_HBF_WAIT_MODE", "zero", 1) == 0);
    CHECK(expect_status(nominal, report_dir, daemon, HBFSIM_MODEL_FAST) ==
          HBFSIM_INVALID_ARGUMENT);
    CHECK(::setenv("HBFSIM_HBF_WAIT_MODE", "", 1) == 0);
    CHECK(expect_status(nominal, report_dir, daemon, HBFSIM_MODEL_FAST) ==
          HBFSIM_INVALID_ARGUMENT);
    ::unsetenv("HBFSIM_HBF_WAIT_MODE");

    std::error_code ignored;
    std::filesystem::remove_all(report_dir, ignored);
    std::puts("wait_mode_context PASS");
    return 0;
}
