// The daemon with HBFSIM_COMPREHENSIVE_CLOCK=live against a device slower than the host, here a drive behind page faults:
// 90 us per read, one page every 69 us. Readers behave like warps: one read at a time, the next when its data has arrived.
// They must take as long as the device needs. With the free clock MQSim runs ahead of the readers at every poll, a later
// read starts at that later time, and the queue in front of the device is lost.
#include "../../src/host_service/control_layout.hpp"

#include <hbfsim/api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace hbfsim;

namespace {
constexpr std::uint64_t kPage = 4096;

// The GPU clock has another origin than the host's.
std::uint64_t gpu_ns()
{
    return static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) + 1'766'000'000'000'000'000ULL;
}

struct Case {
    const char* name;
    std::uint64_t read_ns, bandwidth;
    unsigned readers, pages;
    double expected_ms, tolerance;
};

// Milliseconds until the last read, or a negative number.
double run(const char* daemon, const std::filesystem::path& folder, const Case& c)
{
    const auto profile = folder / "drive.json";
    // MQSim adds 4,406 ns of command and bus time to the array read.
    std::ofstream(profile) << "{\"name\": \"drive\", \"capacity_bytes\": 21474836480, \"page_bytes\": 4096, \"read_latency_ns\": "
        << c.read_ns - 4406 << ", \"program_latency_ns\": 100000, \"channels\": 16, \"chips_per_channel\": 10, "
           "\"dies_per_channel\": 1, \"planes_per_die\": 1, \"pages_per_block\": 256, \"channel_width_bits\": 8, "
           "\"channel_transfer_rate_mtps\": 1000, \"queue_depth\": 1024, \"aggregate_bandwidth_bytes_per_s\": " << c.bandwidth
        << ", \"hbm_cache_bytes\": 0, \"reference_sample_rate\": 1.0, \"reference_warmup_requests\": 0, "
           "\"time_scale\": 1, \"timing_tolerance_ns\": 10000}";
    constexpr std::uint32_t ring = 4096;
    const auto bytes = host_service::control_region_bytes(ring);
    const int fd = ::memfd_create("live-clock", MFD_ALLOW_SEALING);
    if (fd < 0 || ::ftruncate(fd, static_cast<off_t>(bytes)) != 0 ||
        ::fcntl(fd, F_ADD_SEALS, F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL) != 0)
        return -1;
    void* region = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    host_service::ControlView control(region, bytes);
    if (region == MAP_FAILED || !control.initialize(ring)) return -1;
    auto* header = control.header();
    header->timing_model = HBFSIM_MODEL_REFERENCE;
    header->time_scale = 1;
    header->request_timeout_ns = 60'000'000'000ULL;
    header->heartbeat_timeout_ns = 5'000'000'000ULL;
    const auto text = std::to_string(fd);
    const pid_t child = ::fork();
    if (child == 0) {
        ::execl(daemon, daemon, "--profile", profile.c_str(), "--report-dir", folder.c_str(), "--control-fd", text.c_str(), nullptr);
        std::_Exit(127);
    }
    for (int i = 0; host_service::atomic_load(header->heartbeat_ns, std::memory_order_acquire) == 0; ++i) {
        ::usleep(10'000);
        if (i > 1000 || ::waitpid(child, nullptr, WNOHANG) != 0) return -1;
    }
    struct Reader {
        std::uint64_t ticket{}, arrival{}, ready{};
        bool waiting{false}, answered{false};
    };
    std::vector<Reader> readers(c.readers);
    unsigned sent = 0, done = 0;
    const auto start = gpu_ns();
    auto last = start;
    bool failed = false;
    const auto send = [&](Reader& r) {
        if (sent == c.pages) return;
        HbfRequest request{};
        r.arrival = request.arrival_ns = gpu_ns();
        request.logical_address = static_cast<std::uint64_t>(sent++) * 7919 % 262144 * kPage;
        request.bytes = kPage;
        request.range_id = 1;
        r.waiting = control.try_push_request(request, r.ticket);
        r.answered = false;
        failed |= !r.waiting;
    };
    for (auto& r : readers) send(r);
    while (done < c.pages && !failed && gpu_ns() - start < 20'000'000'000ULL) {
        for (auto& r : readers) {
            if (!r.waiting) continue;
            HbfCompletion completion{};
            if (!r.answered && control.try_consume_completion(r.ticket, completion)) {
                failed |= completion.status != static_cast<std::uint32_t>(RequestStatus::Ready);
                r.answered = true;
                r.ready = r.arrival + completion.modeled_ns;
            }
            if (r.answered && gpu_ns() >= r.ready) {
                r.waiting = false;
                ++done;
                last = gpu_ns();
                send(r);
            }
        }
    }
    host_service::atomic_store(header->shutdown, 1U, std::memory_order_release);
    int status = 0;
    ::waitpid(child, &status, 0);
    ::munmap(region, bytes);
    ::close(fd);
    return !failed && done == c.pages && status == 0 ? static_cast<double>(last - start) / 1e6 : -1;
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) return 2;
    // The host must need less time per read than the device. An unoptimised MQSim does not, and the daemon and the
    // readers poll without a pause, so they need processors of their own.
#if !defined(__OPTIMIZE__)
    std::puts("skipped: the build is not optimised");
    return 77;
#endif
    cpu_set_t processors;
    if (::sched_getaffinity(0, sizeof(processors), &processors) != 0 || CPU_COUNT(&processors) < 4) {
        std::puts("skipped: fewer than four processors");
        return 77;
    }
    const auto folder = std::filesystem::temp_directory_path() / ("live-clock-" + std::to_string(::getpid()));
    std::filesystem::create_directories(folder);
    ::setenv("HBFSIM_COMPREHENSIVE_CLOCK", "live", 1);
    const Case cases[] = {
        // One reader: a chain of dependent reads, each with its own latency.
        {"chain", 90'000, 59'000'000, 1, 300, 300 * 0.090, 8},
        // Many readers: the device is full and serves one page per 4,096 B / bandwidth.
        {"queue", 90'000, 59'000'000, 64, 3000, 3000 * kPage / 59'000'000. * 1e3, 3},
        {"long queue", 90'000, 59'000'000, 2000, 4000, 4000 * kPage / 59'000'000. * 1e3, 3},
        // Few readers on a fast bus: nothing queues, and every read takes its latency, also one that arrives while MQSim
        // is ahead for another. Four, because the host must keep up: it needs up to 10 us per read.
        {"parallel chains", 90'000, 6'000'000'000, 4, 1000, 250 * 0.090, 12},
    };
    int bad = 0;
    for (const auto& c : cases) {
        const double ms = run(argv[1], folder, c), off = 100 * (ms / c.expected_ms - 1);
        std::printf("%s: %.2f ms, expected %.2f ms, %+.1f %%\n", c.name, ms, c.expected_ms, off);
        bad += ms < 0 || off > c.tolerance || off < -c.tolerance;
    }
    std::filesystem::remove_all(folder);
    return bad != 0;
}
