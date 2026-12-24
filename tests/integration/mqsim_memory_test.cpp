// The memory of one MQSim device: it must not grow with the capacity, but with the
// pages that requests touch. Every session with Hybrid or Comprehensive timing
// starts a daemon that holds one.
//   mqsim_memory_test <profile.json> ...
#include <hbfsim/mqsim_online.hpp>
#include <hbfsim/profile.hpp>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>

namespace {

double peak_gib()
{
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);) {
        if (line.starts_with("VmHWM:")) return std::stod(line.substr(6)) / (1 << 20);
    }
    return -1;
}

}  // namespace

int main(int argc, char** argv)
{
    int failures = argc < 2;
    for (int i = 1; i < argc; ++i) {
        const auto profile = hbfsim::load_profile(argv[i]);
        hbfsim::MqsimOnlineEngine engine(profile);
        // Pages all over the device.
        const std::uint64_t pages = profile.capacity_bytes / profile.page_bytes;
        std::uint64_t page = 1;
        int completed = 0;
        constexpr int kReads = 2000;
        for (int r = 0; r < kReads; ++r) {
            page = page * 6364136223846793005ULL + 1442695040888963407ULL;
            hbfsim::HbfRequest request{};
            request.request_id = request.sequence = static_cast<std::uint64_t>(r) + 1;
            request.range_id = 1;
            request.page_generation = 1;
            request.logical_address = (page >> 20) % pages * profile.page_bytes;
            request.bytes = static_cast<std::uint32_t>(profile.page_bytes);
            request.arrival_ns = engine.current_time_ns();
            engine.submit(request);
        }
        while (completed < kReads && engine.run_next_completion()) ++completed;
        const auto peak = peak_gib();  // of all devices so far
        std::printf("%s: %d of %d reads, %.2f GiB at most\n", argv[i], completed, kReads, peak);
        failures += completed != kReads || peak < 0 || peak > 2;
    }
    return failures;
}
