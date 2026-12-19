// The profile pool key read_latency_provider (include/hbfsim/fast_latency_config.hpp):
// accepted and kept as JSON text when valid, rejected with a ProfileError when not,
// empty when absent.
#include <hbfsim/api.h>
#include <hbfsim/fast_latency_config.hpp>
#include <hbfsim/profile.hpp>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,    \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace {

std::filesystem::path write_profile(const std::string& provider, const char* tag)
{
    const auto path = std::filesystem::temp_directory_path() /
                      (std::string("hbfsim-latency-profile-") + tag + ".json");
    std::ofstream(path) << R"({
  "name": "arch-a3-latency", "capacity_bytes": 549755813888, "page_bytes": 4096,
  "read_latency_ns": 20000, "program_latency_ns": 100000, "channels": 32,
  "dies_per_channel": 8, "planes_per_die": 4, "pages_per_block": 256,
  "channel_width_bits": 8, "channel_transfer_rate_mtps": 1600, "queue_depth": 128,
  "aggregate_bandwidth_bytes_per_s": 1536000000000, "hbm_cache_bytes": 0,
  "reference_sample_rate": 0.01, "reference_warmup_requests": 1024, "time_scale": 1,
  "timing_tolerance_ns": 10000, "charge_filter": "per_launch_page",
  "pools": [{"id": 0, "kind": "hbf", "read_latency_ns": 20000,
             "bandwidth_bytes_per_s": 1536000000000, "stacks": 1, "page_bytes": 4096)"
                        << (provider.empty() ? "" : ", \"read_latency_provider\": " + provider)
                        << "}]\n}\n";
    return path;
}

}  // namespace

int main()
{
    const auto plain = write_profile("", "plain");
    const auto p0 = hbfsim::load_profile(plain);
    CHECK(p0.pools.size() == 1 && p0.pools[0].read_latency_provider.empty());

    const auto model = write_profile(
        R"({"provider":"model","source":"static","classes":2,"read_latency_ns":[5000,20000]})", "model");
    const auto p1 = hbfsim::load_profile(model);
    CHECK(!p1.pools[0].read_latency_provider.empty());
    const auto c = hbfsim::fast_latency::parse_config(p1.pools[0].read_latency_provider);
    CHECK(c.provider == hbfsim::fast_latency::Provider::Model && c.classes == 2);
    CHECK(c.read_latency_ns[0] == 5000 && c.read_latency_ns[1] == 20000);

    const auto bad = write_profile(R"({"provider":"model","source":"static","classes":3,"read_latency_ns":[1,2,3]})", "bad");
    bool threw = false;
    try {
        (void)hbfsim::load_profile(bad);
    } catch (const hbfsim::ProfileError&) {
        threw = true;
    }
    CHECK(threw);
    for (const auto& p : {plain, model, bad}) std::filesystem::remove(p);

    // The C API an external model (MQSim, a thermal model) calls to publish
    // per-class read latencies: argument checks without a context.
    const std::uint64_t two[2] = {5000, 20000};
    CHECK(hbfsim_fast_latency_publish(nullptr, two, 2, 0) == HBFSIM_INVALID_ARGUMENT);
    std::puts("fast_latency_profile: all checks passed");
    return 0;
}
