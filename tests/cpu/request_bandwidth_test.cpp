// The profile pool key bandwidth_by_request_bytes: the pool's bandwidth as a
// function of the bytes one warp instruction reads from one page (a table of
// [bytes, bytes per second] points). The FAST settle bandwidth term uses the
// launch's smallest measured request size when the key is set; HBF profiles
// leave it unset. Checks: profile parsing and refusals, the settle-area table
// built from it, the lookup, and the PTX pass emitting the measurement only
// when asked.
#include "transform.hpp"

#include <hbfsim/fast_settle.hpp>
#include <hbfsim/profile.hpp>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,    \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace {

namespace fs = hbfsim::fast_settle;

std::filesystem::path write_profile(const std::string& key, const char* tag)
{
    const auto path = std::filesystem::temp_directory_path() /
                      (std::string("hbfsim-request-bw-") + tag + ".json");
    std::ofstream(path) << R"({
  "name": "arch-a3-request", "capacity_bytes": 549755813888, "page_bytes": 4096,
  "read_latency_ns": 20000, "program_latency_ns": 100000, "channels": 32,
  "dies_per_channel": 8, "planes_per_die": 4, "pages_per_block": 256,
  "channel_width_bits": 8, "channel_transfer_rate_mtps": 1600, "queue_depth": 128,
  "aggregate_bandwidth_bytes_per_s": 1536000000000, "hbm_cache_bytes": 0,
  "reference_sample_rate": 0.01, "reference_warmup_requests": 1024, "time_scale": 1,
  "timing_tolerance_ns": 10000, "charge_filter": "per_launch_page",
  "pools": [{"id": 0, "kind": "hbf", "read_latency_ns": 20000,
             "bandwidth_bytes_per_s": 51530000000, "stacks": 1, "page_bytes": 4096)"
                        << (key.empty() ? "" : ", \"bandwidth_by_request_bytes\": " + key)
                        << "}]\n}\n";
    return path;
}

bool refused(const std::string& key, const char* tag)
{
    const auto path = write_profile(key, tag);
    bool threw = false;
    try {
        (void)hbfsim::load_profile(path);
    } catch (const hbfsim::ProfileError&) {
        threw = true;
    }
    std::filesystem::remove(path);
    return threw;
}

const char* kModule = R"(.version 9.0
.target sm_120
.address_size 64

.visible .entry k(.param .u64 p)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [p];
    ld.global.nc.v4.u32 {%r0, %r1, %r2, %r3}, [%rd1];
    st.global.u32 [%rd1], %r0;
    ret;
}
)";

}  // namespace

int main()
{
    // Absent: empty (HBF profiles).
    const auto plain = write_profile("", "plain");
    CHECK(hbfsim::load_profile(plain).pools[0].bandwidth_by_request_bytes.empty());
    std::filesystem::remove(plain);

    // Present: points kept in order (the host-tier probe: 16 B 11.20, 32 B
    // 23.15, 64 B 44.94, 128 B 51.54 GB/s).
    const auto table = write_profile(
        R"([{"bytes":16,"bandwidth_bytes_per_s":11200000000},{"bytes":32,"bandwidth_bytes_per_s":23150000000},)"
        R"({"bytes":64,"bandwidth_bytes_per_s":44940000000},{"bytes":128,"bandwidth_bytes_per_s":51540000000}])",
        "table");
    const auto profile = hbfsim::load_profile(table);
    std::filesystem::remove(table);
    const auto& points = profile.pools[0].bandwidth_by_request_bytes;
    CHECK(points.size() == 4);
    CHECK(points[0].bytes == 16 && points[0].bandwidth_bytes_per_s == 11'200'000'000ULL);
    CHECK(points[3].bytes == 128 && points[3].bandwidth_bytes_per_s == 51'540'000'000ULL);

    // Refused: not an array, empty, sizes not increasing, a zero, too many.
    CHECK(refused(R"({"bytes":16})", "object"));
    CHECK(refused("[]", "empty"));
    CHECK(refused(R"([{"bytes":64,"bandwidth_bytes_per_s":1},{"bytes":32,"bandwidth_bytes_per_s":1}])", "order"));
    CHECK(refused(R"([{"bytes":0,"bandwidth_bytes_per_s":1}])", "zero"));
    CHECK(refused(R"([{"bytes":16,"bandwidth_bytes_per_s":0}])", "zero_bw"));
    std::string nine = "[";
    for (int i = 1; i <= 9; ++i)
        nine += std::string(i > 1 ? "," : "") + "{\"bytes\":" + std::to_string(16 * i) + ",\"bandwidth_bytes_per_s\":1000}";
    CHECK(refused(nine + "]", "nine"));

    // The settle-area table: per-page stack transfer at each point, in ps
    // (4 KiB on one stack at 44.94 GB/s: ceil(4096e12 / 44.94e9) ps).
    fs::RequestBandwidth t{};
    CHECK(fs::request_bandwidth_table(t, points, 4096, 1, 1));
    CHECK(t.count == 4);
    CHECK(t.bytes[2] == 64);
    CHECK(t.stack_transfer_ps[2] == (4096ULL * 1'000'000'000'000ULL + 44'940'000'000ULL - 1) / 44'940'000'000ULL);
    // time scale and stacks as describe(): bytes x stacks x 1e12 / bandwidth, times the scale.
    fs::RequestBandwidth t2{};
    CHECK(fs::request_bandwidth_table(t2, points, 4096, 2, 3));
    CHECK(t2.stack_transfer_ps[3] == 3 * ((8192ULL * 1'000'000'000'000ULL + 51'540'000'000ULL - 1) / 51'540'000'000ULL));
    fs::RequestBandwidth none{};
    CHECK(fs::request_bandwidth_table(none, std::vector<hbfsim::RequestBandwidthPoint>{}, 4096, 1, 1) &&
          none.count == 0);

    // Lookup: the largest point at or below the request size; below the
    // first point the first; unknown size or no table: the fallback.
    CHECK(fs::request_stack_ps(t, 64, 7) == t.stack_transfer_ps[2]);
    CHECK(fs::request_stack_ps(t, 100, 7) == t.stack_transfer_ps[2]);
    CHECK(fs::request_stack_ps(t, 4096, 7) == t.stack_transfer_ps[3]);
    CHECK(fs::request_stack_ps(t, 8, 7) == t.stack_transfer_ps[0]);
    CHECK(fs::request_stack_ps(t, 0, 7) == 7);
    CHECK(fs::request_stack_ps(none, 64, 7) == 7);
    // The slot word holds the launch's smallest request size as a maximum.
    CHECK(fs::request_bytes_of_word(fs::request_bytes_word(128)) == 128);
    CHECK(fs::request_bytes_word(64) > fs::request_bytes_word(128));
    CHECK(fs::request_bytes_of_word(0) == 0);

    // Memory without L2 copies: bytes loaded, never less than the pages.
    CHECK(fs::pages_of_reads(10, 40'960, 12) == 10);
    CHECK(fs::pages_of_reads(10, 40'961, 12) == 11);
    CHECK(fs::pages_of_reads(10, 409'600, 12) == 100);
    CHECK(fs::pages_of_reads(10, 64, 12) == 10);
    CHECK(t.every_read == 0);
    // Repeated reads: 1000 thousandths where unset, linear between points.
    fs::RequestBandwidth r{};
    CHECK(fs::repeated_transfer_pages(r, 10, 40'960, 12) == 10);
    CHECK(fs::repeated_transfer_pages(r, 10, 163'840, 12) == 40);
    r.repeat_milli[0] = 1000; r.repeat_milli[1] = 1200; r.repeat_milli[2] = 1600;
    r.repeat_milli[3] = 2000; r.repeat_milli[4] = 2400;
    CHECK(fs::repeated_transfer_pages(r, 100, 100 * 4096, 12) == 100);
    CHECK(fs::repeated_transfer_pages(r, 100, 150 * 4096, 12) == 165);
    CHECK(fs::repeated_transfer_pages(r, 100, 300 * 4096, 12) == 420);
    CHECK(fs::repeated_transfer_pages(r, 100, 6400 * 4096, 12) == 15'360);

#if defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    // The pass measures request sizes only when asked.
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = kModule;
    request.fast_settle = true;
    const auto off = hbfsim::ptx::transform_ptx(request);
    // (the embedded device helper has its own match.any; the measurement's
    // registers are %hbfsim_slq_<n>)
    CHECK(off.output_ptx.find("%hbfsim_slq_") == std::string::npos);
    request.request_bytes = true;
    const auto on = hbfsim::ptx::transform_ptx(request);
    CHECK(on.output_ptx.find("match.any.sync.b64 %hbfsim_slq_") != std::string::npos);
    CHECK(on.output_ptx.find("mul.lo.u32 %hbfsim_slq_1, %hbfsim_slq_1, 16;") != std::string::npos);
    CHECK(on.output_ptx.find("red.relaxed.gpu.global.max.u64 [%hbfsim_slw_") != std::string::npos);
#endif
#if defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    // Loads of memory the L2 cache does not keep claim their lines each time.
    request.request_bytes = false;
    CHECK(off.output_ptx.find("%hbfsim_slm_") == std::string::npos);
    request.fast_every_read = true;
    const auto each = hbfsim::ptx::transform_ptx(request);
    CHECK(each.output_ptx.find("match.any.sync.b64 %hbfsim_slm_1, %hbfsim_slo_1, %hbfsim_slm_1;") != std::string::npos);
#endif
    std::puts("request_bandwidth: all checks passed");
    return 0;
}