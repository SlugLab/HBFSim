// Thermal hook of hbfsimd: the daemon reports every MQSim page read and program
// to the thermal observer with its energy, and the default derating policy
// slows admission when the RC model starts above the light threshold.
#include <hbfsim/api.h>
#include <hbfsim/protocol.hpp>

#include "../../src/cuda_runtime/context.hpp"

#include <json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

[[noreturn]] void fail(const char* expression, int line)
{
    std::fprintf(stderr, "thermal daemon CHECK failed at line %d: %s\n", line,
                 expression);
    std::exit(1);
}

#define CHECK(expression)                                                       \
    do {                                                                        \
        if (!(expression)) {                                                    \
            fail(#expression, __LINE__);                                        \
        }                                                                       \
    } while (false)

constexpr std::uint64_t kReads = 32;
constexpr std::uint64_t kPrograms = 4;
constexpr std::uint32_t kPageBytes = 16384;

hbfsim::HbfRequest page_request(std::uint64_t id, std::uint64_t page,
                                hbfsim::RequestOperation operation)
{
    return hbfsim::HbfRequest{
        .request_id = id,
        .sequence = id,
        .arrival_ns = 0,
        .logical_address = page * kPageBytes,
        .deadline_ns = 0,
        .bytes = kPageBytes,
        .range_id = 1,
        .stream_id = 0,
        .operation = static_cast<std::uint32_t>(operation),
        .page_generation = 1,
        .flags = 0,
    };
}

struct Run {
    std::vector<hbfsim::HbfCompletion> completions;
    nlohmann::json report;
    bool has_report{false};
};

// Pushes one batch while the daemon is stopped, so every request of the batch
// is admitted in one dispatcher pass, then waits for all of it.
void submit_batch(hbfsim_context* context,
                  const std::vector<hbfsim::HbfRequest>& batch,
                  std::vector<hbfsim::HbfCompletion>& out)
{
    hbfsim::runtime::pause_daemon_for_test(context, true);
    std::vector<std::uint64_t> tickets;
    for (const auto& request : batch) {
        std::uint64_t ticket = 0;
        CHECK(hbfsim::runtime::submit_without_wait_for_test(
                  context, request, &ticket) == HBFSIM_OK);
        tickets.push_back(ticket);
    }
    hbfsim::runtime::pause_daemon_for_test(context, false);
    for (std::size_t index = 0; index < batch.size(); ++index) {
        hbfsim::HbfCompletion completion{};
        CHECK(hbfsim::runtime::wait_for_completion_for_test(
                  context, tickets[index], batch[index].request_id,
                  &completion) == HBFSIM_OK);
        CHECK(completion.status ==
              static_cast<std::uint32_t>(hbfsim::RequestStatus::Ready));
        out.push_back(completion);
    }
}

Run run_stream(const char* daemon, const std::string& profile,
               const std::string& thermal_config)
{
    const auto report_dir =
        std::filesystem::temp_directory_path() /
        ("hbfsim-thermal-daemon-" + std::to_string(::getpid()));
    std::filesystem::remove_all(report_dir);
    std::filesystem::create_directories(report_dir);
    if (thermal_config.empty()) {
        ::unsetenv("HBFSIM_THERMAL_CONFIG");
    } else {
        ::setenv("HBFSIM_THERMAL_CONFIG", thermal_config.c_str(), 1);
    }
    const std::string report_dir_string = report_dir.string();
    hbfsim_options options{
        .profile_path = profile.c_str(),
        .report_dir = report_dir_string.c_str(),
        .mode = 0,
        .ring_capacity = 64,
        .request_timeout_ns = 20'000'000'000,
    };
    hbfsim_context* context = nullptr;
    CHECK(hbfsim::runtime::create_cpu_test_context(&options, daemon,
                                                    &context) == HBFSIM_OK);
    Run run;
    std::vector<hbfsim::HbfRequest> reads;
    for (std::uint64_t index = 0; index < kReads; ++index) {
        reads.push_back(page_request(index + 1, index,
                                     hbfsim::RequestOperation::Read));
    }
    submit_batch(context, reads, run.completions);
    std::vector<hbfsim::HbfRequest> programs;
    for (std::uint64_t index = 0; index < kPrograms; ++index) {
        programs.push_back(page_request(kReads + index + 1, 1000 + index,
                                        hbfsim::RequestOperation::Write));
    }
    submit_batch(context, programs, run.completions);
    const auto daemon_pid = hbfsim::runtime::daemon_pid_for_test(context);
    hbfsim_context_destroy(context);
    int status = 0;
    CHECK(::waitpid(daemon_pid, &status, WNOHANG) == -1);
    const auto report_path = report_dir / "thermal-report.json";
    run.has_report = std::filesystem::exists(report_path);
    if (run.has_report) {
        std::ifstream input(report_path);
        run.report = nlohmann::json::parse(input);
    }
    std::filesystem::remove_all(report_dir);
    ::unsetenv("HBFSIM_THERMAL_CONFIG");
    return run;
}

std::uint64_t last_read_completion_ns(const Run& run)
{
    std::uint64_t last = 0;
    for (std::size_t index = 0; index < kReads; ++index) {
        last = std::max(last, run.completions[index].modeled_completion_ns);
    }
    return last;
}

std::string write_config(const std::string& path, const nlohmann::json& value)
{
    std::ofstream output(path);
    output << value.dump(2) << '\n';
    CHECK(output.good());
    return path;
}

void check_reported_activity(const Run& run)
{
    CHECK(run.has_report);
    const auto& thermal = run.report.at("thermal");
    const auto& read = thermal.at("operations").at("read");
    const auto& program = thermal.at("operations").at("program");
    // One started media operation per page read and per page program, each
    // with energy = declared power x modeled occupancy > 0.
    CHECK(read.at("started").get<std::uint64_t>() == kReads);
    CHECK(read.at("with_energy").get<std::uint64_t>() == kReads);
    CHECK(read.at("energy_j").get<double>() > 0.0);
    CHECK(program.at("started").get<std::uint64_t>() == kPrograms);
    CHECK(program.at("with_energy").get<std::uint64_t>() == kPrograms);
    CHECK(program.at("energy_j").get<double>() > 0.0);
    // The observer integrated the same energy into the RC model.
    const auto observed = thermal.at("observer_energy_j").at("hbf_stack").get<double>();
    const auto summed = read.at("energy_j").get<double>() + program.at("energy_j").get<double>();
    CHECK(observed > 0.0);
    CHECK(std::abs(observed - summed) <= 1e-9 * summed + 1e-15);
    CHECK(thermal.at("completed").get<std::uint64_t>() == kReads + kPrograms);
}

}  // namespace

int main(int argc, char** argv)
{
    CHECK(argc == 4);
    const char* daemon = argv[1];
    const std::string default_config = argv[2];
    const std::string profile = argv[3];

    const auto baseline = run_stream(daemon, profile, "");
    CHECK(!baseline.has_report);
    CHECK(baseline.completions.size() == kReads + kPrograms);

    nlohmann::json config;
    {
        std::ifstream input(default_config);
        CHECK(input.good());
        config = nlohmann::json::parse(input);
    }
    const auto light_k = config.at("derating").at("light_k").get<double>();
    const auto scratch = std::filesystem::temp_directory_path() /
                         ("hbfsim-thermal-config-" + std::to_string(::getpid()));
    std::filesystem::create_directories(scratch);

    auto cold_config = config;
    cold_config["initial_temperature_k"] = light_k - 40.0;
    auto hot_config = config;
    hot_config["initial_temperature_k"] = light_k + 5.0;
    const auto cold = run_stream(
        daemon, profile, write_config((scratch / "cold.json").string(), cold_config));
    const auto hot = run_stream(
        daemon, profile, write_config((scratch / "hot.json").string(), hot_config));

    check_reported_activity(cold);
    check_reported_activity(hot);

    // Below the threshold the hook only observes: every completion is
    // bit-identical to the run without a thermal configuration.
    CHECK(cold.completions.size() == baseline.completions.size());
    for (std::size_t index = 0; index < cold.completions.size(); ++index) {
        CHECK(cold.completions[index].request_id == baseline.completions[index].request_id);
        CHECK(cold.completions[index].modeled_completion_ns ==
              baseline.completions[index].modeled_completion_ns);
        CHECK(cold.completions[index].modeled_ns == baseline.completions[index].modeled_ns);
    }
    CHECK(cold.report.at("thermal").at("derating").at("delayed_requests").get<std::uint64_t>() == 0);
    CHECK(cold.report.at("thermal").at("derating").at("levels").at(0).get<std::uint64_t>() ==
          kReads + kPrograms);

    // Above the threshold the default policy spaces admissions: same bytes,
    // later last completion, so lower modeled read throughput.
    CHECK(hot.report.at("thermal").at("derating").at("delayed_requests").get<std::uint64_t>() > 0);
    CHECK(hot.report.at("thermal").at("derating").at("levels").at(0).get<std::uint64_t>() <
          kReads + kPrograms);
    const auto cold_last = last_read_completion_ns(cold);
    const auto hot_last = last_read_completion_ns(hot);
    CHECK(cold_last > 0);
    CHECK(hot_last > cold_last);
    const double bytes = static_cast<double>(kReads * kPageBytes);
    for (const auto* run : {&cold, &hot}) {
        const auto& thermal = run->report.at("thermal");
        std::printf("thermal_daemon %s derating=%s temperature_k=%s operations=%s\n",
                    run == &cold ? "cold" : "hot",
                    thermal.at("derating").at("levels").dump().c_str(),
                    thermal.at("temperature_k").dump().c_str(),
                    thermal.at("operations").dump().c_str());
    }
    std::printf("thermal_daemon cold_read_bytes_per_s=%.6g hot_read_bytes_per_s=%.6g\n",
                bytes * 1e9 / static_cast<double>(cold_last),
                bytes * 1e9 / static_cast<double>(hot_last));

    // A thermal configuration that cannot be read stops the daemon instead of
    // running silently without the model.
    {
        ::setenv("HBFSIM_THERMAL_CONFIG", (scratch / "missing.json").c_str(), 1);
        const auto report_dir = scratch / "reports";
        std::filesystem::create_directories(report_dir);
        const std::string report_dir_string = report_dir.string();
        hbfsim_options options{
            .profile_path = profile.c_str(),
            .report_dir = report_dir_string.c_str(),
            .mode = 0,
            .ring_capacity = 4,
            .request_timeout_ns = 20'000'000,
        };
        hbfsim_context* context = nullptr;
        CHECK(hbfsim::runtime::create_cpu_test_context(&options, daemon,
                                                        &context) != HBFSIM_OK);
        CHECK(context == nullptr);
        ::unsetenv("HBFSIM_THERMAL_CONFIG");
    }
    std::filesystem::remove_all(scratch);
    std::printf("thermal_daemon PASS\n");
    return 0;
}
