#pragma once
// Thermal hook of hbfsimd's MQSim reference path. Created only when
// HBFSIM_THERMAL_CONFIG names a configuration file. It reports every MQSim
// request (page read or page program) to an ActivityObserver through the
// MqsimObserverAdapter, with the configured power per operation, and applies
// a derating policy to the arrival time of later requests.
#include <hbfsim/eq3_thermal/derating.hpp>
#include <hbfsim/eq3_thermal/mqsim_observer.hpp>
#include <hbfsim/mqsim_online.hpp>
#include <hbfsim/protocol.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace hbfsim::host_service {

class ThermalHook {
public:
    // nullptr when HBFSIM_THERMAL_CONFIG is unset or empty.
    static std::unique_ptr<ThermalHook> from_environment(
        MqsimOnlineEngine& engine);

    ThermalHook(const std::filesystem::path& config_path,
                MqsimOnlineEngine& engine);
    ThermalHook(const ThermalHook&) = delete;
    ThermalHook& operator=(const ThermalHook&) = delete;

    // Called right before a request goes to MQSim; returns the request to
    // submit (its arrival may be later than the given one).
    HbfRequest before_submit(const HbfRequest& request);
    // Called after each MQSim completion.
    void after_completion();
    // Brings the observer to the last reported event and writes the report.
    void write_report(const std::filesystem::path& file);

private:
    struct Settings;
    static Settings parse(const std::filesystem::path& config_path);
    ThermalHook(const std::filesystem::path& config_path,
                MqsimOnlineEngine& engine, Settings settings);

    struct OperationStats {
        std::uint64_t started{};
        std::uint64_t with_energy{};
        double energy_j{};
    };
    struct OpenOperation {
        std::string operation;
        std::uint64_t start_ns{};
        double power_w{};
    };

    void drain();
    void account_journal();
    unsigned derating_level() const;

    std::filesystem::path config_path_;
    std::string evidence_;
    eq3_thermal::RuntimeMode mode_;
    eq3_thermal::ThermalModelConfig model_;
    eq3_thermal::ActivityObserver observer_;
    eq3_thermal::MqsimObserverAdapter adapter_;
    std::map<std::string, std::map<std::string, double>> power_w_;
    std::vector<std::string> components_;
    double light_k_{}, severe_k_{}, shutdown_k_{};
    eq3_thermal::MinimumGapDerating policy_;
    std::array<std::uint64_t, 4> levels_{};
    std::uint64_t delayed_requests_{};
    std::uint64_t added_delay_ns_{};
    std::map<std::string, OperationStats> operations_;
    std::map<std::string, OpenOperation> open_;
    std::uint64_t completed_{};
    std::size_t journal_seen_{};
    std::vector<double> max_temperature_k_;
};

}  // namespace hbfsim::host_service
