#include "thermal_hook.hpp"

#include <json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace hbfsim::host_service {
namespace {

using Json = nlohmann::json;

void need(bool ok, const char* why)
{
    if (!ok) {
        throw std::invalid_argument(std::string("thermal config: ") + why);
    }
}

Json read_json(const std::filesystem::path& path)
{
    std::ifstream input(path);
    if (!input.good()) {
        throw std::invalid_argument("thermal config cannot be read: " +
                                    path.string());
    }
    return Json::parse(input);
}

eq3_thermal::RuntimeMode parse_mode(const Json& config)
{
    const auto mode = config.at("mode").get<std::string>();
    if (mode == "shadow") return eq3_thermal::RuntimeMode::Shadow;
    if (mode == "read_only") return eq3_thermal::RuntimeMode::ReadOnly;
    throw std::invalid_argument(
        "thermal config: mode must be shadow or read_only");
}

eq3_thermal::ThermalModelConfig parse_model(const Json& config)
{
    auto model = eq3_thermal::model_config_from_text(
        config.at("thermal_model_text").get<std::string>());
    if (config.contains("initial_temperature_k")) {
        const auto value = config.at("initial_temperature_k").get<double>();
        need(std::isfinite(value) && value > 0, "invalid initial_temperature_k");
        for (auto& node : model.nodes) {
            node.initial_temperature_k = value;
        }
        eq3_thermal::validate_model_config(model);
    }
    return model;
}

std::array<std::uint64_t, 4> parse_gaps(const Json& config)
{
    const auto& gaps = config.at("derating").at("min_arrival_gap_ns");
    need(gaps.is_array() && gaps.size() == 4,
         "derating.min_arrival_gap_ns needs four entries (levels 0-3)");
    std::array<std::uint64_t, 4> result{};
    for (std::size_t index = 0; index < 4; ++index) {
        need(gaps[index].is_number_unsigned() || gaps[index] == 0,
             "derating gaps must be non-negative integers");
        result[index] = gaps[index].get<std::uint64_t>();
    }
    return result;
}

}  // namespace

struct ThermalHook::Settings {
    std::string evidence;
    eq3_thermal::RuntimeMode mode{};
    eq3_thermal::ThermalModelConfig model;
    std::map<std::string, std::map<std::string, double>> power_w;
    std::vector<std::string> components;
    double light_k{}, severe_k{}, shutdown_k{};
    std::array<std::uint64_t, 4> gaps{};
};

ThermalHook::Settings ThermalHook::parse(const std::filesystem::path& path)
{
    const auto config = read_json(path);
    need(config.at("schema_version").get<int>() == 1,
         "unsupported schema_version");
    Settings settings;
    settings.evidence = config.at("evidence").get<std::string>();
    settings.mode = parse_mode(config);
    settings.model = parse_model(config);
    const auto is_node = [&](const std::string& id) {
        return std::any_of(settings.model.nodes.begin(), settings.model.nodes.end(),
                           [&](const auto& node) { return node.id == id; });
    };
    for (const auto* operation : {"read", "program"}) {
        auto power = config.at("power_w").at(operation)
                         .get<std::map<std::string, double>>();
        need(!power.empty(),
             "power_w needs at least one component per operation");
        for (const auto& [component, watts] : power) {
            need(is_node(component),
                 "power_w names a component that is not a model node");
            need(std::isfinite(watts) && watts >= 0, "invalid power value");
        }
        settings.power_w[operation] = std::move(power);
    }
    const auto& derating = config.at("derating");
    settings.components =
        derating.at("components").get<std::vector<std::string>>();
    settings.light_k = derating.at("light_k").get<double>();
    settings.severe_k = derating.at("severe_k").get<double>();
    settings.shutdown_k = derating.at("shutdown_k").get<double>();
    need(!settings.components.empty() && settings.light_k > 0 &&
             settings.light_k < settings.severe_k &&
             settings.severe_k < settings.shutdown_k,
         "derating needs components and light_k < severe_k < shutdown_k");
    for (const auto& component : settings.components) {
        need(is_node(component), "derating component is not a model node");
    }
    settings.gaps = parse_gaps(config);
    return settings;
}

std::unique_ptr<ThermalHook> ThermalHook::from_environment(
    MqsimOnlineEngine& engine)
{
    const char* path = std::getenv("HBFSIM_THERMAL_CONFIG");
    if (path == nullptr || *path == '\0') {
        return nullptr;
    }
    return std::make_unique<ThermalHook>(path, engine);
}

ThermalHook::ThermalHook(const std::filesystem::path& config_path,
                         MqsimOnlineEngine& engine)
    : ThermalHook(config_path, engine, parse(config_path))
{
}

ThermalHook::ThermalHook(const std::filesystem::path& config_path,
                         MqsimOnlineEngine& engine, Settings settings)
    : config_path_(config_path),
      evidence_(std::move(settings.evidence)),
      mode_(settings.mode),
      model_(std::move(settings.model)),
      observer_(mode_, model_),
      adapter_(engine, observer_),
      power_w_(std::move(settings.power_w)),
      components_(std::move(settings.components)),
      light_k_(settings.light_k),
      severe_k_(settings.severe_k),
      shutdown_k_(settings.shutdown_k),
      policy_(settings.gaps)
{
    operations_["read"] = {};
    operations_["program"] = {};
    for (const auto& node : model_.nodes) {
        max_temperature_k_.push_back(node.initial_temperature_k);
    }
}

unsigned ThermalHook::derating_level() const
{
    const auto advice =
        observer_.advise(components_, light_k_, severe_k_, shutdown_k_);
    return advice.value_or(0U);
}

HbfRequest ThermalHook::before_submit(const HbfRequest& request)
{
    drain();
    const auto level = derating_level();
    ++levels_[std::min(level, 3U)];
    auto scheduled = request;
    scheduled.arrival_ns = policy_.arrival_ns(request.arrival_ns, level);
    if (scheduled.arrival_ns != request.arrival_ns) {
        ++delayed_requests_;
        added_delay_ns_ += scheduled.arrival_ns - request.arrival_ns;
    }
    const bool program =
        request.operation == static_cast<std::uint32_t>(RequestOperation::Write);
    eq3_thermal::ObservedEvent metadata;
    metadata.operation = program ? "program" : "read";
    metadata.source = "demand";
    metadata.physical_type = "HBF";
    metadata.stack_id = "UNKNOWN_REQUEST_LEVEL";
    metadata.evidence = "ENGINEERING_FIXTURE_REQUEST_OCCUPANCY";
    metadata.component_power_w = power_w_.at(metadata.operation);
    adapter_.bind(scheduled.request_id, std::move(metadata));
    return scheduled;
}

void ThermalHook::after_completion()
{
    drain();
}

void ThermalHook::drain()
{
    adapter_.drain_to_current_time();
    account_journal();
}

void ThermalHook::account_journal()
{
    const auto& journal = observer_.journal();
    for (; journal_seen_ < journal.size(); ++journal_seen_) {
        const auto& event = journal[journal_seen_];
        if (event.phase == eq3_thermal::Phase::Start) {
            double power = 0;
            for (const auto& [component, watts] : event.component_power_w) {
                (void)component;
                power += watts;
            }
            ++operations_[event.operation].started;
            open_[event.operation_id] = {event.operation, event.time_ns, power};
        } else if (event.phase == eq3_thermal::Phase::End) {
            const auto open = open_.find(event.operation_id);
            if (open == open_.end()) {
                throw std::logic_error("thermal hook: end without start");
            }
            const double energy =
                open->second.power_w *
                static_cast<double>(event.time_ns - open->second.start_ns) * 1e-9;
            auto& stats = operations_[open->second.operation];
            stats.energy_j += energy;
            if (energy > 0) {
                ++stats.with_energy;
            }
            open_.erase(open);
        } else if (event.phase == eq3_thermal::Phase::Complete) {
            ++completed_;
        }
    }
    if (const auto* model = observer_.model()) {
        const auto& temperatures = model->temperatures_k();
        for (std::size_t index = 0; index < temperatures.size(); ++index) {
            max_temperature_k_[index] =
                std::max(max_temperature_k_[index], temperatures[index]);
        }
    }
}

void ThermalHook::write_report(const std::filesystem::path& file)
{
    drain();
    // Complete events carry the reported (bandwidth-bounded) completion time,
    // which can lie past the media clock; consume them too.
    std::uint64_t last = observer_.time_ns();
    for (const auto& event : observer_.checkpoint().pending) {
        last = std::max(last, event.time_ns);
    }
    observer_.advance_to(last);
    account_journal();

    Json report;
    auto& thermal = report["thermal"];
    thermal["config"] = config_path_.string();
    thermal["evidence"] = evidence_;
    thermal["mode"] = mode_ == eq3_thermal::RuntimeMode::Shadow ? "shadow" : "read_only";
    thermal["time_ns"] = observer_.time_ns();
    thermal["completed"] = completed_;
    for (const auto& [operation, stats] : operations_) {
        thermal["operations"][operation] = {
            {"started", stats.started},
            {"with_energy", stats.with_energy},
            {"energy_j", stats.energy_j},
        };
    }
    thermal["observer_energy_j"] = observer_.energy_j();
    Json initial = Json::object(), final_k = Json::object(), max_k = Json::object();
    for (std::size_t index = 0; index < model_.nodes.size(); ++index) {
        const auto& id = model_.nodes[index].id;
        initial[id] = model_.nodes[index].initial_temperature_k;
        if (const auto* model = observer_.model()) {
            final_k[id] = model->temperatures_k()[index];
            max_k[id] = max_temperature_k_[index];
        } else {
            final_k[id] = nullptr;
            max_k[id] = nullptr;
        }
    }
    thermal["temperature_k"] = {{"initial", initial}, {"final", final_k}, {"max", max_k}};
    thermal["derating"] = {
        {"policy", "minimum_arrival_gap"},
        {"components", components_},
        {"thresholds_k", {{"light", light_k_}, {"severe", severe_k_}, {"shutdown", shutdown_k_}}},
        {"min_arrival_gap_ns", policy_.gap_ns()},
        {"levels", levels_},
        {"delayed_requests", delayed_requests_},
        {"added_arrival_delay_ns", added_delay_ns_},
    };
    thermal["scope"] =
        "MQSim reference path of hbfsimd: page reads and page programs only; "
        "energy is configured power x MQSim request occupancy (admission to "
        "media end); link transfers, refresh and the GPU-local FAST path emit "
        "no events";
    std::ofstream output(file);
    output << report.dump(2) << '\n';
    if (!output.good()) {
        throw std::runtime_error("thermal report write failed");
    }
}

}  // namespace hbfsim::host_service
