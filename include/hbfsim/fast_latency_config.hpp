#pragma once

// Configuration of the FAST settle read-latency provider
// (include/hbfsim/fast_latency.hpp), from JSON: the pool key
// "read_latency_provider" of a profile, or the file named by
// HBFSIM_FAST_LATENCY_CONFIG (which takes precedence). Host only.
//
//   {"provider": "fixed"}
//       the profile's pool read latency for every page (default).
//   {"provider": "model", "source": "static", "classes": C, "class_shift": S,
//    "read_latency_ns": [C values]}
//   {"provider": "model", "source": "schedule", "classes": C, "class_shift": S,
//    "period_ms": P, "steps": [[C values], ...], "repeat": true}
//       step i from i x P ms after the context starts timing; the host
//       publishes a new table at every step boundary it observes.
//   {"provider": "model", "source": "thermal", "classes": C, "class_shift": S,
//    "period_ms": P, "read_latency_ns": [C values], "temperature_file": F,
//    "light_k": L, "severe_k": V, "shutdown_k": X, "multiplier": [m0, m1, m2, m3]}
//       every P ms the host reads a temperature in kelvin from F (first number
//       in the file), takes the derating level of the eq3 thermal observer's
//       thresholds and publishes the class latencies times that level's
//       multiplier.
//   {"provider": "model", "source": "api", "classes": C, "class_shift": S,
//    "read_latency_ns": [C values]}
//       initial table; later tables come from hbfsim_fast_latency_publish.

#include <hbfsim/fast_latency.hpp>

#include <json.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace hbfsim::fast_latency {

struct Config {
    Provider provider{Provider::Fixed};
    Source source{Source::Static};
    std::uint32_t classes{1};
    std::uint32_t class_shift{0};
    std::vector<std::uint64_t> read_latency_ns;  // current / initial table
    std::uint64_t period_ns{0};
    std::vector<std::vector<std::uint64_t>> steps;
    bool repeat{true};
    std::string temperature_file;
    double light_k{0}, severe_k{0}, shutdown_k{0};
    std::array<double, 4> multiplier{1.0, 1.0, 1.0, 1.0};
};

inline Config parse_config_json(const nlohmann::json& json)
{
    const auto fail = [](const std::string& what) -> void {
        throw std::invalid_argument("read_latency_provider: " + what);
    };
    if (!json.is_object()) fail("must be a JSON object");
    Config c{};
    const auto provider = json.value("provider", std::string("fixed"));
    if (provider == "fixed") {
        for (const auto& [key, value] : json.items()) {
            if (key != "provider") fail("unknown key for the fixed provider: " + key);
        }
        return c;
    }
    if (provider != "model") fail("provider must be fixed or model");
    c.provider = Provider::Model;
    static const std::set<std::string> allowed{
        "provider", "source", "classes", "class_shift", "read_latency_ns", "period_ms",
        "steps", "repeat", "temperature_file", "light_k", "severe_k", "shutdown_k",
        "multiplier"};
    for (const auto& [key, value] : json.items()) {
        if (!allowed.contains(key)) fail("unknown key: " + key);
    }
    const auto source = json.value("source", std::string("static"));
    if (source == "static") c.source = Source::Static;
    else if (source == "schedule") c.source = Source::Schedule;
    else if (source == "thermal") c.source = Source::Thermal;
    else if (source == "api") c.source = Source::Api;
    else fail("source must be static, schedule, thermal or api");
    c.classes = json.value("classes", std::uint32_t{1});
    c.class_shift = json.value("class_shift", std::uint32_t{0});
    if (!valid_classes(c.classes)) fail("classes must be a power of two in [1, 256]");
    if (c.class_shift > kMaxClassShift) fail("class_shift must be <= 31");
    const auto latencies = [&](const nlohmann::json& list) {
        if (!list.is_array() || list.size() != c.classes) fail("a latency list needs one value per class");
        std::vector<std::uint64_t> out;
        for (const auto& v : list) {
            if (!v.is_number_unsigned() || v.get<std::uint64_t>() == 0) fail("latencies must be positive integers (ns)");
            out.push_back(v.get<std::uint64_t>());
        }
        return out;
    };
    if (c.source == Source::Schedule) {
        if (!json.contains("steps") || !json.at("steps").is_array() || json.at("steps").empty())
            fail("schedule needs steps");
        for (const auto& step : json.at("steps")) c.steps.push_back(latencies(step));
        c.read_latency_ns = c.steps.front();
        c.repeat = json.value("repeat", true);
    } else {
        if (!json.contains("read_latency_ns")) fail("read_latency_ns is required");
        c.read_latency_ns = latencies(json.at("read_latency_ns"));
    }
    if (c.source == Source::Schedule || c.source == Source::Thermal) {
        const auto period_ms = json.value("period_ms", 0.0);
        if (!(period_ms > 0)) fail("period_ms must be positive");
        c.period_ns = static_cast<std::uint64_t>(period_ms * 1e6);
    }
    if (c.source == Source::Thermal) {
        c.temperature_file = json.value("temperature_file", std::string());
        if (c.temperature_file.empty()) fail("thermal needs temperature_file");
        c.light_k = json.value("light_k", 0.0);
        c.severe_k = json.value("severe_k", 0.0);
        c.shutdown_k = json.value("shutdown_k", 0.0);
        if (!(c.light_k > 0 && c.light_k < c.severe_k && c.severe_k < c.shutdown_k))
            fail("thermal needs 0 < light_k < severe_k < shutdown_k");
        const auto& m = json.at("multiplier");
        if (!m.is_array() || m.size() != 4) fail("multiplier needs four entries (levels 0-3)");
        for (std::size_t i = 0; i < 4; ++i) {
            c.multiplier[i] = m[i].get<double>();
            if (!(c.multiplier[i] > 0)) fail("multipliers must be positive");
        }
    }
    return c;
}

inline Config parse_config(const std::string& text)
{
    return parse_config_json(nlohmann::json::parse(text));
}

// The configuration of a run. provider_env: HBFSIM_FAST_LATENCY_PROVIDER
// (null/empty = not set; "fixed" forces the fixed provider; "model" requires
// a model table); config_path_env: HBFSIM_FAST_LATENCY_CONFIG (a JSON file,
// takes precedence over the profile); profile_json: the profile pool's
// read_latency_provider object as text (empty = none).
inline Config choose_config(const char* provider_env, const char* config_path_env,
                            const std::string& profile_json)
{
    const std::string provider = provider_env != nullptr ? provider_env : "";
    if (!provider.empty() && provider != "fixed" && provider != "model") {
        throw std::invalid_argument("HBFSIM_FAST_LATENCY_PROVIDER must be fixed or model");
    }
    if (provider == "fixed") return Config{};
    Config c{};
    if (config_path_env != nullptr && *config_path_env != '\0') {
        std::ifstream in(config_path_env);
        if (!in) throw std::invalid_argument(std::string("cannot read ") + config_path_env);
        std::stringstream text;
        text << in.rdbuf();
        c = parse_config(text.str());
    } else if (!profile_json.empty()) {
        c = parse_config(profile_json);
    }
    if (provider == "model" && c.provider != Provider::Model) {
        throw std::invalid_argument(
            "HBFSIM_FAST_LATENCY_PROVIDER=model needs a model table (HBFSIM_FAST_LATENCY_CONFIG "
            "or the profile pool's read_latency_provider)");
    }
    return c;
}

// First number in the file, in kelvin; NaN when it cannot be read.
inline double read_temperature_k(const std::string& path)
{
    std::ifstream in(path);
    double value = std::numeric_limits<double>::quiet_NaN();
    if (!(in >> value)) return std::numeric_limits<double>::quiet_NaN();
    return value;
}

// Per-class read latencies of a model configuration at elapsed_ns after the
// start, at the given temperature (thermal source only).
inline std::vector<std::uint64_t> model_read_latency(const Config& c, std::uint64_t elapsed_ns,
                                                     double temperature_k)
{
    switch (c.source) {
    case Source::Schedule:
        return ScheduleSource{c.period_ns, c.steps, c.repeat}.at(elapsed_ns);
    case Source::Thermal:
        return ThermalLevelSource{c.read_latency_ns, c.light_k, c.severe_k, c.shutdown_k,
                                  c.multiplier}
            .at(temperature_k);
    case Source::Static:
    case Source::Api:
        break;
    }
    return c.read_latency_ns;
}

}  // namespace hbfsim::fast_latency
