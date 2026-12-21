// Kernels without a verified wait loop retain the native instruction and
// must be refused if they can access registered memory.
// Usage: tma_gate_refusal_test <ptxpass_hbf plugin> <tma_sm120.ptx>

#include "hbfsim/coverage.hpp"

#include <dlfcn.h>
#include <json.hpp>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

#define CHECK(expression) require(static_cast<bool>(expression), #expression)

constexpr const char* kRejected = " [tma_rejected:unchecked_tma_poll]";

}  // namespace

int main(int argc, char** argv)
{
    try {
        CHECK(argc == 3);
        void* plugin = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        CHECK(plugin != nullptr);
        using process_type = int (*)(const char*, int, char*);
        auto process =
            reinterpret_cast<process_type>(dlsym(plugin, "process_input"));
        CHECK(process != nullptr);

        std::ifstream ptx_input(argv[2]);
        const std::string ptx{std::istreambuf_iterator<char>(ptx_input), {}};
        const nlohmann::json request{
            {"input",
             {{"full_ptx", ptx},
              {"to_patch_kernel", "tma_sm120"},
              {"global_ebpf_map_info_symbol", "map_info"},
              {"ebpf_communication_data_symbol", "constData"}}},
            {"ebpf_instructions", nlohmann::json::array()},
        };
        const auto path =
            std::filesystem::temp_directory_path() /
            ("hbfsim-tma-gate-" + std::to_string(getpid()) + ".jsonl");
        std::filesystem::remove(path);
        setenv("HBFSIM_PASS_MANIFEST_PATH", path.c_str(), 1);
        std::vector<char> output(16 * 1024 * 1024);
        CHECK(process(request.dump().c_str(), static_cast<int>(output.size()),
                      output.data()) == 0);
        const auto response = nlohmann::json::parse(output.data());
        CHECK(response.at("output_ptx").get<std::string>().find(
                  "__hbfsim_tma_") == std::string::npos);

        std::ifstream manifest_input(path);
        const std::string manifest_json{
            std::istreambuf_iterator<char>(manifest_input), {}};
        std::filesystem::remove(path);
        const auto manifest = hbfsim::module_manifest_from_json(manifest_json);
        CHECK(manifest.kernel == "tma_sm120");
        CHECK(!manifest.instrumented);
        CHECK(!manifest.unsupported_parameters.empty());

        hbfsim::CoverageGate gate;
        gate.add_module(manifest);
        gate.add_range(0x100000, 0x101000);
        for (const auto& unsupported : manifest.unsupported_parameters) {
            CHECK(unsupported.operation.starts_with("cp.async.bulk.tensor."));
            CHECK(unsupported.operation.ends_with(kRejected));
            std::vector<hbfsim::LaunchParameter> parameters;
            for (const auto& parameter : manifest.parameters) {
                parameters.push_back({
                    .index = parameter.index,
                    .offset = parameter.offset,
                    .width = parameter.width,
                    .slots = {{.offset = 0,
                               .value = parameter.index == unsupported.index
                                            ? 0x100100U
                                            : 0x200000U}},
                });
            }
            const auto decision = gate.check_launch({
                .module_id = manifest.module_id,
                .kernel = manifest.kernel,
                .parameters = parameters,
            });
            CHECK(!decision.allowed);
            CHECK(decision.reason == "unsupported_operation");
            CHECK(decision.operation == unsupported.operation);
            // The descriptor can reside entirely outside the weight range.
            for (auto& p : parameters) p.slots.front().value = 0x200000U;
            CHECK(!gate.check_launch({.module_id=manifest.module_id,
                .kernel=manifest.kernel, .parameters=parameters}).allowed);
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "tma_gate_refusal: %s\n", error.what());
        return 1;
    }
}
