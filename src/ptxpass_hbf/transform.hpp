#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace hbfsim::ptx {

struct CoverageManifest {
    std::uint64_t rewritten_instructions{0};
    std::uint64_t unsupported_instructions{0};
    std::uint64_t excluded_functions{0};
    std::vector<std::string> unsupported_opcodes;
};

struct TransformRequest {
    std::string full_ptx;
    std::string to_patch_kernel;
    std::string global_ebpf_map_info_symbol{"map_info"};
    std::string ebpf_communication_data_symbol{"constData"};
    bool trusted_existing_helper{false};
    std::string transform_mode{"synchronous"};
    std::vector<std::string> future_kernels;
    // FAST settle mode (include/hbfsim/fast_settle.hpp): loads in entry
    // kernels log first touches inline instead of calling the helper.
    bool fast_settle{false};
    // Emit the FAST-path pre-filter before each rewritten access
    // (include/hbfsim/fast_prefilter.hpp). Synchronous mode only.
    bool fast_prefilter{false};
    // With fast_prefilter: load the launch-constant part of the check once
    // at function entry instead of at every access.
    bool fast_prefilter_hoist{false};
    // ptxas used to read each entry's native register count (settle mode;
    // empty: unknown, the wave count then ignores the register limit).
    std::string ptxas;
};

struct TransformResult {
    std::string output_ptx;
    CoverageManifest coverage;
    bool modified{false};
};

TransformResult transform_ptx(const TransformRequest& request);
std::string_view embedded_device_helper();
std::string embedded_device_helper_sha256();

}  // namespace hbfsim::ptx