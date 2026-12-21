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
    bool tensor_map{false};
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
    // With fast_settle: wait for the modeled page read inside the kernel, at
    // the point where the data is first needed (the cp.async.wait_group that
    // completes the copy, or the first later reader of an ordinary load's
    // destination), instead of settling the delay after the kernel.
    bool fast_consume{false};
    // With fast_consume: do not wait in the kernel; account per thread the
    // time each wait point would have waited and let the settle step apply
    // the launch's computed stall after the kernel (computed-stall variant).
    bool fast_consume_slack{false};
    // Optional launch metadata for to_patch_kernel, from the Triton cache.
    std::uint32_t triton_shared_bytes{0};
    // Default slack only. Explicit timing choices never take the automatic path.
    bool fast_auto_serial{false};
    // With fast_settle: the pool is behind the HBM cache. A claim calls
    // __hbfsim_settle_cache after its exchange and takes the entry it returns
    // (miss, hit, in-flight hit; include/hbfsim/fast_settle_cache.hpp); only
    // a pool request counts as a page. The enter call carries
    // fast_settle::kCacheEnterFlag.
    bool fast_cache{false};
    // Use the same first-touch hook for logical-page lookup without caching.
    bool fast_interleaved{false};
    // With fast_settle: the run maps capacity ranges on the FAST path
    // (include/hbfsim/fast_capacity.hpp, HBFSIM_CAPACITY=1). Before each
    // global load of a settle entry the address is translated to the frame
    // of its page (src/ptxpass_hbf/capacity_emit.cpp); the first-touch claim
    // keeps the logical address. Off: nothing of it is emitted.
    bool fast_capacity{false};
    // With fast_settle: L2 eviction priority of loads that read a registered
    // (HBF) page: "" or "unchanged" (nothing emitted), "normal", "first",
    // "last" (createpolicy.fractional.L2::evict_<p> + .L2::cache_hint).
    // cp.async is hinted only when device_compute_capability is known and
    // is not sm_12x.
    std::string l2_priority;
    // Compute capability (major * 10 + minor) of the device the module will
    // run on, 0 when unknown (fast_impl::device_cc_from_environment). Decides
    // whether cp.async may carry the L2 hint: not on sm_12x devices (an
    // illegal instruction there) and not when unknown, whatever .target says.
    int device_compute_capability{0};
    // With fast_settle: the re-fetch option (HBFSIM_FAST_REFETCH=measure):
    // record the block that claims each page and flag a launch whose page
    // is read by another block; the exit carries the entry's signature hash
    // (fast_settle::kRefetchExitFlag).
    bool fast_refetch{false};
    // With fast_settle: measure the request size of each claim (the bytes
    // this warp instruction reads from the claiming lane's 128-byte line;
    // match.any over the line) and keep the launch's smallest in its slot, for a pool whose
    // profile sets bandwidth_by_request_bytes (fast_settle::RequestBandwidth).
    bool request_bytes{false};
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
    bool auto_serial{false};
    std::string output_ptx;
    CoverageManifest coverage;
    bool modified{false};
    // Why a fast_consume request was emitted as plain settle (empty: it was
    // not, or none was requested): "async_copy_completion_without_wait_group"
    // for modules whose asynchronous copies complete through an mbarrier, a
    // bulk copy or a predicated commit/wait.
    std::string consume_refusal;
    // l2_priority: loads and copies emitted with the hint, and why copies
    // were not ("not_emitted_sm_12x_cache_hint_fault"; empty otherwise).
    std::size_t l2_priority_loads{0};
    std::size_t l2_priority_copies{0};
    std::string l2_priority_copy_note;
};

TransformResult transform_ptx(const TransformRequest& request);
std::string_view embedded_device_helper();
std::string embedded_device_helper_sha256();

}  // namespace hbfsim::ptx