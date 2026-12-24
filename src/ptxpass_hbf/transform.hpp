#pragma once

#include <cstdint>
#include <set>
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
    // With fast_settle: wait in the kernel for the ready time that the page's
    // state holds (src/ptxpass_hbf/wait_emit.hpp). Every warp that reads a page
    // still in flight waits for it. Takes the place of fast_consume. A kernel
    // it does not cover is built with fast_consume, and with
    // fast_consume_slack if fast_wait_or_slack is set;
    // TransformResult::consume_refusal says why.
    bool fast_wait{false};
    bool fast_wait_or_slack{false};
    std::uint32_t fast_page_shift{12};  // log2 of the pool's page size
    // With fast_wait: other processes may use the pool's link, through a host
    // service (HBFSIM_SHARED_POOL).
    bool fast_shared_link{false};
    // With fast_wait: the HBM cache replaces pages at random, which it leaves
    // to the fallback.
    bool fast_random_cache{false};
    // With fast_wait: the L2 cache does not keep the pool's memory (pool key
    // l2_cached false). Every load is a request for its bytes.
    bool fast_uncached{false};
    // With fast_wait: count the loads that read registered pages, for the
    // access accounting. It costs an instruction or two per load, so a run that
    // does not ask for the accounting leaves it out.
    bool fast_access_count{false};
    // With fast_wait: an ordinary load is waited for at the first use of its
    // own registers, and a forward branch waits for none. A run sets it unless
    // HBFSIM_FAST_LOAD_WAIT=together. Off: the first use of any pending load
    // waits for all of them, and so does every label and branch.
    bool fast_wait_each_load{false};
    // With fast_wait, on a pool with one queue: the deadline of a commit group moves
    // by the time that its claims hold the warp back, as with every other pool.
    bool fast_wait_exposed_copies{false};
    // Optional launch metadata for to_patch_kernel, from the Triton cache.
    std::uint32_t triton_shared_bytes{0};
    // Default mode only. Explicit timing choices never take the automatic path.
    bool fast_auto_serial{false};
    // With fast_settle: the pool is behind the HBM cache. A claim reads its
    // page's directory word: a resident page is a hit without more; any other
    // claim calls __hbfsim_settle_cache and takes the entry it returns (miss
    // or in-flight hit; include/hbfsim/fast_settle_cache.hpp). Only a pool
    // request counts as a page. The enter call carries
    // fast_settle::kCacheEnterFlag.
    bool fast_cache{false};
    // Memory the GPU's L2 cache does not keep, charged in units of about one
    // line (pool key l2_cached false, page_bytes at most 512): every ordinary
    // load claims its lines again, also lines read before in the launch.
    bool fast_every_read{false};
    // With fast_settle: the pool has several stacks. A claim counts its page
    // for the stack the page's directory word names.
    bool fast_interleaved{false};
    // With fast_interleaved and fast_wait: ranges can hold pages that the
    // stacks keep in HBM (pool key native_traffic). Claims count them apart
    // and take their turns on the stack without flash latency or bank.
    bool fast_native{false};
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
    // With fast_wait or fast_consume: page latencies, bank queues, program
    // windows and the request trace of the claims (include/hbfsim/fast_flash.hpp,
    // HBFSIM_FAST_FLASH=1). Not with the cache or interleaved claims.
    bool fast_flash{false};
    // Pages of one bank wait for each other (fast_settle::WaitView::bank_mask).
    // Only with fast_wait, and not with fast_flash or fast_uncached.
    bool fast_banks{false};
    // The compiler of the output knows .pragma "frequency" (PTX ISA 9.0). Then
    // fast_wait marks the code that runs for new pages only, so that it does not
    // push the kernel's own values out of the registers.
    bool fast_block_frequency{false};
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
    // Where the kernels wait: "wait" (fast_wait), "slack" or "consume"
    // (fast_consume), empty for the settle rule and the helper.
    std::string wait_mode;
    // Why the requested mode was not emitted (empty: it was).
    // "async_copy_completion_without_wait_group": plain settle, for modules
    // whose asynchronous copies complete through an mbarrier, a bulk copy or a
    // predicated commit/wait. The other reasons come from fast_wait.
    std::string consume_refusal;
    // l2_priority: loads and copies emitted with the hint, and why copies
    // were not ("not_emitted_sm_12x_cache_hint_fault"; empty otherwise).
    std::size_t l2_priority_loads{0};
    std::size_t l2_priority_copies{0};
    std::string l2_priority_copy_note;
    // Calls replaced by the body of a function that reads global memory
    // (src/ptxpass_hbf/inline_calls.hpp).
    std::size_t inlined_calls{0};
    // fast_wait: the points that settle ordinary loads. uses: at the first use
    // of a loaded register; early: those with a pending load that the use does
    // not name; boundaries: before a label, branch, barrier or return. The
    // *_in_loop numbers count the ones inside a loop.
    struct LoadWaits {
        std::size_t uses{0}, early{0}, boundaries{0};
        std::size_t uses_in_loop{0}, early_in_loop{0}, boundaries_in_loop{0};
    } load_waits;
    // Kernels in which fast_wait_each_load changes a wait: a use has a pending load
    // that it does not name, or a forward branch or its label finds one. The others
    // are written as without the option.
    std::set<std::string> waits_apart;
};

TransformResult transform_ptx(const TransformRequest& request);
std::string_view embedded_device_helper();
std::string embedded_device_helper_sha256();

}  // namespace hbfsim::ptx