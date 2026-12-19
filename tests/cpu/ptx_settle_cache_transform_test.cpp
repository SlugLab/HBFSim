// PTX pass, FAST settle for a pool behind the HBM cache
// (TransformRequest::fast_cache, include/hbfsim/fast_settle_cache.hpp):
// after the page-state exchange of a claim, the claiming thread calls
// __hbfsim_settle_cache, adds the entry it returns (miss: the latency-table
// entry; filled hit: nothing; in-flight hit: the time left) to its
// accumulator, and counts the page only when the call says it was a pool
// request. The enter call carries the cache flag. Without fast_cache the
// emitted code is unchanged.
#include "transform.hpp"

#include <hbfsim/fast_settle_cache.hpp>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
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

std::size_t count(const std::string& text, const std::string& needle)
{
    std::size_t n = 0;
    for (auto at = text.find(needle); at != std::string::npos;
         at = text.find(needle, at + needle.size())) {
        ++n;
    }
    return n;
}

const char* kModule = R"(.version 9.0
.target sm_120
.address_size 64

.visible .entry cache_kernel(
	.param .u64 cache_kernel_param_0,
	.param .u64 cache_kernel_param_1
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<12>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [cache_kernel_param_0];
	ld.param.u64 	%rd2, [cache_kernel_param_1];
	ld.global.nc.v4.u32 	{%r2, %r3, %r4, %r5}, [%rd1+16];
	ld.global.u32 	%r6, [%rd1+4096];
	add.s32 	%r7, %r2, %r6;
	st.global.u32 	[%rd2], %r7;
	ret;
}
)";

hbfsim::ptx::TransformResult transformed(bool cache, bool consume, bool slack)
{
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = kModule;
    request.fast_settle = true;
    request.fast_consume = consume;
    request.fast_consume_slack = slack;
    request.fast_cache = cache;
    return hbfsim::ptx::transform_ptx(request);
}

std::string entry_body(const std::string& ptx)
{
    const auto begin = ptx.find(".entry cache_kernel");
    CHECK(begin != std::string::npos);
    const auto end = ptx.find("\n}\n", begin);
    CHECK(end != std::string::npos);
    return ptx.substr(begin, end - begin);
}

}  // namespace

int main()
{
#if !defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    std::puts("ptx_settle_cache_transform: no device helper in this build; skipped");
    return 0;
#else
    const auto flag = std::to_string(hbfsim::fast_settle::kCacheEnterFlag);
    for (const auto mode : {0, 1, 2}) {
        const bool consume = mode != 0, slack = mode == 2;
        // Without the cache: no call at the claim, pages counted by the exchange.
        const auto plain = entry_body(transformed(false, consume, slack).output_ptx);
        CHECK(count(plain, "__hbfsim_settle_cache") == 0);
        CHECK(count(plain, "st.param.b32 [%hbfsim_sl_regs], 0;") == 1);
        CHECK(count(plain, "add.u32 %hbfsim_sl_pages, %hbfsim_sl_pages, 1;") == 2);
        CHECK(count(plain, "@%hbfsim_slm_") == 0);
        CHECK(count(plain, "%hbfsim_sl_cns") == 0);

        const auto out = transformed(true, consume, slack);
        CHECK(out.modified);
        const auto entry = entry_body(out.output_ptx);
        // The enter call says the module models the HBM cache.
        CHECK(count(entry, "st.param.b32 [%hbfsim_sl_regs], " + flag + ";") == 1);
        // One cache call per claim site, after that site's exchange.
        CHECK(count(entry, "__hbfsim_settle_cache, (") == 2);
        CHECK(entry.find("atom.relaxed.gpu.global.exch.b32") < entry.find("__hbfsim_settle_cache, ("));
        // A thread whose page another warp claimed calls in lookup-only mode
        // (fourth argument: 1 unless this thread's exchange claimed the page).
        CHECK(count(entry, "st.param.b32 [%hbfsim_skp3], ") == 2);
        CHECK(count(entry, ", 0, 1, %hbfsim_slp_") == 2);
        // The accumulator takes the entry the call returned (after the call).
        CHECK(count(entry, "add.u64 %hbfsim_sl_acc, %hbfsim_sl_acc, %hbfsim_ske_") == 2);
        CHECK(entry.rfind("__hbfsim_settle_cache, (") < entry.rfind("add.u64 %hbfsim_sl_acc"));
        // A page counts (P: requests and transfer) only when the call made a
        // pool request.
        CHECK(count(entry, "add.u32 %hbfsim_sl_pages, %hbfsim_sl_pages, 1;") == 2);
        CHECK(count(entry, "@%hbfsim_slm_") >= 2);
        CHECK(count(entry, "@%hbfsim_slp_1 add.u32 %hbfsim_sl_pages") +
                  count(entry, "@%hbfsim_slp_2 add.u32 %hbfsim_sl_pages") == 0);
        if (consume) {
            // The consume variants fold a page's ready time for a miss or an
            // in-flight hit (not for a filled hit).
            CHECK(count(entry, "vote.sync.ballot.b32 %hbfsim_cw_b, %hbfsim_slf_") == 2);
        }
        // The warp's time in the claim calls (largest calling lane) is
        // summed per thread and handed to __hbfsim_settle_cache_exit before
        // each exit, so the settle step can take it out of the kernel's
        // elapsed time.
        CHECK(count(entry, "mov.u32 %hbfsim_sl_cns, 0;") == 1);
        // No warp collective in the claim path: a membermask taken before
        // the call is not the set of lanes that reach a collective after it
        // (lanes of the mask can be at another copy of the instruction), and
        // the warp deadlocks (Qwen3-30B a1 hung that way). Every lane of the
        // claim block calls, so no lane needs another lane's result.
        CHECK(count(entry, "redux.sync") == 0);
        CHECK(count(entry, "match.any.sync") == 0);
        if (!consume) CHECK(count(entry, "shfl.sync") == 0 && count(entry, "vote.sync") == 0);
        CHECK(count(entry, "@%hbfsim_skc_") == 0);
        CHECK(count(entry, "add.u32 %hbfsim_sl_cns, %hbfsim_sl_cns, ") == 2);
        CHECK(count(entry, "call __hbfsim_settle_cache_exit, (") == 1);
        // The claimer's cache hits are counted per thread and added once per
        // warp at the exit (no counter atomic per hit, no collective in the
        // claim call).
        CHECK(count(entry, "mov.u32 %hbfsim_sl_chits, 0;") == 1);
        CHECK(count(entry, " add.u32 %hbfsim_sl_chits, %hbfsim_sl_chits, 1;") == 2);
        CHECK(count(entry, "], %hbfsim_sl_chits;") == 1);
        CHECK(entry.rfind("call __hbfsim_settle_cache_exit") < entry.rfind("call __hbfsim_settle_exit"));
        // The helper that defines the call is appended.
        CHECK(out.output_ptx.find("__hbfsim_settle_cache(") != std::string::npos);
    }
    std::puts("ptx_settle_cache_transform: all checks passed");
    return 0;
#endif
}
