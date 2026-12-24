// PTX pass, FAST settle for a pool behind the HBM cache
// (TransformRequest::fast_cache, include/hbfsim/fast_settle_cache.hpp):
// a claim reads its page's directory word next to the page state. A resident
// page with a complete fill is a hit and needs nothing else; any other claim
// calls __hbfsim_settle_cache, adds the entry it returns (miss: the
// latency-table entry; in-flight hit: the time left) to its accumulator, and
// counts the page only when the call says it was a pool request. The enter
// call carries the cache flag. An ordinary load is issued before its claim,
// as without a cache. Without fast_cache the emitted code is unchanged.
// fast_interleaved: the claim counts its page for the stack the word names.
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

hbfsim::ptx::TransformResult transformed(bool cache, bool consume, bool slack, bool striped = false,
                                         bool copy = false)
{
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = kModule;
    if (copy) {
        const std::string load = "ld.global.u32 \t%r6, [%rd1+4096];";
        request.full_ptx.replace(request.full_ptx.find(load), load.size(),
                                 "cp.async.cg.shared.global [%r8], [%rd1], 16, %r9;\n"
                                 "\tcp.async.commit_group;\n\tcp.async.wait_group 0;");
    }
    request.fast_settle = true;
    request.fast_consume = consume;
    request.fast_consume_slack = slack;
    request.fast_cache = cache;
    request.fast_interleaved = striped;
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
        // The load is issued first, then the word is read together with the
        // page state, then the claim decides.
        const auto load = entry.find("ld.global.u32 \t%r6");
        const auto word = entry.rfind("@%hbfsim_sl_hasdir ld.relaxed.gpu.global.b64 %hbfsim_sldw_");
        const auto claim = entry.rfind("atom.relaxed.gpu.global.max.u32");
        const auto test = entry.rfind("setp.ne.u64 %hbfsim_slm_");
        const auto call = entry.rfind("__hbfsim_settle_cache, (");
        CHECK(load != std::string::npos && load < word && word < claim && claim < test && test < call);
        // One call per claim site, behind the test of the word: a quiet hit
        // branches to the access count without it.
        CHECK(count(entry, "__hbfsim_settle_cache, (") == 2);
        CHECK(count(entry, "@%hbfsim_slm_1 bra $L__hbfsim_sl_slow_1;") == 1);
        CHECK(count(entry, "bra $L__hbfsim_sl_hit_1;") >= 1);
        // The accumulator takes the entry the call returned (after the call).
        CHECK(count(entry, "add.u64 %hbfsim_sl_acc, %hbfsim_sl_acc, %hbfsim_ske_") == 2);
        CHECK(count(entry, "add.u64 %hbfsim_sl_acc, %hbfsim_sl_acc, %hbfsim_sle_") == 0);
        CHECK(call < entry.rfind("add.u64 %hbfsim_sl_acc"));
        // A page counts (P: requests and transfer) only when the call made a
        // pool request: an in-flight hit branches past the count.
        CHECK(count(entry, "add.u32 %hbfsim_sl_pages, %hbfsim_sl_pages, 1;") == 2);
        CHECK(count(entry, "@%hbfsim_slm_1 bra $L__hbfsim_sl_pending_1;") == 1);

        // An asynchronous copy keeps its lanes together: the call is behind
        // the same test, and every lane goes on to the fold.
        const auto copies = entry_body(transformed(true, consume, slack, false, true).output_ptx);
        CHECK(count(copies, "atom.relaxed.gpu.global.exch.b32") >= 1);
        CHECK(count(copies, "@!%hbfsim_slm_") >= 1);
        CHECK(count(copies, ", 0, 1, %hbfsim_slp_") >= 1);
        if (consume) CHECK(count(copies, "vote.sync.ballot.b32 %hbfsim_cw_b, %hbfsim_slf_") == 1);
        // The warp's time in the claim calls (largest calling lane) is
        // summed per thread and handed to __hbfsim_settle_cache_exit before
        // each exit, so the settle step can take it out of the kernel's
        // elapsed time.
        CHECK(count(entry, "mov.u32 %hbfsim_sl_cns, 0;") == 1);
        // No warp collective in the claim path: a membermask taken before
        // the call is not the set of lanes that reach a collective after it
        // (lanes of the mask can be at another copy of the instruction), and
        // the warp deadlocks (Qwen3-30B a1 hung that way). The lanes that
        // issued the load meet once, after the claim: they take the longest
        // call out of their clocks together and go on as one warp.
        CHECK(count(entry, "match.any.sync") == 0);
        CHECK(count(entry, "vote.sync.any.pred %hbfsim_sly_1, %hbfsim_sly_1, %hbfsim_cw_issue_1;") == 1);
        CHECK(entry.find("$L__hbfsim_sl_skip_1:") < entry.find("vote.sync.any.pred %hbfsim_sly_1"));
        CHECK(count(entry, "add.u64 %hbfsim_cw_t0, %hbfsim_cw_t0, %hbfsim_cw_x;") == (slack ? 2 : 0));
        CHECK(count(entry, "add.u32 %hbfsim_sl_cns, %hbfsim_sl_cns, ") == 2);
        // With a clock read at the load's issue, that time runs from there.
        CHECK(count(entry, "sub.u64 %hbfsim_cw_x, %hbfsim_cw_x, %hbfsim_cw_tc;") == (consume ? 2 : 0));
        CHECK(count(entry, "call __hbfsim_settle_cache_exit, (") == 1);
        // The claimer's cache hits are counted per thread and added once per
        // warp at the exit (no counter atomic per hit, no collective in the
        // claim call).
        CHECK(count(entry, "mov.u32 %hbfsim_sl_chits, 0;") == 1);
        CHECK(count(entry, " add.u32 %hbfsim_sl_chits, %hbfsim_sl_chits, 1;") == 2);
        CHECK(count(entry, "], %hbfsim_sl_chits;") == 1);
        CHECK(entry.rfind("call __hbfsim_settle_cache_exit") < entry.rfind("call __hbfsim_settle_cached_exit"));
        // The helper that defines the call is appended.
        CHECK(out.output_ptx.find("__hbfsim_settle_cache(") != std::string::npos);

        // Several stacks: the claim counts its page for its stack in line;
        // only the wait variant calls, for the stack's queue.
        const auto striped = entry_body(transformed(false, consume, slack, true).output_ptx);
        CHECK(count(striped, "red.relaxed.gpu.global.add.u64 [%hbfsim_slda_") == 2);
        CHECK(count(striped, "__hbfsim_settle_cache, (") == (consume && !slack ? 2 : 0));
        CHECK(count(striped, "add.u64 %hbfsim_sl_acc, %hbfsim_sl_acc, %hbfsim_sle_") == 2);
        CHECK(striped.find("ld.global.u32 \t%r6") < striped.rfind("red.relaxed.gpu.global.add.u64"));
    }
    std::puts("ptx_settle_cache_transform: all checks passed");
    return 0;
#endif
}
