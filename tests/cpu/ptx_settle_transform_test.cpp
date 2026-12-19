// PTX pass, FAST settle mode: loads inside the entry kernel get the inline
// first-touch log instead of a __hbfsim_resolve call; the entry gets one
// __hbfsim_settle_enter at the top and a __hbfsim_settle_exit before every
// return; stores are left alone; device functions keep the helper call.
#include "transform.hpp"

#include <cstdio>
#include <stdexcept>
#include <cstdlib>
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

.func (.param .b32 func_retval0) helper_load(
	.param .b64 helper_load_param_0
)
{
	.reg .b32 	%r<2>;
	.reg .b64 	%rd<2>;
	ld.param.u64 	%rd1, [helper_load_param_0];
	ld.global.u32 	%r1, [%rd1];
	st.param.b32 	[func_retval0], %r1;
	ret;
}

.visible .entry settle_kernel(
	.param .u64 settle_kernel_param_0,
	.param .u64 settle_kernel_param_1,
	.param .u32 settle_kernel_param_2
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<12>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [settle_kernel_param_0];
	ld.param.u64 	%rd2, [settle_kernel_param_1];
	ld.param.u32 	%r1, [settle_kernel_param_2];
	setp.eq.s32 	%p1, %r1, 0;
	@%p1 ret;
	ld.global.nc.v4.u32 	{%r2, %r3, %r4, %r5}, [%rd1+16];
	setp.gt.s32 	%p2, %r1, 3;
	@%p2 ld.global.u32 	%r6, [%rd1];
	cp.async.cg.shared.global [%rd3], [%rd1], 16, %r7;
	st.global.u32 	[%rd2], %r2;
	ret;
}

.visible .entry no_load_kernel(
	.param .u64 no_load_kernel_param_0
)
{
	.reg .b64 	%rd<2>;
	ld.param.u64 	%rd1, [no_load_kernel_param_0];
	st.global.u32 	[%rd1], 0;
	ret;
}
)";

hbfsim::ptx::TransformResult transformed(bool settle, bool refetch = false)
{
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = kModule;
    request.fast_settle = settle;
    request.fast_refetch = refetch;
    return hbfsim::ptx::transform_ptx(request);
}

// The part of the output from the entry header to its closing brace.
std::string entry_body(const std::string& ptx, const std::string& name)
{
    const auto begin = ptx.find(".entry " + name);
    CHECK(begin != std::string::npos);
    const auto end = ptx.find("\n}\n", begin);
    CHECK(end != std::string::npos);
    return ptx.substr(begin, end - begin);
}

std::string func_body(const std::string& ptx)
{
    const auto begin = ptx.find("helper_load(");
    CHECK(begin != std::string::npos);
    const auto end = ptx.find("\n}\n", begin);
    return ptx.substr(begin, end - begin);
}

}  // namespace

int main()
{
#if !defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    // A build without the embedded device helper (CUDA off) refuses to
    // rewrite any module; settle mode must refuse the same way.
    bool refused = false;
    try {
        (void)transformed(true);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    CHECK(refused);
    std::puts("ptx_settle_transform: no device helper in this build; refusal checked");
    return 0;
#else
    const auto settle = transformed(true);
    CHECK(settle.modified);
    const auto entry = entry_body(settle.output_ptx, "settle_kernel");

    const auto measured = entry_body(transformed(true, true).output_ptx, "settle_kernel");
    CHECK(count(measured, "@%hbfsim_rf_missing trap;") == 1);
    CHECK(count(entry, "hbfsim_rf_missing") == 0);

    // No helper call for the three loads in the entry.
    CHECK(count(entry, "__hbfsim_resolve") == 0);
    // One inline claim per load (plain, predicated, asynchronous copy).
    CHECK(count(entry, "atom.relaxed.gpu.global.exch.b32") == 3);
    // Entry bracketing: one enter, one exit per return (two returns).
    CHECK(count(entry, "__hbfsim_settle_enter") == 1);
    CHECK(count(entry, "__hbfsim_settle_exit") == 2);
    // Every return is preceded by the exit call (a return must not be
    // reached without it): the predicated return became a branch around it.
    CHECK(count(entry, "@%p1 ret;") == 0);
    CHECK(entry.find("__hbfsim_settle_enter") < entry.find("ld.global.nc.v4.u32"));
    {
        const auto last_exit = entry.rfind("__hbfsim_settle_exit");
        const auto last_ret = entry.rfind("ret;");
        CHECK(last_exit < last_ret);
    }
    // The original memory instructions are kept verbatim (no address rewrite).
    CHECK(entry.find("ld.global.nc.v4.u32 \t{%r2, %r3, %r4, %r5}, [%rd1+16];") !=
          std::string::npos);
    CHECK(entry.find("@%p2 ld.global.u32 \t%r6, [%rd1];") != std::string::npos);
    CHECK(entry.find("cp.async.cg.shared.global [%rd3], [%rd1], 16, %r7;") !=
          std::string::npos);
    // Each of the three loads counts an in-range access and its bytes when its
    // page is registered (16-byte vector load, 4-byte load, 16-byte copy).
    CHECK(count(entry, "@%hbfsim_sl_lreg add.u32 %hbfsim_sl_hits, %hbfsim_sl_hits, 1;") == 3);
    CHECK(count(entry, "@%hbfsim_sl_lreg add.u32 %hbfsim_sl_hitb, %hbfsim_sl_hitb, 16;") == 1);
    CHECK(count(entry, "@%hbfsim_sl_lreg add.u32 %hbfsim_sl_hitb, %hbfsim_sl_hitb, %r7;") == 1);
    CHECK(count(entry, "@%hbfsim_sl_lreg add.u32 %hbfsim_sl_hitb, %hbfsim_sl_hitb, 4;") == 1);
    // The thread that finds a page untouched in this launch looks the page's
    // latency up in the launch's latency table (include/hbfsim/fast_latency.hpp)
    // and adds it to its accumulator (chain and latency in one 64-bit
    // register): one lookup and one add per claim site, no separate chain
    // counter.
    CHECK(count(entry, "add.u64 %hbfsim_sl_acc, %hbfsim_sl_acc, ") == 3);
    CHECK(count(entry, "ld.relaxed.gpu.global.b64") == 3);
    CHECK(count(entry, "%hbfsim_sl_chain") == 0);
    // The enter view carries the launch's latency class word.
    CHECK(count(entry, ".param .align 8 .b8 %hbfsim_sl_ret[48];") == 1);
    CHECK(count(entry, "ld.param.b32 %hbfsim_sl_lword, [%hbfsim_sl_ret+40];") == 1);
    // The exit passes the accumulator, pages, accesses, bytes, the native
    // register count (0 here: no ptxas in the request) and the area.
    CHECK(count(entry, "call __hbfsim_settle_exit, (%hbfsim_sl_xc_") == 2);
    CHECK(count(entry, "st.param.b64 [%hbfsim_sl_xc_") == 2);
    CHECK(count(entry, "st.param.b32 [%hbfsim_sl_xr_") == 2);
    CHECK(entry.find("], 0;") != std::string::npos);
    // The store is not instrumented: exactly one store line, no call around it.
    CHECK(count(entry, "st.global.u32 \t[%rd2], %r2;") == 1);
    // A zero-size asynchronous copy reads nothing and must skip the log.
    CHECK(entry.find("setp.eq.u32") != std::string::npos);

    // A device function keeps the helper call.
    const auto func = func_body(settle.output_ptx);
    CHECK(count(func, "__hbfsim_resolve") == 1);
    CHECK(count(func, "atom.relaxed.gpu.global.exch.b32") == 0);

    // An entry without loads is not bracketed.
    const auto quiet = entry_body(settle.output_ptx, "no_load_kernel");
    CHECK(count(quiet, "__hbfsim_settle_") == 0);
    // Stores are not modeled in settle mode anywhere.
    CHECK(count(quiet, "__hbfsim_resolve") == 0);

    // The embedded helper (with the settle entry points) is appended.
    CHECK(settle.output_ptx.find("HBFSim embedded device helper") !=
          std::string::npos);
    // Logged loads count as rewritten; the function call too.
    CHECK(settle.coverage.rewritten_instructions == 4);

    // Without settle mode nothing changes: every access calls the helper.
    const auto legacy = transformed(false);
    const auto legacy_entry = entry_body(legacy.output_ptx, "settle_kernel");
    CHECK(count(legacy_entry, "__hbfsim_settle_") == 0);
    CHECK(count(legacy_entry, "atom.relaxed.gpu.global.exch.b32") == 0);
    CHECK(legacy.coverage.rewritten_instructions == 6);

    std::puts("ptx_settle_transform: all checks passed");
    return 0;
#endif
}