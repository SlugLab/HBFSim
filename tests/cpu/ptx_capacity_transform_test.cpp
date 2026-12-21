// PTX pass, FAST capacity (TransformRequest::fast_capacity): before each
// global load of a settle entry the address is translated to its frame
// (inline page-table lookup, a call only on a miss); the first-touch claim
// keeps the logical address. A module built without fast_capacity is the
// plain settle output.
#include "transform.hpp"

#include <hbfsim/fast_capacity.hpp>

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

.visible .entry cap_kernel(
	.param .u64 cap_kernel_param_0,
	.param .u64 cap_kernel_param_1,
	.param .u32 cap_kernel_param_2
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<12>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [cap_kernel_param_0];
	ld.param.u64 	%rd2, [cap_kernel_param_1];
	ld.param.u32 	%r1, [cap_kernel_param_2];
	setp.eq.s32 	%p1, %r1, 0;
	@%p1 ret;
	ld.global.nc.v4.u32 	{%r2, %r3, %r4, %r5}, [%rd1+16];
	setp.gt.s32 	%p2, %r1, 3;
	@%p2 ld.global.u32 	%r6, [%rd1];
	cp.async.cg.shared.global [%rd3], [%rd1], 16, %r7;
	st.global.u32 	[%rd2], %r2;
	ret;
}
)";

hbfsim::ptx::TransformRequest request(bool capacity)
{
    hbfsim::ptx::TransformRequest r{};
    r.full_ptx = kModule;
    r.fast_settle = true;
    r.fast_consume = true;
    r.fast_consume_slack = true;
    r.fast_capacity = capacity;
    return r;
}

}  // namespace

int main()
{
#if !defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    // A build without the embedded device helper (CUDA off) refuses to
    // rewrite any module; the capacity request refuses the same way.
    bool refused = false;
    try {
        (void)hbfsim::ptx::transform_ptx(request(true));
    } catch (const std::runtime_error&) {
        refused = true;
    }
    CHECK(refused);
    std::puts("ptx_capacity_transform: ok (no device helper: refused)");
    return 0;
#endif
    // Timing-only module: nothing of the capacity path is emitted.
    const auto plain = hbfsim::ptx::transform_ptx(request(false));
    CHECK(plain.modified);
    CHECK(count(plain.output_ptx, "hbfsim_cp") == 0);
    CHECK(count(plain.output_ptx, "__hbfsim_capacity_miss") == 0);

    const auto cap = hbfsim::ptx::transform_ptx(request(true));
    CHECK(cap.modified);
    const auto& ptx = cap.output_ptx;
    // The miss function is defined once, before the kernel that calls it.
    CHECK(count(ptx, ".func (.param .b64 %hbfsim_cm_ret) __hbfsim_capacity_miss(") == 1);
    CHECK(ptx.find("__hbfsim_capacity_miss(") < ptx.find(".entry cap_kernel"));
    // The prologue reads the capacity area through the settle area word.
    CHECK(count(ptx, "[%hbfsim_sl_area+" +
                         std::to_string(hbfsim::fast_capacity::kSettleAreaWord) + "]") == 1);
    // Three loads (vector, predicated, asynchronous copy): three translations,
    // each with the miss call; the store is left alone.
    CHECK(count(ptx, "// HBFSim capacity translate") == 3);
    CHECK(count(ptx, "call.uni (%hbfsim_cm_r), __hbfsim_capacity_miss,") == 0);
    CHECK(count(ptx, "call (%hbfsim_cm_r), __hbfsim_capacity_miss,") == 3);
    // Per-warp dedup of misses: the lanes that miss the same page elect the
    // lowest one, which alone calls the miss function, and receive its entry.
    CHECK(count(ptx, "match.any.sync.b64 %hbfsim_cpk_") == 3);
    CHECK(count(ptx, "bfind.shiftamt.u32 %hbfsim_cpl_") == 3);
    CHECK(count(ptx, "shfl.sync.idx.b32 %hbfsim_cpx_") == 3);
    CHECK(count(ptx, "shfl.sync.idx.b32 %hbfsim_cpy_") == 3);
    {
        const auto at = ptx.find("// HBFSim capacity translate");
        const auto elect = ptx.find("match.any.sync.b64", at);
        const auto skip = ptx.find("bra $L__hbfsim_cp_share_", at);
        const auto call = ptx.find("call (%hbfsim_cm_r), __hbfsim_capacity_miss,", at);
        const auto label = ptx.find("$L__hbfsim_cp_share_", call);
        const auto shfl = ptx.find("shfl.sync.idx.b32", at);
        CHECK(elect < skip && skip < call && call < label && label < shfl);
    }
    CHECK(count(ptx, "st.global.u32 \t[%rd2], %r2;") == 1);
    // Each load reads through its translated register.
    CHECK(count(ptx, "ld.global.nc.v4.u32 \t{%r2, %r3, %r4, %r5}, [%hbfsim_cpt_") == 1);
    CHECK(count(ptx, "@%p2 ld.global.u32 \t%r6, [%hbfsim_cpt_") == 1);
    CHECK(count(ptx, "cp.async.cg.shared.global [%rd3], [%hbfsim_cpt_") == 1);
    CHECK(count(ptx, "[%rd1+16]") == 0);
    // The first-touch claim still uses the logical address (the original
    // base register): settle charges the logical page.
    CHECK(count(ptx, "add.s64 %hbfsim_sla_") >= 1);
    CHECK(count(ptx, "mov.b64 %hbfsim_sla_") >= 1);
    // Within one translation: the touch is recorded, then a fence, then the
    // page-table entry is read (the host's reclaim check relies on it).
    const auto site = ptx.find("// HBFSim capacity translate");
    const auto registration = ptx.find("atom.acquire.gpu.global.cas.b64");
    CHECK(ptx.find(std::to_string(hbfsim::fast_capacity::kAreaMagic)) < registration);
    CHECK(registration < site);
    const auto touch = ptx.find("red.relaxed.gpu.global.max.u64", site);
    const auto fence = ptx.find("fence.sc.gpu;", site);
    const auto entry = ptx.find("ld.relaxed.gpu.global.b64 %hbfsim_cp_lfr", site);
    const auto miss = ptx.find("__hbfsim_capacity_miss,", site);
    CHECK(touch != std::string::npos && fence != std::string::npos &&
          entry != std::string::npos && miss != std::string::npos);
    CHECK(touch < fence && fence < entry && entry < miss);
    // A predicated load skips its translation when the predicate is false.
    CHECK(count(ptx, "@!%p2 bra $L__hbfsim_cp_done_") == 1);
    // The capacity path needs settle and is not built for a cached or
    // interleaved pool.
    auto bad = request(true);
    bad.fast_settle = false;
    bool threw = false;
    try {
        (void)hbfsim::ptx::transform_ptx(bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    bad = request(true);
    bad.fast_cache = true;
    threw = false;
    try {
        (void)hbfsim::ptx::transform_ptx(bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    std::puts("ptx_capacity_transform: ok");
    return 0;
}