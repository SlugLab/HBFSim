// PTX pass, FAST settle mode, L2 eviction priority of HBF reads
// (TransformRequest::l2_priority, HBFSIM_HBF_L2_PRIORITY or the profile key
// hbf_l2_priority): loads that read a registered (HBF) page carry an L2
// cache-policy hint built once per entry with createpolicy; loads outside
// the registered ranges keep their original form. The default ("unchanged")
// emits nothing. cp.async with .L2::cache_hint faults on sm_12x GPUs (an
// illegal instruction on the first launch, measured on sm_120a), so copies
// are hinted only when the device the module will run on is known and is
// not sm_12x, whatever the module's .target says (a module built for
// sm_90 is JIT-compiled for the sm_120 card); the result says why not.
#include "transform.hpp"

#include <hbfsim/fast_impl.hpp>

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

std::string module(const char* target)
{
    return std::string(".version 9.0\n.target ") + target + R"(
.address_size 64

.visible .entry k(
	.param .u64 k_param_0,
	.param .u64 k_param_1
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<40>;
	.reg .b64 	%rd<20>;
	.shared .align 16 .b8 smem[4096];

	ld.param.u64 	%rd1, [k_param_0];
	ld.param.u64 	%rd2, [k_param_1];
	mov.u32 	%r2, smem;
	setp.ne.s32 	%p1, %r2, 0;
	ld.global.nc.v4.u32 	{%r3, %r4, %r5, %r6}, [%rd1];
	@%p1 ld.global.b32 	%r7, [%rd1+16];
	ld.volatile.global.b32 	%r8, [%rd1+32];
	cp.async.cg.shared.global [%r2], [%rd1], 16, %r9;
	cp.async.commit_group;
	cp.async.wait_group 0;
	add.s32 	%r10, %r3, %r7;
	st.global.b32 	[%rd2], %r10;
	ret;
}
)";
}

// device_cc: compute capability of the device, major * 10 + minor; 0 unknown.
hbfsim::ptx::TransformResult transformed(const std::string& ptx, const std::string& priority,
                                         int device_cc = 120)
{
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = ptx;
    request.fast_settle = true;
    request.l2_priority = priority;
    request.device_compute_capability = device_cc;
    return hbfsim::ptx::transform_ptx(request);
}

std::size_t hinted_copies(const std::string& out)
{
    return count(out, "cp.async.cg.shared.global.L2::cache_hint");
}

}  // namespace

int main(int argc, char** argv)
{
    const bool device_mode = argc > 1 && std::string(argv[1]) == "--device";
#if !defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    // A build without the embedded device helper (CUDA off) refuses to
    // rewrite any module, with or without the option.
    bool refused = false;
    try {
        (void)transformed(module("sm_120"), "last");
    } catch (const std::runtime_error&) {
        refused = true;
    }
    CHECK(refused);
    (void)device_mode;
    std::puts("ptx_l2_priority: no device helper in this build; refusal checked");
    return 0;
#endif
    // Default: nothing emitted.
    for (const char* none : {"", "unchanged"}) {
        const auto r = transformed(module("sm_120"), none);
        CHECK(r.modified);
        CHECK(count(r.output_ptx, "createpolicy") == 0);
        CHECK(count(r.output_ptx, "cache_hint") == 0);
        CHECK(r.l2_priority_loads == 0);
    }

    // evict_last on sm_120: one policy per entry; the two hintable loads
    // are split into a hinted form for HBF pages and the original form for
    // the rest; the volatile load (no cache_hint form) and the copy are not
    // hinted, and the result records why the copy is not.
    {
        const auto r = transformed(module("sm_120"), "last");
        const auto& out = r.output_ptx;
        CHECK(count(out, "createpolicy.fractional.L2::evict_last.b64 %hbfsim_l2pol, 1.0;") == 1);
        CHECK(count(out, "ld.global.nc.L2::cache_hint.v4.u32 \t{%r3, %r4, %r5, %r6}, [%rd1], %hbfsim_l2pol;") == 1 ||
              count(out, "ld.global.nc.L2::cache_hint.v4.u32") == 1);
        CHECK(count(out, ", %hbfsim_l2pol;") == 2);
        CHECK(count(out, "@%hbfsim_l2a_") == 2);   // hinted form, HBF page
        CHECK(count(out, "@%hbfsim_l2b_") == 2);   // original form, other pages
        CHECK(count(out, "ld.volatile.global.b32") == 1);
        CHECK(count(out, "cp.async.cg.shared.global [%r2], [%rd1], 16, %r9;") == 1);
        CHECK(count(out, "cp.async.cg.shared.global.L2::cache_hint") == 0);
        CHECK(r.l2_priority_loads == 2);
        CHECK(r.l2_priority_copies == 0);
        CHECK(r.l2_priority_copy_note == "not_emitted_sm_12x_cache_hint_fault");
        // The predicate of the hinted form is the load's own predicate (if
        // any) and "this page is registered" (%hbfsim_l2in, set by the
        // settle log of that load).
        CHECK(count(out, "and.pred %hbfsim_l2a_") == 1);
        CHECK(count(out, "and.pred %hbfsim_l2b_") == 1);
        CHECK(count(out, "mov.pred %hbfsim_l2in, %hbfsim_sl_lreg;") == 2);
    }

    // Copies: the device decides, not the module's .target. The device
    // helper of a build has one target (CMAKE_CUDA_ARCHITECTURES) and the pass
    // only instruments modules of that target, but a build for sm_90 runs its
    // sm_90 modules on an sm_120 card through the driver's JIT; so the pass
    // asks the driver (HBFSIM_DEVICE_CC overrides) and the rule is a function
    // of the device alone (fast_impl::copy_hint_note).
    namespace fi0 = hbfsim::fast_impl;
    CHECK(std::string(fi0::copy_hint_note(120)) == "not_emitted_sm_12x_cache_hint_fault");
    CHECK(std::string(fi0::copy_hint_note(121)) == "not_emitted_sm_12x_cache_hint_fault");
    CHECK(std::string(fi0::copy_hint_note(0)) == "not_emitted_device_unknown");
    CHECK(std::string(fi0::copy_hint_note(90)).empty());
    CHECK(std::string(fi0::copy_hint_note(100)).empty());
    {
        // Device unknown (no driver, no visible device): not hinted.
        const auto r = transformed(module("sm_120"), "last", 0);
        CHECK(hinted_copies(r.output_ptx) == 0);
        CHECK(r.l2_priority_copies == 0);
        CHECK(r.l2_priority_copy_note == "not_emitted_device_unknown");
        CHECK(r.l2_priority_loads == 2);
    }
    {
        // An sm_121 device: not hinted.
        const auto r = transformed(module("sm_120"), "last", 121);
        CHECK(hinted_copies(r.output_ptx) == 0);
        CHECK(r.l2_priority_copy_note == "not_emitted_sm_12x_cache_hint_fault");
    }
    {
        // A device the rule allows (synthetic here: an sm_120 module cannot
        // run on an sm_90 card; this checks the emitted form of the copy).
        const auto r = transformed(module("sm_120"), "last", 90);
        CHECK(hinted_copies(r.output_ptx) == 1);
        CHECK(count(r.output_ptx, ", %hbfsim_l2pol;") == 3);
        CHECK(r.l2_priority_copies == 1);
        CHECK(r.l2_priority_copy_note.empty());
    }
    // Nothing requested: no note, whatever the device.
    {
        const auto r = transformed(module("sm_120"), "unchanged", 0);
        CHECK(r.l2_priority_copy_note.empty());
    }

    // The other priorities.
    {
        const auto r = transformed(module("sm_120"), "first");
        CHECK(count(r.output_ptx, "createpolicy.fractional.L2::evict_first.b64 %hbfsim_l2pol, 1.0;") == 1);
        CHECK(r.l2_priority_loads == 2);
    }
    {
        const auto r = transformed(module("sm_120"), "normal");
        CHECK(count(r.output_ptx, "createpolicy.fractional.L2::evict_normal.b64 %hbfsim_l2pol, 1.0;") == 1);
    }
#if defined(HBFSIM_TEST_PTXAS)
    // The output assembles for sm_120 (ptxas accepts the hinted loads).
    {
        const auto r = transformed(module("sm_120"), "last");
        const std::string path = "ptx_l2_priority_test.ptx";
        { std::FILE* f = std::fopen(path.c_str(), "w"); std::fputs(r.output_ptx.c_str(), f); std::fclose(f); }
        // The settle helpers are not linked here: assemble as a relocatable object.
        const std::string command = std::string(HBFSIM_TEST_PTXAS) + " -c -arch=sm_120 " + path +
                                    " -o ptx_l2_priority_test.o 2> ptx_l2_priority_test.log";
        CHECK(std::system(command.c_str()) == 0);
    }
#endif

    // Selection: environment first, then the profile key, else unchanged;
    // an unknown value is refused (unchanged, with a reason).
    namespace fi = hbfsim::fast_impl;
    CHECK(fi::l2_priority_choice(nullptr, "").value == "unchanged");
    CHECK(fi::l2_priority_choice(nullptr, "last").value == "last");
    CHECK(fi::l2_priority_choice("first", "last").value == "first");
    CHECK(fi::l2_priority_choice("normal", "").value == "normal");
    CHECK(fi::l2_priority_choice("unchanged", "last").value == "unchanged");
    const auto bad = fi::l2_priority_choice("highest", "");
    CHECK(bad.value == "unchanged");
    CHECK(bad.reason == "l2_priority_unknown");

    // The device the copies would run on: HBFSIM_DEVICE_CC ("major.minor")
    // overrides; otherwise the CUDA driver's visible devices, an sm_12x one
    // winning (the transformed module may run on any of them).
    CHECK(fi::parse_device_cc("12.0") == 120);
    CHECK(fi::parse_device_cc("9.0") == 90);
    CHECK(fi::parse_device_cc("12.1") == 121);
    CHECK(fi::parse_device_cc("") == 0);
    CHECK(fi::parse_device_cc("sm_90") == 0);
    CHECK(fi::parse_device_cc("12") == 0);
    CHECK(fi::copy_hint_device({90, 120}) == 120);
    CHECK(fi::copy_hint_device({120, 90}) == 120);
    CHECK(fi::copy_hint_device({90, 80}) == 80);
    CHECK(fi::copy_hint_device({}) == 0);
    setenv("HBFSIM_DEVICE_CC", "9.0", 1);
    CHECK(fi::device_cc_from_environment() == 90);
    unsetenv("HBFSIM_DEVICE_CC");
    // --device (GPU test): the driver reports this machine's card.
    if (device_mode) {
        const int cc = fi::device_cc_from_environment();
        std::printf("ptx_l2_priority: device compute capability %d\n", cc);
        if (cc == 0) {
            std::puts("ptx_l2_priority: no visible CUDA device; device checks skipped");
            return 77;
        }
        const auto r = transformed(module("sm_120"), "last", cc);
        if (cc / 10 == 12) {
            CHECK(hinted_copies(r.output_ptx) == 0);
            CHECK(r.l2_priority_copy_note == "not_emitted_sm_12x_cache_hint_fault");
        } else {
            CHECK(hinted_copies(r.output_ptx) == 1);
        }
    }
    std::puts("ptx_l2_priority: all checks passed");
    return 0;
}
