// PTX pass: device functions that read global memory move into the kernel
// before the FAST claims are placed (src/ptxpass_hbf/inline_calls.hpp).
#include "inline_calls.hpp"
#include "transform.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#define CHECK(condition)                                                                        \
    do {                                                                                        \
        if (!(condition)) {                                                                     \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #condition);        \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (false)

namespace {

std::size_t count(const std::string& text, const std::string& needle)
{
    std::size_t n = 0;
    for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

// The shape nvJitLink gives cuVS's graph search: prototypes, a distance
// function with a struct parameter and a result, called twice, and a function
// without global loads.
const std::string kModule = R"(.version 9.0
.target sm_120
.address_size 64

.func  (.param .b32 func_retval0) distance
(
	.param .align 16 .b8 distance_param_0[32],
	.param .b32 distance_param_1
)
;
.func plain
(
	.param .b32 plain_param_0
)
;

.visible .entry search(
	.param .u64 search_param_0,
	.param .u64 search_param_1
)
.reqntid 64
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<9>;
	.reg .b64 	%rd<6>;

	ld.param.u64 	%rd1, [search_param_0];
	ld.param.u64 	%rd2, [search_param_1];
	mov.b32 	%r1, 200;
	mov.b32 	%r2, 7;
	{ // callseq 0, 0
	.param .align 16 .b8 	param0[32];
	.param .b32 	param1;
	.param .b32 	retval0;
	st.param.v2.b32 	[param0+16], {%r1, %r2};
	st.param.v2.b64 	[param0], {%rd1, %rd2};
	st.param.b32 	[param1], 5;
	call.uni (retval0), distance, (param0, param1);
	ld.param.b32 	%r3, [retval0];
	} // callseq 0
	setp.eq.b32 	%p1, %r3, 0;
	@%p1 bra 	$L__BB0_2;
	{ // callseq 1, 0
	.param .align 16 .b8 	param0[32];
	.param .b32 	param1;
	.param .b32 	retval0;
	st.param.v2.b32 	[param0+16], {%r1, %r2};
	st.param.v2.b64 	[param0], {%rd1, %rd2};
	st.param.b32 	[param1], %r3;
	call.uni (retval0), distance, (param0, param1);
	ld.param.b32 	%r4, [retval0];
	} // callseq 1
	st.global.b32 	[%rd2], %r4;
$L__BB0_2:
	{ // callseq 2, 0
	.param .b32 	param0;
	st.param.b32 	[param0], %r3;
	call.uni plain, (param0);
	} // callseq 2
	ret;
}
.func  (.param .b32 func_retval0) distance(
	.param .align 16 .b8 distance_param_0[32],
	.param .b32 distance_param_1
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<9>;
	.reg .b64 	%rd<6>;

	ld.param.b64 	%rd1, [distance_param_0];
	ld.param.v2.b32 	{%r1, %r2}, [distance_param_0+16];
	ld.param.b32 	%r3, [distance_param_1];
	mul.wide.u32 	%rd2, %r1, %r3;
	add.s64 	%rd3, %rd1, %rd2;
	mov.b32 	%r5, 0;
	setp.gt.u32 	%p1, %r3, 100;
	@%p1 bra 	$L__BB1_2;
	ld.global.b32 	%r5, [%rd3];
	add.s32 	%r5, %r5, %r2;
$L__BB1_2:
	st.param.b32 	[func_retval0], %r5;
	ret;
}
.func plain(
	.param .b32 plain_param_0
)
{
	.reg .b32 	%r<3>;
	ld.param.b32 	%r1, [plain_param_0];
	st.shared.b32 	[%r1], %r1;
	ret;
}
)";

void check_inline()
{
    const auto result = hbfsim::ptx::inline_loading_functions(kModule);
    CHECK(result.calls == 2);
    CHECK(result.kept.empty());
    CHECK(count(result.ptx, "distance") == 0);           // calls, prototype and body are gone
    CHECK(count(result.ptx, "ld.global.b32") == 2);
    CHECK(count(result.ptx, "call.uni plain") == 1);     // no loads: still a call
    CHECK(count(result.ptx, ".func plain") == 2);
    CHECK(count(result.ptx, "$L__i1_L__BB1_2:") == 1 && count(result.ptx, "$L__i2_L__BB1_2:") == 1);
    const auto entry = result.ptx.substr(result.ptx.find(".entry"), result.ptx.find("\n}") - result.ptx.find(".entry"));
    CHECK(count(entry, "ld.global.b32") == 2);
    // The other argument registers: both halves of the struct reach the body.
    CHECK(entry.find("mov.b64 %rd_i1_a0_0, %rd1;") != std::string::npos);
    CHECK(entry.find("mov.b32 %r_i1_a0_20, %r2;") != std::string::npos);
    CHECK(entry.find("mov.b32 %r_i1_2, %r_i1_a0_20;") != std::string::npos);
    std::ofstream("ptx_inline_test.ptx") << result.ptx;
}

void check_refusals()
{
    auto local = kModule;
    local.replace(local.find("\tld.param.b64 \t%rd1, [distance_param_0];"), 0, "\t.local .align 8 .b8 \t__local_depot1[16];\n");
    const auto kept = hbfsim::ptx::inline_loading_functions(local);
    CHECK(kept.calls == 0 && kept.ptx == local);
    CHECK(kept.kept.size() == 1 && kept.kept.front() == "distance: local variable");
    // Without functions the module stays byte for byte the same.
    const std::string plain = ".version 9.0\n.target sm_120\n.address_size 64\n.visible .entry k()\n{\n\tret;\n}\n";
    CHECK(hbfsim::ptx::inline_loading_functions(plain).ptx == plain);
}

void check_pass()
{
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = kModule;
    request.to_patch_kernel = "search";
    request.fast_settle = true;
    request.fast_wait = true;
    const auto result = hbfsim::ptx::transform_ptx(request);
    CHECK(result.wait_mode == "wait");
    CHECK(result.inlined_calls == 2);
    CHECK(result.coverage.rewritten_instructions == 2);
    CHECK(result.output_ptx.find("__hbfsim_resolve, (") == std::string::npos);  // no per-access helper
    std::ofstream("ptx_inline_pass_test.ptx") << result.output_ptx;
}

// A 32-bit load into a 64-bit register, as nvJitLink writes it, and a kernel
// whose launch bound is a block size only.
void check_wide_target()
{
    const std::string ptx = R"(.version 9.0
.target sm_120
.address_size 64
.visible .entry wide(
	.param .u64 wide_param_0
)
.maxntid 128
{
	.reg .b32 	%r<4>;
	.reg .b64 	%rd<6>;

	ld.param.u64 	%rd1, [wide_param_0];
	ld.global.b32 	%rd2, [%rd1+40];
	add.s64 	%rd3, %rd2, %rd1;
	ld.global.b32 	%r1, [%rd3];
	st.global.b32 	[%rd1], %r1;
	ret;
}
)";
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = ptx;
    request.to_patch_kernel = "wide";
    request.fast_settle = true;
    request.fast_wait = true;
    request.triton_shared_bytes = 2048;
#if defined(HBFSIM_TEST_PTXAS)
    request.ptxas = HBFSIM_TEST_PTXAS;
#endif
    const auto out = hbfsim::ptx::transform_ptx(request).output_ptx;
    CHECK(out.find("setp.eq.b64 %hwx_p, %rd2,") != std::string::npos);
    CHECK(out.find("setp.eq.b32 %hwx_p, %r1,") != std::string::npos);
#if defined(HBFSIM_TEST_PTXAS)
    // 1,536 threads of the few registers it uses natively fit on an SM.
    CHECK(out.find(".maxnreg ") != std::string::npos);
    std::ofstream("ptx_inline_wide_test.ptx") << out;
    for (const char* name : {"ptx_inline_test", "ptx_inline_pass_test", "ptx_inline_wide_test"}) {
        const auto command = std::string("'" HBFSIM_TEST_PTXAS "' -arch=sm_120 ") + name + ".ptx -o " + name + ".cubin";
        CHECK(std::system(command.c_str()) == 0);
    }
#endif
}

}  // namespace

int main()
{
    check_inline();
    check_refusals();
#if !defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    std::puts("ptx_inline: no device helper in this build; emission not checked");
    return 0;
#endif
    check_pass();
    check_wide_target();
    std::puts("ptx_inline_test: PASS");
}
