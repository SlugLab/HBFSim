// PTX pass, FAST settle modules, ordinary (non-copy) loads on a dependent
// chain. Requirements (dependent-chain fixes):
//  - the load is issued before its page bookkeeping, so the bookkeeping's
//    memory round trips overlap the load instead of delaying it;
//  - the claim of a page is one atomic (atom.max of the launch epoch) with the
//    latency-table entry loaded before it, not a state read followed by an
//    exchange (a state newer than the launch epoch takes an exchange);
//  - consume variants stamp the claim with the time the load was issued
//    (%hbfsim_cw_tc, read before the load), not the time the bookkeeping
//    finished;
//  - the computed stall reads the clock at a load's first use only after the
//    loaded value is available (a branch on the used register precedes the
//    %globaltimer read), so the time the real load takes is part of the hop;
//  - the need of a claim is shared by every lane of the warp instruction
//    (vote.any, then a warp maximum into %hbfsim_cw_ld): the lanes of one
//    load complete together;
//  - cp.async logs keep the state read + exchange; the computed stall of a
//    cp.async.wait_group is accounted after the wait instruction.
#include "transform.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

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
    for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

// Loads of four register widths; each value is used by a later instruction.
const char* kChain = R"(.version 9.0
.target sm_120
.address_size 64

.visible .entry chain_kernel(
	.param .u64 chain_kernel_param_0,
	.param .u64 chain_kernel_param_1
)
{
	.reg .pred 	%p<2>;
	.reg .b16 	%rs<4>;
	.reg .b32 	%r<20>;
	.reg .f32 	%f<4>;
	.reg .b64 	%rd<20>;

	ld.param.u64 	%rd1, [chain_kernel_param_0];
	ld.param.u64 	%rd2, [chain_kernel_param_1];
	cvta.to.global.u64 	%rd3, %rd1;
	ld.global.u32 	%r1, [%rd3];
	and.b32 	%r2, %r1, 1023;
	mul.wide.u32 	%rd4, %r2, 4;
	add.s64 	%rd5, %rd3, %rd4;
	ld.global.u32 	%r3, [%rd5+4096];
	add.s32 	%r4, %r3, %r1;
	ld.global.u64 	%rd6, [%rd5+8192];
	add.s64 	%rd7, %rd6, 1;
	ld.global.f32 	%f1, [%rd5+12288];
	add.f32 	%f2, %f1, %f1;
	ld.global.u16 	%rs1, [%rd5+16384];
	cvt.u32.u16 	%r5, %rs1;
	st.global.u32 	[%rd2], %r4;
	st.global.u64 	[%rd2+8], %rd7;
	st.global.f32 	[%rd2+16], %f2;
	st.global.u32 	[%rd2+20], %r5;
	ret;
}
)";

// One cp.async group completed by cp.async.wait_group 0.
const char* kCopy = R"(.version 9.0
.target sm_120
.address_size 64

.visible .entry copy_kernel(
	.param .u64 copy_kernel_param_0
)
{
	.reg .b32 	%r<8>;
	.reg .b64 	%rd<4>;
	.shared .align 16 .b8 smem[256];

	ld.param.u64 	%rd1, [copy_kernel_param_0];
	mov.u32 	%r2, smem;
	mov.u32 	%r3, 16;
	cp.async.cg.shared.global [ %r2 + 0 ], [ %rd1 + 0 ], 0x10, %r3;
	cp.async.commit_group;
	cp.async.wait_group 	0;
	bar.sync 	0;
	ld.shared.u32 	%r5, [%r2];
	st.global.u32 	[%rd1], %r5;
	ret;
}
)";

hbfsim::ptx::TransformResult transformed(const std::string& ptx, const std::string& mode)
{
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = ptx;
    request.fast_settle = true;
    request.fast_consume = mode != "settle";
    request.fast_consume_slack = mode == "slack" || mode == "auto";
    request.fast_auto_serial = mode == "auto";
    request.request_bytes = mode == "auto";
    return hbfsim::ptx::transform_ptx(request);
}

std::string entry_body(const std::string& ptx, const std::string& name)
{
    const auto begin = ptx.find(".entry " + name);
    CHECK(begin != std::string::npos);
    const auto end = ptx.find("\n}\n", begin);
    CHECK(end != std::string::npos);
    return ptx.substr(begin, end - begin);
}

const std::string kLog = "// HBFSim FAST settle log";
const std::string kWait = "// HBFSim FAST consume wait";
const std::string kClaim = "atom.relaxed.gpu.global.max.u32";

// The log block of the load 'line': from its marker to the next marker (or
// the end).
std::string log_block(const std::string& body, const std::string& line, std::size_t& load_at)
{
    load_at = body.find(line);
    CHECK(load_at != std::string::npos);
    const auto marker = body.rfind(kLog, load_at);
    CHECK(marker != std::string::npos);
    auto next = body.find(kLog, load_at);
    const auto wait = body.find(kWait, load_at);
    if (wait < next) next = wait;
    load_at -= marker;
    return body.substr(marker, next == std::string::npos ? std::string::npos : next - marker);
}

void assemble(const std::string& ptx, const std::string& name)
{
#if defined(HBFSIM_TEST_PTXAS)
    const std::string path = "ptx_chain_transform_" + name + ".ptx";
    std::ofstream(path) << ptx;
    const std::string command = std::string("'") + HBFSIM_TEST_PTXAS + "' -arch=sm_120 " + path + " -o " + path +
                                ".cubin > " + path + ".log 2>&1";
    const int status = std::system(command.c_str());
    if (status != 0) std::fprintf(stderr, "ptxas failed (%d); see %s.log\n", status, path.c_str());
    CHECK(status == 0);
#else
    (void)ptx;
    (void)name;
#endif
}

}  // namespace

int main()
{
#if !defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    std::puts("ptx_chain_transform: no device helper in this build; skipped");
    return 0;
#else
    setenv("HBFSIM_FAST_SERIAL_KERNEL", "chain_kernel", 1);
    const auto serial = transformed(kChain, "settle");
    CHECK(entry_body(serial.output_ptx, "chain_kernel").find("call __hbfsim_serial_exit,") != std::string::npos);
    CHECK(entry_body(transformed(kChain, "wait").output_ptx, "chain_kernel").find("call __hbfsim_settle_exit,") != std::string::npos);
    unsetenv("HBFSIM_FAST_SERIAL_KERNEL");
    assemble(serial.output_ptx, "serial");
    const std::string loop = R"(.version 9.0
.target sm_120
.address_size 64
.visible .entry arbitrary_name(.param .u64 base)
{
    .reg .b64 %rd<5>;
    .reg .b32 %r<5>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [base];
    mov.u32 %r2, 0;
    mov.u32 %r4, 8;
head:
    mul.wide.u32 %rd2, %r2, 4;
    add.s64 %rd3, %rd1, %rd2;
    ld.global.u32 %r1, [%rd3];
    mul.wide.u32 %rd2, %r1, 4;
    add.s64 %rd4, %rd1, %rd2;
    ld.global.u32 %r2, [%rd4];
    add.s32 %r4, %r4, -1;
    setp.ne.s32 %p1, %r4, 0;
    @%p1 bra head;
    st.global.u32 [%rd1], %r2;
    ret;
}
)";
    const auto automatic = transformed(loop, "auto").output_ptx;
    CHECK(entry_body(automatic, "arbitrary_name").find("call __hbfsim_auto_exit,") != std::string::npos);
    CHECK(automatic.find("__hbfsim_auto_serial_arbitrary_name") != std::string::npos);
    const auto loop_body = entry_body(automatic, "arbitrary_name");
    CHECK(loop_body.find("ld.global.u32 %r1, [%rd3];") < loop_body.find("match.all.sync.b64"));
    CHECK(loop_body.find("%hbfsim_auto_steps, %hbfsim_sl_hits") != std::string::npos);
    assemble(automatic, "auto");
    auto multiline = loop;
    multiline.replace(multiline.find(".visible .entry"), 15, ".visible\n.entry");
    const auto spaced = transformed(multiline, "auto").output_ptx;
    CHECK(spaced.find(".visible\n.entry arbitrary_name(") != std::string::npos);
    assemble(spaced, "split_visibility");
    const auto no_auto = [](const std::string& ptx, const char* mode) {
        return entry_body(transformed(ptx, mode).output_ptx, "arbitrary_name")
                   .find("call __hbfsim_auto_exit,") == std::string::npos;
    };
    CHECK(no_auto(loop, "slack"));
    CHECK(no_auto(loop, "wait"));
    auto overwritten = loop;
    overwritten.insert(overwritten.find("    mul.wide.u32 %rd2, %r1"), "    mov.u32 %r1, 8;\n");
    CHECK(no_auto(overwritten, "auto"));
    auto mixed = loop;
    mixed.insert(mixed.find("head:"), "    ld.global.u32 %r1, [%rd1];\n");
    const auto mixed_body = entry_body(transformed(mixed, "auto").output_ptx, "arbitrary_name");
    CHECK(mixed_body.find("mov.pred %hbfsim_auto_valid, 0;") != std::string::npos);
    for (const auto& source : {"%r1, 4;", "%r2, 4;"}) {
        auto independent = loop;
        independent.replace(independent.find(source), 7, "%r4, 4;");
        CHECK(no_auto(independent, "auto"));
    }

    const std::vector<std::string> loads = {"ld.global.u32 \t%r1, [%rd3];", "ld.global.u32 \t%r3, [%rd5+4096];",
                                            "ld.global.u64 \t%rd6, [%rd5+8192];", "ld.global.f32 \t%f1, [%rd5+12288];",
                                            "ld.global.u16 \t%rs1, [%rd5+16384];"};
    for (const std::string mode : {"settle", "slack", "wait"}) {
        const auto result = transformed(kChain, mode);
        CHECK(result.modified);
        const auto body = entry_body(result.output_ptx, "chain_kernel");
        for (const auto& line : loads) {
            CHECK(count(body, line) == 1);
            std::size_t load = 0;
            const auto block = log_block(body, line, load);
            // The load is issued first: before the claim, after the address copy.
            const auto claim = block.find(kClaim);
            CHECK(claim != std::string::npos);
            CHECK(load < claim);
            CHECK(block.find("%hbfsim_sla_") < load);
            // No state read before the claim; the entry is loaded before it.
            CHECK(block.find("ld.relaxed.gpu.global.b32 %hbfsim_slv_") == std::string::npos);
            const auto entry = block.find("ld.relaxed.gpu.global.b64 %hbfsim_sle_");
            CHECK(entry != std::string::npos && entry < claim);
            // A state newer than the launch epoch takes an exchange.
            CHECK(block.find("setp.gt.u32", claim) != std::string::npos);
            CHECK(block.find("atom.relaxed.gpu.global.exch.b32", claim) != std::string::npos);
            // Single claimant: no warp exchange. Zero transfer skips the
            // reservation, and a later queue deadline still rounds up.
            const auto multi = block.find("$L__hbfsim_cw_multi_", claim);
            CHECK((multi != std::string::npos) == (mode == "wait"));
            if (mode == "wait") {
                const auto reserve = block.find("atom.relaxed.gpu.global.add.u64", claim);
                CHECK(block.find("bra $L__hbfsim_cw_lat_", claim) < reserve && reserve < multi);
                CHECK(block.find("vote.sync.ballot", claim) == std::string::npos);
                const auto round = block.find("div.u64", reserve);
                CHECK(round != std::string::npos && block.find("$L__hbfsim_cw_to_ns_", reserve) < round);
            }
            if (mode == "settle") continue;
            // Issue time stamped before the load; the fold uses it.
            const auto stamp = block.find("mov.u64 %hbfsim_cw_tc, %globaltimer;");
            CHECK(stamp != std::string::npos && stamp < load);
            CHECK(block.find("%hbfsim_cw_tc", claim) != std::string::npos);
            CHECK(block.find("mov.u64 %hbfsim_cw_t, %globaltimer;", claim) == std::string::npos);
            // The need is shared by the warp after the lanes reconverge.
            const auto skip = block.rfind("$L__hbfsim_sl_skip_");
            CHECK(skip != std::string::npos);
            CHECK(block.find("activemask.b32 %hbfsim_cw_issue_") < stamp);
            CHECK(block.find("activemask.b32", skip) == std::string::npos);
            CHECK(count(block.substr(skip), ", %hbfsim_cw_issue_") == 3);
            CHECK(block.find("vote.sync.any.pred", skip) != std::string::npos);
            CHECK(block.find("redux.sync.max.u32", skip) != std::string::npos);
            CHECK(block.find("%hbfsim_cw_ld", skip) != std::string::npos);
        }
        if (mode == "slack") {
            // At each first use the clock is read after a branch on the used
            // register (the loaded value is available).
            for (const auto& [use, reg] : std::vector<std::pair<std::string, std::string>>{
                     {"and.b32 \t%r2, %r1, 1023;", "%r1"},
                     {"add.s32 \t%r4, %r3, %r1;", "%r3"},
                     {"add.s64 \t%rd7, %rd6, 1;", "%rd6"},
                     {"add.f32 \t%f2, %f1, %f1;", "%f1"},
                     {"cvt.u32.u16 \t%r5, %rs1;", "%rs1"}}) {
                const auto at = body.find(use);
                CHECK(at != std::string::npos);
                const auto wait = body.rfind(kWait, at);
                CHECK(wait != std::string::npos);
                const auto block = body.substr(wait, at - wait);
                const auto clock = block.find("%globaltimer");
                CHECK(clock != std::string::npos);
                const auto dependency = block.find(", " + reg + ";");
                CHECK(dependency != std::string::npos && dependency < clock);
                CHECK(block.find("bra", dependency) < clock);
            }
        }
        assemble(result.output_ptx, mode);
    }
    // A predicated-off lane neither submits a need nor joins the reduction.
    std::string guarded = kChain;
    guarded.insert(guarded.find(loads.front()),
                   "mov.u32 %r1, %tid.x;\n\tsetp.eq.u32 %p1, %r1, 0;\n\t@!%p1 ");
    const auto predicated = transformed(guarded, "wait");
    const auto pred_body = entry_body(predicated.output_ptx, "chain_kernel");
    CHECK(pred_body.find(", !%p1, %hbfsim_cw_issue_") < pred_body.find(loads.front()));
    CHECK(pred_body.find("@%p1 bra $L__hbfsim_cw_sh_") < pred_body.find(kClaim));
    assemble(predicated.output_ptx, "guarded");
    // cp.async: unchanged claim; the computed stall is accounted after the wait.
    for (const std::string mode : {"slack", "wait"}) {
        const auto result = transformed(kCopy, mode);
        const auto body = entry_body(result.output_ptx, "copy_kernel");
        CHECK(body.find("ld.relaxed.gpu.global.b32 %hbfsim_slv_") != std::string::npos);
        CHECK(body.find(kClaim) == std::string::npos);
        const auto wait_line = body.find("cp.async.wait_group \t0;");
        CHECK(wait_line != std::string::npos);
        const auto marker = body.find(kWait);
        CHECK(marker != std::string::npos);
        if (mode == "slack") {
            CHECK(marker > wait_line);
        } else {
            CHECK(marker < wait_line);
        }
        assemble(result.output_ptx, "copy_" + mode);
    }
    std::puts("ptx_chain_transform: all checks passed");
    return 0;
#endif
}
