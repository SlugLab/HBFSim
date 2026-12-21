// PTX pass, FAST settle mode with the consume-point wait (HBFSIM_FAST_CONSUME):
// the first touch of a page is claimed inline as in settle mode, but the
// claiming thread then computes the page's modeled ready time and the warp
// waits for it where the data is first needed: at the cp.async.wait_group
// that completes the copy's commit group, or, for an ordinary load, before
// the first later instruction that reads its destination register. Nothing
// waits at the copy or load itself.
#include "transform.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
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
    for (auto at = text.find(needle); at != std::string::npos;
         at = text.find(needle, at + needle.size())) {
        ++n;
    }
    return n;
}

// A Triton-like software pipeline: two commit groups in the prologue, a loop
// that waits for the oldest group, reads shared memory, and issues the next
// group; a final wait_group 0; and an ordinary load whose value is used two
// instructions later.
const char* kModule = R"(.version 9.0
.target sm_120
.address_size 64

.visible .entry pipe_kernel(
	.param .u64 pipe_kernel_param_0,
	.param .u64 pipe_kernel_param_1,
	.param .u32 pipe_kernel_param_2
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<40>;
	.reg .b64 	%rd<20>;
	.shared .align 16 .b8 smem[4096];

	ld.param.u64 	%rd1, [pipe_kernel_param_0];
	ld.param.u64 	%rd2, [pipe_kernel_param_1];
	ld.param.u32 	%r1, [pipe_kernel_param_2];
	mov.u32 	%r2, smem;
	mov.u32 	%r3, 16;
	cp.async.cg.shared.global [ %r2 + 0 ], [ %rd1 + 0 ], 0x10, %r3;
	cp.async.commit_group;
	add.s64 	%rd3, %rd1, 4096;
	add.s32 	%r6, %r2, 16;
	cp.async.cg.shared.global [ %r6 + 0 ], [ %rd3 + 0 ], 0x10, %r3;
	cp.async.commit_group;
	mov.u32 	%r4, 0;
$L__BB0_1:
	cp.async.wait_group 	1;
	bar.sync 	0;
	ld.shared.u32 	%r5, [%r2];
	add.s32 	%r4, %r4, %r5;
	add.s64 	%rd1, %rd1, 8192;
	add.s32 	%r7, %r2, 32;
	cp.async.cg.shared.global [ %r7 + 0 ], [ %rd1 + 0 ], 0x10, %r3;
	cp.async.commit_group;
	setp.lt.s32 	%p1, %r4, %r1;
	@%p1 bra 	$L__BB0_1;
	cp.async.wait_group 	0;
	bar.sync 	0;
	ld.global.u32 	%r20, [%rd2];
	add.s32 	%r21, %r4, 1;
	add.s32 	%r22, %r20, %r21;
	st.global.u32 	[%rd2+4], %r22;
	ret;
}
)";

hbfsim::ptx::TransformResult transformed(const std::string& ptx, bool consume,
                                         bool slack = false)
{
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = ptx;
    request.fast_settle = true;
    request.fast_consume = consume;
    request.fast_consume_slack = slack;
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

std::vector<std::size_t> positions(const std::string& text, const std::string& needle)
{
    std::vector<std::size_t> at;
    for (auto p = text.find(needle); p != std::string::npos; p = text.find(needle, p + 1)) {
        at.push_back(p);
    }
    return at;
}

const std::string kWait = "// HBFSim FAST consume wait";
const std::string kCommit = "// HBFSim FAST consume commit";

}  // namespace

int main()
{
#if !defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    std::puts("ptx_consume_transform: no device helper in this build; skipped");
    return 0;
#else
    const auto consume = transformed(kModule, true);
    CHECK(consume.modified);
    const auto entry = entry_body(consume.output_ptx, "pipe_kernel");

    // Only the active lanes copying a page share that instruction's deadline.
    CHECK(count(entry, "match.any.sync.b64 %hbfsim_cw_peers_") == 3);
    CHECK(count(entry, "max.u64 %hbfsim_cw_cur, %hbfsim_cw_cur, %hbfsim_cw_ln;") == 3);
    CHECK(count(entry, "bar.sync") == count(kModule, "bar.sync"));
    CHECK(count(entry_body(transformed(kModule, true, true).output_ptx, "pipe_kernel"),
                "%hbfsim_cw_peers_") == 0);

    // A copy can carry fewer valid bytes than its destination width.
    CHECK(count(entry, "add.u32 %hbfsim_sl_hitb, %hbfsim_sl_hitb, %r3;") == 3);
    hbfsim::ptx::TransformRequest sizes{};
    sizes.full_ptx = kModule;
    sizes.fast_settle = sizes.fast_consume = sizes.request_bytes = true;
    const auto counted = hbfsim::ptx::transform_ptx(sizes);
    CHECK(count(entry_body(counted.output_ptx, "pipe_kernel"), "redux.sync.add.u32") == 3);

    // Settle bracketing is kept; the consume parameters are read once.
    // One entry call (the settle view plus the zero-wait flag), not two.
    CHECK(count(entry, "__hbfsim_settle_enter2") == 1);
    CHECK(count(entry, "__hbfsim_settle_enter,") == 0);
    CHECK(count(entry, "__hbfsim_consume_enter") == 0);
    // Every load still gets the settle claim (3 copies + 1 ordinary load).
    CHECK(count(entry, "atom.relaxed.gpu.global.exch.b32") == 4);

    // One wait before each cp.async.wait_group, one for the ordinary load,
    // and one before the exit: a block does not retire with copies or loads
    // still in flight, so everything outstanding is waited for there.
    CHECK(count(entry, kWait) == 4);
    CHECK(entry.rfind(kWait) > entry.find("st.global.u32 	[%rd2+4], %r22;"));
    CHECK(entry.rfind(kWait) < entry.rfind("__hbfsim_settle_exit"));
    // One queue shift per commit_group.
    CHECK(count(entry, kCommit) == 3);

    // Each wait_group is directly preceded by its wait block: the last wait
    // marker before the wait_group comes after the previous original line.
    for (const auto* wait : {"cp.async.wait_group \t1;", "cp.async.wait_group \t0;"}) {
        const auto at = entry.find(wait);
        CHECK(at != std::string::npos);
        const auto marker = entry.rfind(kWait, at);
        CHECK(marker != std::string::npos);
        // No original instruction between the marker and the wait_group.
        const auto between = entry.substr(marker, at - marker);
        CHECK(between.find("cp.async.commit_group;") == std::string::npos);
        CHECK(between.find("bar.sync") == std::string::npos);
    }

    // Nothing waits at a copy: from each cp.async to the next original
    // commit_group there is no wait marker.
    for (const auto copy : positions(entry, "\tcp.async.cg.shared.global [ %r")) {
        const auto next_commit = entry.find("\tcp.async.commit_group;", copy);
        CHECK(next_commit != std::string::npos);
        CHECK(entry.substr(copy, next_commit - copy).find(kWait) == std::string::npos);
    }

    // The ordinary load waits after the load and before the first line that
    // reads %r20 (the add two lines later), not before the add of %r21.
    {
        const auto load = entry.find("ld.global.u32 \t%r20, [%rd2];");
        const auto use = entry.find("add.s32 \t%r22, %r20, %r21;");
        const auto other = entry.find("add.s32 \t%r21, %r4, 1;");
        CHECK(load != std::string::npos && use != std::string::npos && other != std::string::npos);
        const auto marker = entry.rfind(kWait, use);
        CHECK(marker != std::string::npos && marker > other && marker > load);
    }

    // The original instructions are kept verbatim.
    for (const auto* line : {"cp.async.cg.shared.global [ %r2 + 0 ], [ %rd1 + 0 ], 0x10, %r3;",
                             "cp.async.wait_group \t1;", "@%p1 bra \t$L__BB0_1;",
                             "ld.global.u32 \t%r20, [%rd2];", "st.global.u32 \t[%rd2+4], %r22;"}) {
        CHECK(count(entry, line) == 1);
    }

    // The exit tells the settle step not to apply the rule (bit 31 of the
    // registers argument): the delay was already waited in the kernel.
    CHECK(count(entry, "st.param.b32 [%hbfsim_sl_xr_") == 1);
    CHECK(entry.find("], 2147483648;") != std::string::npos);

    // The pool queue is reserved once per warp and copy instruction (the
    // lowest claiming lane for the warp's claimed pages), not once per page.
    CHECK(count(entry, "vote.sync.ballot.b32") == 3);  // only the copies need a ballot
    CHECK(count(entry, "atom.relaxed.gpu.global.add.u64") == 4);
    // Moving an idle queue up to now needs no returned value.
    CHECK(count(entry, "red.relaxed.gpu.global.max.u64") == 4);
    CHECK(count(entry, "atom.relaxed.gpu.global.max.u64") == 0);
    CHECK(entry.find("nanosleep.u32") != std::string::npos);

    // Computed-stall variant: same claims and the same wait points, but the
    // warp only adds the time it would have waited to its stall register;
    // nothing sleeps, no queue word is touched, and the exit hands the
    // stall to the settle step (bit 30 of the registers argument).
    {
        const auto slack = transformed(kModule, true, true);
        const auto body = entry_body(slack.output_ptx, "pipe_kernel");
        CHECK(count(body, "__hbfsim_settle_enter2") == 1);
        CHECK(count(body, kWait) == 4);
        CHECK(count(body, kCommit) == 3);
        CHECK(body.find("nanosleep") == std::string::npos);
        CHECK(body.find("atom.relaxed.gpu.global.add.u64") == std::string::npos);
        CHECK(body.find("red.relaxed.gpu.global.max.u64") == std::string::npos);
        CHECK(body.find("%hbfsim_cw_stall") != std::string::npos);
        CHECK(body.find("], 1073741824;") != std::string::npos);
        // The exit argument is the 64-bit accumulator (chain << 40 | latency
        // bits, fast_latency.hpp); slack puts its stall in the latency bits.
        CHECK(body.find("st.param.b64 [%hbfsim_sl_xc_") != std::string::npos);
        CHECK(body.find("or.b64 %hbfsim_cw_x, %hbfsim_cw_x, %hbfsim_cw_y;") != std::string::npos);
    }

    // Without the switch the module is plain settle.
    const auto settle = transformed(kModule, false);
    CHECK(settle.output_ptx.find("hbfsim_cw") == std::string::npos);
    CHECK(count(entry_body(settle.output_ptx, "pipe_kernel"), "__hbfsim_settle_enter2") == 0);

    // A copy completed through an mbarrier has no wait_group consumer the
    // pass can place the wait at: the module falls back to plain settle
    // (claims logged, settle rule after the kernel) and says why.
    {
        std::string mbar = kModule;
        const std::string anchor = "\tcp.async.commit_group;\n\tmov.u32 \t%r4, 0;";
        const auto at = mbar.find(anchor);
        CHECK(at != std::string::npos);
        mbar.insert(at, "\tcp.async.mbarrier.arrive.noinc.shared.b64 [%r2];\n");
        const auto fallback = transformed(mbar, true);
        const auto body = entry_body(fallback.output_ptx, "pipe_kernel");
        CHECK(body.find("__hbfsim_settle_enter2") == std::string::npos);
        CHECK(body.find("__hbfsim_settle_enter") != std::string::npos);
        CHECK(body.find("hbfsim_cw") == std::string::npos);
        CHECK(fallback.consume_refusal == "async_copy_completion_without_wait_group");
    }

    // A register-limited native kernel keeps its blocks per SM: with a
    // block size from .reqntid and the native register count from ptxas (a
    // stand-in reporting 120 registers), the entry gets .maxnreg 128 before
    // its body; plain settle and a kernel without .reqntid get none.
    {
        const std::string fake = "fake_ptxas_120.sh";
        std::ofstream(fake) << "#!/bin/sh\n"
                               "echo \"ptxas info    : Compiling entry function 'pipe_kernel' for 'sm_120'\"\n"
                               "echo \"ptxas info    : Used 120 registers\"\n";
        CHECK(std::system(("chmod +x " + fake).c_str()) == 0);
        std::string limited = kModule;
        const std::string open = ")\n{\n\t.reg .pred";
        const auto at = limited.find(open);
        CHECK(at != std::string::npos);
        limited.insert(at + 2, ".reqntid 128\n");
        hbfsim::ptx::TransformRequest request{};
        request.full_ptx = limited;
        request.fast_settle = true;
        request.fast_consume = true;
        request.ptxas = "./" + fake;
        const auto capped = hbfsim::ptx::transform_ptx(request);
        const auto body = entry_body(capped.output_ptx, "pipe_kernel");
        CHECK(count(body, ".maxnreg 128") == 1);
        CHECK(body.find(".maxnreg 128") < body.find("{"));
        request.full_ptx.insert(at + 2, ".maxnreg 120\n");
        CHECK(count(entry_body(hbfsim::ptx::transform_ptx(request).output_ptx,
                               "pipe_kernel"), ".maxnreg") == 1);
        request.full_ptx = limited;
        request.fast_consume = false;
        CHECK(entry_body(hbfsim::ptx::transform_ptx(request).output_ptx, "pipe_kernel")
                  .find(".maxnreg") == std::string::npos);
        request.fast_consume = true;
        request.full_ptx = kModule;
        CHECK(entry_body(hbfsim::ptx::transform_ptx(request).output_ptx, "pipe_kernel")
                  .find(".maxnreg") == std::string::npos);

        // Preserve a native 1,024-thread launch across toolkit versions.
        std::ofstream(fake) << "#!/bin/sh\n"
                               "echo \"ptxas info    : Compiling entry function 'pipe_kernel' for 'sm_120'\"\n"
                               "echo \"ptxas info    : Used 32 registers\"\n";
        request.full_ptx += "\n// wide native kernel\n";
        request.fast_consume = false;
        CHECK(count(entry_body(hbfsim::ptx::transform_ptx(request).output_ptx,
                               "pipe_kernel"), ".maxnreg 64") == 1);
    }

#if defined(HBFSIM_TEST_PTXAS)
    // The whole output (kernel + embedded helper) assembles.
    {
        const std::string path = "ptx_consume_transform_test.ptx";
        std::ofstream(path) << counted.output_ptx;
        const std::string command = std::string("'") + HBFSIM_TEST_PTXAS +
                                    "' -arch=sm_120 " + path + " -o " + path + ".cubin > " +
                                    path + ".log 2>&1";
        const int status = std::system(command.c_str());
        if (status != 0) {
            std::fprintf(stderr, "ptxas failed (%d); see %s.log\n", status, path.c_str());
        }
        CHECK(status == 0);
    }
#endif
    std::puts("ptx_consume_transform: all checks passed");
    return 0;
#endif
}
