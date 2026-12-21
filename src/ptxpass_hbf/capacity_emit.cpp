#include "capacity_emit.hpp"

#include <hbfsim/fast_capacity.hpp>

#include <sstream>
#include <string>

namespace hbfsim::ptx::capacity {
namespace {

namespace fc = hbfsim::fast_capacity;

std::string off(std::uint64_t value)
{
    return std::to_string(value);
}

}  // namespace

std::string prologue(std::uint64_t id)
{
    const auto skip = "$L__hbfsim_cp_off_" + std::to_string(id);
    std::ostringstream out;
    out << "    // HBFSim FAST capacity: hull and page table of this launch\n"
        << "    .reg .b64 %hbfsim_cp_area, %hbfsim_cp_begin, %hbfsim_cp_span, %hbfsim_cp_pte,"
           " %hbfsim_cp_touch, %hbfsim_cp_mask, %hbfsim_cp_lpg, %hbfsim_cp_lfr;\n"
        << "    .reg .b64 %hbfsim_cp_tag, %hbfsim_cp_slot, %hbfsim_cp_prev;\n"
        << "    .reg .b32 %hbfsim_cp_shift;\n"
        << "    .reg .pred %hbfsim_cp_q;\n"
        << "    mov.b64 %hbfsim_cp_area, 0;\n"
        << "    mov.b64 %hbfsim_cp_begin, 0;\n"
        << "    mov.b64 %hbfsim_cp_span, 0;\n"
        << "    mov.b64 %hbfsim_cp_pte, 0;\n"
        << "    mov.b64 %hbfsim_cp_touch, 0;\n"
        << "    mov.b64 %hbfsim_cp_mask, 0;\n"
        << "    mov.b32 %hbfsim_cp_shift, 0;\n"
        << "    mov.b64 %hbfsim_cp_lpg, -1;\n"
        << "    mov.b64 %hbfsim_cp_lfr, 0;\n"
        << "    setp.eq.u64 %hbfsim_cp_q, %hbfsim_sl_area, 0;\n"
        << "    @%hbfsim_cp_q bra " << skip << ";\n"
        << "    ld.global.u64 %hbfsim_cp_area, [%hbfsim_sl_area+" << off(fc::kSettleAreaWord) << "];\n"
        << "    setp.eq.u64 %hbfsim_cp_q, %hbfsim_cp_area, 0;\n"
        << "    @%hbfsim_cp_q bra " << skip << ";\n"
        // Version 1 has neither the reader slots nor 64-bit page tags.
        << "    ld.global.u64 %hbfsim_cp_prev, [%hbfsim_cp_area];\n"
        << "    setp.ne.u64 %hbfsim_cp_q, %hbfsim_cp_prev, " << fc::kAreaMagic << ";\n"
        << "    @%hbfsim_cp_q trap;\n"
        // One registration per warp before any lane may translate a page.
        // The settling warp releases this slot after all readers have exited.
        << "    mov.u64 %hbfsim_cp_tag, %gridid;\n"
        << "    rem.u64 %hbfsim_cp_slot, %hbfsim_cp_tag, " << hbfsim::fast_settle::kLaunchSlots << ";\n"
        << "    shl.b64 %hbfsim_cp_slot, %hbfsim_cp_slot, 3;\n"
        << "    add.u64 %hbfsim_cp_slot, %hbfsim_cp_slot, %hbfsim_cp_area;\n"
        << "    add.u64 %hbfsim_cp_tag, %hbfsim_cp_tag, 1;\n"
        << "    setp.eq.u64 %hbfsim_cp_q, %hbfsim_cp_tag, 0;\n"
        << "    @%hbfsim_cp_q trap;\n"
        << "    .reg .b32 %hbfsim_cp_lane;\n"
        << "    mov.u32 %hbfsim_cp_lane, %laneid;\n"
        << "    setp.eq.u32 %hbfsim_cp_q, %hbfsim_cp_lane, 0;\n"
        << "    @%hbfsim_cp_q atom.acquire.gpu.global.cas.b64 %hbfsim_cp_prev, [%hbfsim_cp_slot+"
        << offsetof(fc::CapacityArea, readers) << "], 0, %hbfsim_cp_tag;\n"
        << "    @%hbfsim_cp_q setp.ne.u64 %hbfsim_cp_q, %hbfsim_cp_prev, 0;\n"
        << "    @%hbfsim_cp_q setp.ne.u64 %hbfsim_cp_q, %hbfsim_cp_prev, %hbfsim_cp_tag;\n"
        << "    @%hbfsim_cp_q trap;\n"
        << "    bar.warp.sync 0xffffffff;\n"
        // Pair with the host's close-then-snapshot operation. A delayed
        // reader either appears in the snapshot or takes a fresh tag.
        << "    fence.sc.gpu;\n"
        << "    ld.relaxed.gpu.global.u64 %hbfsim_cp_prev, [%hbfsim_cp_area+"
        << offsetof(fc::CapacityArea, closed) << "];\n"
        << "    add.u64 %hbfsim_cp_prev, %hbfsim_cp_prev, 1;\n"
        << "    setp.eq.u64 %hbfsim_cp_q, %hbfsim_cp_prev, 0;\n"
        << "    @%hbfsim_cp_q trap;\n"
        << "    max.u64 %hbfsim_cp_tag, %hbfsim_cp_tag, %hbfsim_cp_prev;\n"
        << "    ld.global.u32 %hbfsim_cp_shift, [%hbfsim_cp_area+" << off(fc::kShiftOffset) << "];\n"
        << "    ld.global.v2.u64 {%hbfsim_cp_begin, %hbfsim_cp_span}, [%hbfsim_cp_area+"
        << off(fc::kHullOffset) << "];\n"
        << "    ld.global.v2.u64 {%hbfsim_cp_pte, %hbfsim_cp_touch}, [%hbfsim_cp_area+"
        << off(fc::kTablesOffset) << "];\n"
        << "    ld.global.u64 %hbfsim_cp_mask, [%hbfsim_cp_area+" << off(fc::kMaskOffset) << "];\n"
        << skip << ":\n";
    return out.str();
}

// Match the exit predicate and count the actual returning lanes. A grid
// may return at several sites, or one divergent group at a time. Keep this
// separate from the shared settle helper so timing-only PTX is unchanged.
std::string retire(std::uint64_t id)
{
    const auto done = "$L__hbfsim_cp_leave_" + std::to_string(id);
    std::ostringstream out;
    out << "    {\n"
        << "    .reg .pred q;\n"
        << "    .reg .b32 lanes, x, y, z;\n"
        << "    .reg .b64 n, blocks, prev, delta;\n"
        << "    setp.eq.u64 q, %hbfsim_cp_area, 0;\n"
        << "    @q bra " << done << ";\n"
        << "    activemask.b32 lanes;\n"
        << "    bar.warp.sync lanes;\n"
        << "    brev.b32 x, lanes;\n"
        << "    bfind.shiftamt.u32 x, x;\n"
        << "    mov.u32 y, %laneid;\n"
        << "    setp.ne.u32 q, x, y;\n"
        << "    @q bra " << done << ";\n"
        << "    popc.b32 x, lanes;\n"
        << "    cvt.u64.u32 delta, x;\n"
        << "    atom.acq_rel.gpu.global.add.u64 prev, [%hbfsim_cp_slot+"
        << offsetof(fc::CapacityArea, arrived) << "], delta;\n"
        << "    add.u64 prev, prev, delta;\n"
        << "    mov.u32 x, %ntid.x;\n"
        << "    mov.u32 y, %ntid.y;\n"
        << "    mov.u32 z, %ntid.z;\n"
        << "    mul.lo.u32 x, x, y;\n"
        << "    mul.lo.u32 x, x, z;\n"
        << "    mov.u32 y, %nctaid.z;\n"
        << "    mul.wide.u32 n, x, y;\n"
        << "    mov.u32 x, %nctaid.x;\n"
        << "    mov.u32 y, %nctaid.y;\n"
        << "    mul.wide.u32 blocks, x, y;\n"
        << "    mul.lo.u64 n, n, blocks;\n"
        << "    setp.ne.u64 q, prev, n;\n"
        << "    @q bra " << done << ";\n"
        << "    st.global.u64 [%hbfsim_cp_slot+" << offsetof(fc::CapacityArea, arrived) << "], 0;\n"
        << "    st.release.gpu.global.u64 [%hbfsim_cp_slot+"
        << offsetof(fc::CapacityArea, readers) << "], 0;\n"
        << done << ":\n"
        << "    }\n";
    return out.str();
}

Translation translate(const PtxMemoryOp& op, std::uint64_t id)
{
    const auto n = std::to_string(id);
    const auto a = "%hbfsim_cpa_" + n;   // logical address
    const auto o = "%hbfsim_cpo_" + n;   // offset in the hull
    const auto t = "%hbfsim_cpt_" + n;   // address to load from
    const auto g = "%hbfsim_cpg_" + n;   // hull page
    const auto p = "%hbfsim_cpp_" + n;
    const auto m = "%hbfsim_cpm_" + n;   // lanes in the miss branch
    const auto k = "%hbfsim_cpk_" + n;   // lanes missing the same page
    const auto l = "%hbfsim_cpl_" + n;   // the lane that asks the host
    const auto x = "%hbfsim_cpx_" + n;
    const auto y = "%hbfsim_cpy_" + n;
    const auto done = "$L__hbfsim_cp_done_" + n;
    const auto have = "$L__hbfsim_cp_have_" + n;
    const auto share = "$L__hbfsim_cp_share_" + n;
    std::ostringstream out;
    out << "    // HBFSim capacity translate " << n << "\n"
        << "    .reg .b64 " << a << ", " << o << ", " << t << ", " << g << ";\n"
        << "    .reg .pred " << p << ";\n"
        << "    .reg .b32 " << m << ", " << k << ", " << l << ", " << x << ", " << y << ";\n";
    if (op.offset != 0) {
        out << "    add.s64 " << a << ", " << op.base_register << ", " << op.offset << ";\n";
    } else {
        out << "    mov.b64 " << a << ", " << op.base_register << ";\n";
    }
    out << "    mov.b64 " << t << ", " << a << ";\n";
    if (!op.predicate.empty()) {
        // A load whose predicate is false reads nothing: no translation.
        const auto negated = op.predicate.starts_with("@!") ? "@" + op.predicate.substr(2)
                                                            : "@!" + op.predicate.substr(1);
        out << "    " << negated << " bra " << done << ";\n";
    }
    if (!op.source_size.empty()) {
        // A zero-size asynchronous copy reads no global memory.
        out << "    setp.eq.u32 " << p << ", " << op.source_size << ", 0;\n"
            << "    @" << p << " bra " << done << ";\n";
    }
    out << "    sub.s64 " << o << ", " << a << ", %hbfsim_cp_begin;\n"
        << "    setp.ge.u64 " << p << ", " << o << ", %hbfsim_cp_span;\n"
        << "    @" << p << " bra " << done << ";\n"
        << "    shr.u64 " << g << ", " << o << ", %hbfsim_cp_shift;\n"
        << "    setp.eq.u64 " << p << ", " << g << ", %hbfsim_cp_lpg;\n"
        << "    @" << p << " bra " << have << ";\n"
        << "    mov.b64 %hbfsim_cp_lpg, " << g << ";\n"
        // The elected lane publishes the touch, looks up the frame and
        // handles any miss. The other lanes take its answer by shuffle.
        << "    activemask.b32 " << m << ";\n"
        << "    match.any.sync.b64 " << k << ", " << g << ", " << m << ";\n"
        << "    brev.b32 " << l << ", " << k << ";\n"
        << "    bfind.shiftamt.u32 " << l << ", " << l << ";\n"
        << "    mov.u32 " << x << ", %laneid;\n"
        << "    setp.ne.u32 " << p << ", " << x << ", " << l << ";\n"
        << "    @" << p << " bra " << share << ";\n"
        // The launch's touch before the entry is read: the host reuses a
        // frame only when all potential readers have finished, and
        // invalidates the entry before it reads the touch word.
        << "    shl.b64 " << t << ", " << g << ", 3;\n"
        << "    add.s64 " << t << ", " << t << ", %hbfsim_cp_touch;\n"
        << "    red.relaxed.gpu.global.max.u64 [" << t << "], %hbfsim_cp_tag;\n"
        << "    fence.sc.gpu;\n"
        << "    shl.b64 " << t << ", " << g << ", 3;\n"
        << "    add.s64 " << t << ", " << t << ", %hbfsim_cp_pte;\n"
        << "    ld.relaxed.gpu.global.b64 %hbfsim_cp_lfr, [" << t << "];\n"
        << "    setp.ne.u64 " << p << ", %hbfsim_cp_lfr, 0;\n"
        << "    @" << p << " bra " << share << ";\n"
        << "    {\n"
        << "    .param .b64 %hbfsim_cm_r;\n"
        << "    .param .b64 %hbfsim_cm_a;\n"
        << "    .param .b64 %hbfsim_cm_p;\n"
        << "    st.param.b64 [%hbfsim_cm_a], %hbfsim_cp_area;\n"
        << "    st.param.b64 [%hbfsim_cm_p], " << g << ";\n"
        << "    call (%hbfsim_cm_r), __hbfsim_capacity_miss, (%hbfsim_cm_a, %hbfsim_cm_p);\n"
        << "    ld.param.b64 %hbfsim_cp_lfr, [%hbfsim_cm_r];\n"
        << "    }\n"
        << share << ":\n"
        << "    mov.b64 {" << x << ", " << y << "}, %hbfsim_cp_lfr;\n"
        << "    shfl.sync.idx.b32 " << x << ", " << x << ", " << l << ", 31, " << k << ";\n"
        << "    shfl.sync.idx.b32 " << y << ", " << y << ", " << l << ", 31, " << k << ";\n"
        << "    mov.b64 %hbfsim_cp_lfr, {" << x << ", " << y << "};\n"
        << have << ":\n"
        // frame + offset in the page (the entry carries the valid bit).
        << "    and.b64 " << t << ", " << o << ", %hbfsim_cp_mask;\n"
        << "    add.s64 " << t << ", " << t << ", %hbfsim_cp_lfr;\n"
        << "    sub.s64 " << t << ", " << t << ", " << off(fc::kPteValid) << ";\n"
        << done << ":\n";
    return {out.str(), t};
}

std::string miss_function()
{
    // Posts the hull page to the mailbox (ticket from the area's tail; wait
    // until the slot is free for the ticket, write the page, publish ticket
    // + 1), waits for the host's answer (ticket + 2), frees the slot for the
    // next round (ticket + slots), stores the entry into the page table and
    // returns it. An empty answer, or no answer within the area's timeout,
    // traps: a page never resolves silently to wrong data.
    std::ostringstream out;
    out << "\n// HBFSim FAST capacity miss (include/hbfsim/fast_capacity.hpp)\n"
        << ".func (.param .b64 %hbfsim_cm_ret) __hbfsim_capacity_miss(\n"
        << "    .param .b64 %hbfsim_cm_area,\n"
        << "    .param .b64 %hbfsim_cm_page\n"
        << ")\n"
        << "{\n"
        << "    .reg .b64 %a, %g, %mb, %mask, %t, %s, %v, %w, %now, %dl, %to;\n"
        << "    .reg .pred %q;\n"
        << "    ld.param.b64 %a, [%hbfsim_cm_area];\n"
        << "    ld.param.b64 %g, [%hbfsim_cm_page];\n"
        << "    ld.global.u64 %mb, [%a+" << off(fc::kMailboxOffset) << "];\n"
        << "    ld.global.u64 %mask, [%a+" << off(fc::kMailboxMaskOffset) << "];\n"
        << "    ld.global.u64 %to, [%a+" << off(fc::kTimeoutOffset) << "];\n"
        << "    red.relaxed.gpu.global.add.u64 [%a+" << off(fc::kMissesOffset) << "], 1;\n"
        << "    atom.relaxed.gpu.global.add.u64 %t, [%a+" << off(fc::kTailOffset) << "], 1;\n"
        << "    and.b64 %s, %t, %mask;\n"
        << "    shl.b64 %s, %s, " << off(6) << ";\n"
        << "    add.s64 %s, %s, %mb;\n"
        << "    mov.u64 %now, %globaltimer;\n"
        << "    add.u64 %dl, %now, %to;\n"
        << "$L__hbfsim_cm_free:\n"
        << "    ld.acquire.sys.global.u64 %v, [%s];\n"
        << "    setp.eq.u64 %q, %v, %t;\n"
        << "    @%q bra $L__hbfsim_cm_post;\n"
        << "    nanosleep.u32 64;\n"
        << "    mov.u64 %now, %globaltimer;\n"
        << "    setp.lt.u64 %q, %now, %dl;\n"
        << "    @%q bra $L__hbfsim_cm_free;\n"
        << "    trap;\n"
        << "$L__hbfsim_cm_post:\n"
        << "    st.relaxed.sys.global.u64 [%s+8], %g;\n"
        << "    add.u64 %w, %t, 1;\n"
        << "    st.release.sys.global.u64 [%s], %w;\n"
        << "    add.u64 %w, %t, 2;\n"
        << "$L__hbfsim_cm_wait:\n"
        << "    ld.acquire.sys.global.u64 %v, [%s];\n"
        << "    setp.eq.u64 %q, %v, %w;\n"
        << "    @%q bra $L__hbfsim_cm_done;\n"
        << "    nanosleep.u32 128;\n"
        << "    mov.u64 %now, %globaltimer;\n"
        << "    setp.lt.u64 %q, %now, %dl;\n"
        << "    @%q bra $L__hbfsim_cm_wait;\n"
        << "    trap;\n"
        << "$L__hbfsim_cm_done:\n"
        << "    ld.relaxed.sys.global.u64 %v, [%s+16];\n"
        << "    add.u64 %w, %t, %mask;\n"
        << "    add.u64 %w, %w, 1;\n"
        << "    st.release.sys.global.u64 [%s], %w;\n"
        << "    and.b64 %w, %v, " << off(fc::kPteValid) << ";\n"
        << "    setp.eq.u64 %q, %w, 0;\n"
        << "    @%q trap;\n"
        << "    ld.global.u64 %w, [%a+" << off(fc::kTablesOffset) << "];\n"
        << "    shl.b64 %s, %g, 3;\n"
        << "    add.s64 %s, %s, %w;\n"
        << "    st.relaxed.gpu.global.u64 [%s], %v;\n"
        << "    st.param.b64 [%hbfsim_cm_ret], %v;\n"
        << "    ret;\n"
        << "}\n";
    return out.str();
}

void insert_miss_function(std::string& ptx)
{
    const auto address_size = ptx.find(".address_size");
    const auto newline = address_size == std::string::npos ? std::string::npos
                                                           : ptx.find('\n', address_size);
    const auto at = newline == std::string::npos ? 0 : newline + 1;
    ptx.insert(at, miss_function());
}

}  // namespace hbfsim::ptx::capacity