#include "flash_emit.hpp"

#include "wait_ptx.hpp"

#include <hbfsim/fast_flash.hpp>
#include <hbfsim/fast_latency.hpp>
#include <hbfsim/fast_settle.hpp>

#include <cstddef>
#include <sstream>

namespace hbfsim::ptx {

// Flash effects of a claim (include/hbfsim/fast_flash.hpp), between the
// claim and its fold. The lanes with 'claimed' true replace their entry's
// service by the page's own: rest of the unit's program window, the bank's
// earlier reads and the page's array read. Predicated, no call and no branch
// that is ever taken: the warp's active set is what the fold expects. clock: the claim time, or
// empty to read it into %hbfsim_fl_c_<n>.
std::string flash_claim(const std::string& claimed, const std::string& entry,
                        const std::string& page, const std::string& n, bool slack,
                        const std::string& clock, const std::string& settle_area)
{
    namespace ff = hbfsim::fast_flash;
    constexpr auto at = offsetof(hbfsim::fast_settle::Area, flash);
    const auto r = [&](const char* name) { return "%hbfsim_fl_" + std::string{name} + "_" + n; };
    const auto c = r("c"), t = r("t"), w = r("w"), l = r("l"), b = r("b"), s = r("s"), x = r("x"),
               y = r("y"), z = r("z"), v = r("v"), a = r("a"), k = r("k"), g = r("g"), h = r("h"), q = r("q");
    const auto area = [&](std::size_t offset) {
        return "[" + settle_area + "+" + std::to_string(at + offset) + "]";
    };
    std::ostringstream out;
    out << "    // HBFSim FAST flash claim " << n << "\n"
        << "    .reg .b64 " << c << ", " << t << ", " << w << ", " << l << ", " << b << ", " << s
        << ", " << x << ", " << y << ", " << z << ", " << v << ", " << a << ";\n"
        << "    .reg .b32 " << k << ";\n"
        << "    .reg .pred " << g << ", " << h << ", " << q << ";\n"
        << "    mov.u64 " << c << ", " << (clock.empty() ? "%globaltimer" : clock) << ";\n"
        // The queues are walked in the order of the atomics below, which under
        // contention run microseconds after the load was issued. They use the
        // time now, and their wait is added to the issue time by the fold.
        << "    mov.u64 " << t << ", " << (clock.empty() ? c : std::string{"%globaltimer"}) << ";\n"
        << (slack ? "    add.u64 " + t + ", " + t + ", %hbfsim_cw_stall;\n" : std::string{})
        << "    mov.b64 " << w << ", 0;\n"
        << "    mov.b64 " << x << ", 0;\n"
        << "    @" << claimed << " ld.relaxed.gpu.global.b64 " << w << ", " << area(offsetof(ff::State, word)) << ";\n"
        << "    @" << claimed << " ld.relaxed.gpu.global.b64 " << x << ", " << area(offsetof(ff::State, page_latency)) << ";\n"
        << "    setp.ne.and.u64 " << g << ", " << w << ", 0, " << claimed << ";\n"
        // the page's array read
        << "    and.b64 " << l << ", " << entry << ", 1099511627775;\n"
        << "    setp.ne.and.u64 " << h << ", " << x << ", 0, " << g << ";\n"
        << "    @" << h << " mad.lo.u64 " << x << ", " << page << ", 4, " << x << ";\n"
        << "    @" << h << " ld.global.u32 " << k << ", [" << x << "];\n"
        << "    @" << h << " cvt.u64.u32 " << l << ", " << k << ";\n"
        // the page's bank
        << "    cvt.u32.u64 " << k << ", " << w << ";\n"
        << "    and.b32 " << k << ", " << k << ", 255;\n"
        << "    shr.u64 " << b << ", " << page << ", " << k << ";\n"
        << "    shr.u64 " << x << ", " << w << ", 32;\n"
        << "    and.b64 " << b << ", " << b << ", " << x << ";\n"
        << "    mov.b64 " << s << ", " << t << ";\n"
        // the rest of the unit's program window
        << "    and.b64 " << x << ", " << w << ", " << ff::kFlagBusy << ";\n"
        << "    setp.ne.and.u64 " << h << ", " << x << ", 0, " << g << ";\n"
        << "    cvt.u32.u64 " << k << ", " << w << ";\n"
        << "    bfe.u32 " << k << ", " << k << ", 8, 8;\n"
        << "    shr.u64 " << z << ", " << b << ", " << k << ";\n"
        << "    @" << h << " ld.global.u64 " << y << ", " << area(offsetof(ff::State, busy_stride_ns)) << ";\n"
        << "    @" << h << " mad.lo.u64 " << z << ", " << z << ", " << y << ", " << t << ";\n"
        << "    @" << h << " ld.global.u64 " << y << ", " << area(offsetof(ff::State, busy_period_mask)) << ";\n"
        << "    @" << h << " and.b64 " << z << ", " << z << ", " << y << ";\n"
        << "    @" << h << " ld.global.u64 " << y << ", " << area(offsetof(ff::State, busy_ns)) << ";\n"
        << "    mov.pred " << q << ", 0;\n"
        << "    @" << h << " setp.lt.u64 " << q << ", " << z << ", " << y << ";\n"
        << "    @" << q << " sub.u64 " << z << ", " << y << ", " << z << ";\n"
        << "    @" << q << " ld.global.u64 " << y << ", " << area(offsetof(ff::State, busy_cap_ns)) << ";\n"
        << "    @" << q << " min.u64 " << z << ", " << z << ", " << y << ";\n"
        << "    @" << q << " add.u64 " << s << ", " << s << ", " << z << ";\n"
        // the bank's queue
        << "    and.b64 " << x << ", " << w << ", " << ff::kFlagQueue << ";\n"
        << "    setp.ne.and.u64 " << h << ", " << x << ", 0, " << g << ";\n"
        << "    mad.lo.u64 " << x << ", " << b << ", 8, " << settle_area << ";\n"
        << "    @" << h << " red.relaxed.gpu.global.max.u64 [" << x << "+" << at + offsetof(ff::State, tail) << "], " << s << ";\n"
        << "    @" << h << " atom.relaxed.gpu.global.add.u64 " << y << ", [" << x << "+" << at + offsetof(ff::State, tail) << "], " << l << ";\n"
        << "    mov.b64 " << a << ", 0;\n"
        << "    @" << h << " mov.b64 " << a << ", " << y << ";\n"
        << "    @" << h << " max.u64 " << s << ", " << s << ", " << y << ";\n"
        // the end of the array read, then the channel's bus
        << "    add.u64 " << s << ", " << s << ", " << l << ";\n"
        << "    and.b64 " << y << ", " << w << ", " << ff::kFlagBus << ";\n"
        << "    setp.ne.and.u64 " << h << ", " << y << ", 0, " << g << ";\n"
        // The bank's atomics took microseconds under contention, more for some
        // claims than for others. The bus is walked at the time now, v later;
        // the branch, never taken, holds the clock until the atomic returned.
        << "    mov.b64 " << v << ", " << t << ";\n"
        << "    setp.eq.u64 " << q << ", " << a << ", 1;\n"
        << "    @" << q << " bra $L__hbfsim_fl_" << n << ";\n"
        << "    mov.u64 " << v << ", %globaltimer;\n"
        << (slack ? "    add.u64 " + v + ", " + v + ", %hbfsim_cw_stall;\n" : std::string{})
        << "$L__hbfsim_fl_" << n << ":\n"
        << "    sub.u64 " << v << ", " << v << ", " << t << ";\n"
        << "    add.u64 " << z << ", " << s << ", " << v << ";\n"
        << "    shl.b64 " << z << ", " << z << ", " << ff::kBusTimeShift << ";\n"
        << "    sub.u64 " << s << ", " << s << ", " << t << ";\n"
        << "    and.b64 " << y << ", " << entry << ", 1099511627775;\n"
        << "    setp.le.and.u64 " << q << ", " << s << ", " << y << ", " << h << ";\n"
        << "    cvt.u32.u64 " << k << ", " << w << ";\n"
        << "    shr.u32 " << k << ", " << k << ", 24;\n"
        << "    cvt.u64.u32 " << y << ", " << k << ";\n"
        << "    and.b64 " << y << ", " << y << ", " << b << ";\n"
        << "    mad.lo.u64 " << y << ", " << y << ", 8, " << settle_area << ";\n"
        << "    add.u64 " << s << ", " << s << ", " << t << ";\n"
        << "    @" << h << " ld.global.u64 " << l << ", " << area(offsetof(ff::State, bus_transfer)) << ";\n"
        << "    @" << q << " red.relaxed.gpu.global.max.u64 [" << y << "+" << at + offsetof(ff::State, bus) << "], " << z << ";\n"
        << "    @" << q << " atom.relaxed.gpu.global.add.u64 " << y << ", [" << y << "+" << at + offsetof(ff::State, bus) << "], " << l << ";\n"
        << "    @" << q << " max.u64 " << z << ", " << z << ", " << y << ";\n"
        << "    @" << h << " add.u64 " << z << ", " << z << ", " << l << ";\n"
        << "    @" << h << " add.u64 " << z << ", " << z << ", " << (1U << ff::kBusTimeShift) - 1 << ";\n"
        << "    @" << h << " shr.u64 " << s << ", " << z << ", " << ff::kBusTimeShift << ";\n"
        << "    @" << h << " sub.u64 " << s << ", " << s << ", " << v << ";\n"
        << "    @" << h << " red.relaxed.gpu.global.max.u64 [" << x << "+" << at + offsetof(ff::State, tail) << "], " << s << ";\n"
        << "    sub.u64 " << s << ", " << s << ", " << t << ";\n"
        // what is left of a read issued early
        << "    mov.b64 " << z << ", 0;\n"
        << "    @" << g << " ld.global.u64 " << z << ", " << area(offsetof(ff::State, lead_ns)) << ";\n"
        << "    setp.gt.u64 " << q << ", " << s << ", " << z << ";\n"
        << "    sub.u64 " << s << ", " << s << ", " << z << ";\n"
        << "    selp.b64 " << s << ", " << s << ", 1, " << q << ";\n"
        << "    min.u64 " << s << ", " << s << ", 1099511627775;\n"
        << "    @" << g << " or.b64 " << entry << ", " << s << ", 1099511627776;\n";
    return out.str();
}

// After the fold: store the claim time and the page's ready time. need: the
// register that holds the claim's own need after the fold (ns after
// %hbfsim_cw_t0), or empty (the ready time is then the entry's service only).
std::string flash_trace(const std::string& claimed, const std::string& entry,
                        const std::string& page, const std::string& n, const std::string& need,
                        bool slack)
{
    namespace ff = hbfsim::fast_flash;
    constexpr auto at = offsetof(hbfsim::fast_settle::Area, flash);
    const auto r = [&](const char* name) { return "%hbfsim_fl_" + std::string{name} + "_" + n; };
    const auto t = r("c"), w = r("w"), x = r("x"), y = r("y"), h = r("h");
    std::ostringstream out;
    if (slack) out << "    add.u64 " << t << ", " << t << ", %hbfsim_cw_stall;\n";
    out << "    and.b64 " << x << ", " << w << ", " << ff::kFlagTrace << ";\n"
        << "    setp.ne.and.u64 " << h << ", " << x << ", 0, " << claimed << ";\n"
        << "    @" << h << " ld.global.u64 " << x << ", [%hbfsim_sl_area+" << at + offsetof(ff::State, trace) << "];\n"
        << "    @" << h << " mad.lo.u64 " << x << ", " << page << ", 16, " << x << ";\n";
    if (need.empty()) {
        out << "    and.b64 " << y << ", " << entry << ", 1099511627775;\n"
            << "    add.u64 " << y << ", " << y << ", " << t << ";\n";
    } else {
        out << "    add.u64 " << y << ", " << need << ", %hbfsim_cw_t0;\n";
    }
    out << "    @" << h << " st.global.u64 [" << x << "], " << t << ";\n"
        << "    @" << h << " st.global.u64 [" << x << "+8], " << y << ";\n";
    return out.str();
}

namespace wait {

std::string flash_ready(const std::string& page, const std::string& start, const std::string& claimed,
                        const std::string& n)
{
    namespace ff = hbfsim::fast_flash;
    const auto field = [](std::size_t offset) { return "[%hwx_a+" + text(offsetof(fs::Area, flash) + offset) + "]"; };
    return "{\n.reg .b64 %hwx_fe, %hwx_fp, %hwx_fx;\n.reg .pred %hwx_fq;\n"
           "cvt.u64.u32 %hwx_fe, %hwx_svc;\n"
           "shl.b64 %hwx_fe, %hwx_fe, " + text(fs::kReadyUnitShift) + ";\n"
           "cvt.u64.u32 %hwx_fp, " + page + ";\n" +
           flash_claim(claimed, "%hwx_fe", "%hwx_fp", n, false, start, "%hwx_a") +
           "and.b64 %hwx_fe, %hwx_fe, " + text(hbfsim::fast_latency::kLatencyMask) + ";\n"
           "add.s64 %hwx_fe, %hwx_fe, " + start + ";\n"
           // Never before the page's slot in the pool's queue, if there is one.
           "shr.u64 %hwx_x, " + start + ", " + text(fs::kReadyUnitShift) + ";\n"
           "cvt.u32.u64 %hwx_u, %hwx_x;\n"
           "sub.u32 %hwx_w, %hwx_rk, %hwx_u;\n"
           "shl.b32 %hwx_w, %hwx_w, 1;\nshr.s32 %hwx_w, %hwx_w, 1;\n"
           "mul.wide.s32 %hwx_x, %hwx_w, " + text(1U << fs::kReadyUnitShift) + ";\n"
           "add.s64 %hwx_x, %hwx_x, " + start + ";\n" + view("u32", "%hwx_u", offsetof(fs::WaitView, turn)) +
           "setp.ne.u32 %hwx_fq, %hwx_u, 0;\n"
           "setp.gt.and.u64 %hwx_fq, %hwx_x, %hwx_fe, %hwx_fq;\n"
           "@%hwx_fq mov.b64 %hwx_fe, %hwx_x;\n"
           "and.b64 %hwx_x, %hbfsim_fl_w_" + n + ", " + text(ff::kFlagTrace) + ";\n"
           "setp.ne.and.u64 %hwx_fq, %hwx_x, 0, " + claimed + ";\n"
           "mov.b64 %hwx_fx, 0;\n"
           "@%hwx_fq ld.global.u64 %hwx_fx, " + field(offsetof(ff::State, trace)) + ";\n"
           "mad.lo.u64 %hwx_fx, %hwx_fp, 16, %hwx_fx;\n"
           "@%hwx_fq st.relaxed.gpu.global.u64 [%hwx_fx], " + start + ";\n"
           "@%hwx_fq st.relaxed.gpu.global.u64 [%hwx_fx+8], %hwx_fe;\n"
           "add.s64 %hwx_fe, %hwx_fe, " + text((1U << fs::kReadyUnitShift) - 1) + ";\n"
           "shr.u64 %hwx_fe, %hwx_fe, " + text(fs::kReadyUnitShift) + ";\n"
           "cvt.u32.u64 %hwx_rk, %hwx_fe;\n}\n";
}

}  // namespace wait
}  // namespace hbfsim::ptx
