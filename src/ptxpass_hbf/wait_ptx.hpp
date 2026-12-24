#pragma once

// Pieces of PTX that the parts of the in-kernel wait's emitter share
// (wait_emit.cpp, wait_pages_emit.cpp).

#include <hbfsim/fast_settle.hpp>

#include <cstddef>
#include <string>

namespace hbfsim::ptx::wait {

namespace fs = hbfsim::fast_settle;

template <class T> std::string text(T value) { return std::to_string(value); }

// Loads a field of the run's view (fast_settle::WaitView) from constant
// memory: no memory round trip, and a uniform register at most.
inline std::string view(const char* type, const std::string& target, std::size_t field)
{
    return "ld.const." + std::string(type) + " " + target + ", [__hbfsim_wait_view+" + text(field) + "];\n";
}

// target = the number of a part of a page in HBM (fast_settle::kNativePartShift); no page has the number.
inline std::string native_part(const std::string& target, const std::string& page, const std::string& part)
{
    return "shl.b32 " + target + ", " + page + ", 3;\nor.b32 " + target + ", " + target + ", " + part + ";\n"
           "or.b32 " + target + ", " + target + ", -2147483648;\n";
}

// Takes a turn of 'pages' pages in the pool's queue, for a request at %hwx_y
// (ns), in the word that the register word_of names. The warps of a grid use
// all words equally, so each stands for the whole queue. The first active lane takes the turn (%hwx_h); target: the
// queue's time before it. A pool without a bandwidth limit has no queue: the
// request's own time.
std::string turn(const std::string& pages, const std::string& target, const std::string& word_of,
                 std::size_t queue = offsetof(hbfsim::fast_settle::Area, wait_queue), const std::string& all = {});

// %hwx_r = end of that turn, in ready units. %hwx_y: turn()'s target.
std::string turn_end(const std::string& pages, const std::string& start);

// %hwx_svc = the time from the end of a page's turn to its ready time, in
// ready units: the pool's, or the page's own from the latency table.
std::string service(const std::string& page, const std::string& done);

// target = the later of target and other (0: no deadline).
std::string later(const std::string& target, const std::string& other);

// Labels of the parts that a zero-injected run leaves out of the claims of
// ordinary loads (wait_emit.hpp, "Zero-injected runs"); %hwx_zr: this is one.
inline std::string skip_if_zero(const std::string& to) { return "@%hwx_zr bra " + to + ";\n"; }

// target = the time in ready units (32 bits).
inline std::string clock(const std::string& target)
{
    return "{\n.reg .b64 %hwx_z;\nmov.u64 %hwx_z, %globaltimer;\n"
           "shr.u64 %hwx_z, %hwx_z, " + text(fs::kReadyUnitShift) + ";\ncvt.u32.u64 " + target + ", %hwx_z;\n}\n";
}

// target = the time once the registers that 'test' reads have their values. test sets %hwx_p, which should be false: its branch around the clock
// holds the warp back until the values are there. If it is true after all,
// target is 'otherwise'.
inline std::string clock_after(const std::string& target, const std::string& test, const std::string& otherwise,
                               const std::string& label)
{
    return "mov.b32 " + target + ", " + otherwise + ";\n" + test + "@%hwx_p bra $L__hbfsim_" + label + "_@n@;\n" +
           clock(target) + "$L__hbfsim_" + label + "_@n@:\n";
}

// %hwx_t0 (ns) = %hwx_now (ready units).
inline std::string issue_time()
{
    return "mov.u64 %hwx_x, %globaltimer;\n"
           "shr.u64 %hwx_y, %hwx_x, " + text(fs::kReadyUnitShift) + ";\n"
           "cvt.u32.u64 %hwx_u, %hwx_y;\n"
           "sub.u32 %hwx_u, %hwx_u, %hwx_now;\n"
           "mul.wide.u32 %hwx_y, %hwx_u, " + text(1U << fs::kReadyUnitShift) + ";\n"
           "sub.s64 %hwx_t0, %hwx_x, %hwx_y;\n";
}

// The time between the two is no exposed bookkeeping: 'since', the start of
// the exposed time, moves by it. result: a 32-bit register with the last value
// that the code between them computes.
inline std::string begin_hidden()
{
    return ".reg .b32 %hwx_ha, %hwx_hb;\n" + clock("%hwx_ha");
}
inline std::string end_hidden(const std::string& since, const std::string& result)
{
    return clock_after("%hwx_hb", "setp.eq.u32 %hwx_p, " + result + ", 0;\n", "%hwx_ha", "wzh") +
           "sub.u32 %hwx_hb, %hwx_hb, %hwx_ha;\n"
           "add.u32 " + since + ", " + since + ", %hwx_hb;\n";
}

}  // namespace hbfsim::ptx::wait
