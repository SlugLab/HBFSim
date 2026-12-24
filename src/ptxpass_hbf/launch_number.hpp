#pragma once

// PTX for the number of the running launch (include/hbfsim/graph_launches.hpp).

#include <hbfsim/graph_launches.hpp>

#include <string>

namespace hbfsim::ptx {

// target (a 64-bit register) = the number. A launch by the application compares
// its %gridid with a word of constant memory and is done. A kernel of a replayed
// graph reads its entry with an ordinary load: the entry does not change while
// the graph runs, so the L1 cache serves all but the first warps of an SM.
inline std::string launch_number(const std::string& target)
{
    namespace gl = hbfsim::graph_launches;
    const std::string symbol = gl::kViewSymbol;
    return "    mov.u64 " + target + ", %gridid;\n"
           "    {\n"
           "    .reg .b64 %hgl_a, %hgl_e;\n"
           "    .reg .b32 %hgl_i, %hgl_n, %hgl_g;\n"
           "    .reg .pred %hgl_p;\n"
           "    ld.const.u64 %hgl_e, [" + symbol + "+" + std::to_string(offsetof(gl::View, last)) + "];\n"
           "    setp.le.u64 %hgl_p, " + target + ", %hgl_e;\n"
           "    ld.const.u64 %hgl_a, [" + symbol + "+" + std::to_string(offsetof(gl::View, entries)) + "];\n"
           "    cvt.u32.u64 %hgl_g, " + target + ";\n"
           "    and.b32 %hgl_i, %hgl_g, " + std::to_string(gl::kEntries - 1) + ";\n"
           "    mad.wide.u32 %hgl_a, %hgl_i, 8, %hgl_a;\n"
           "    mov.b64 %hgl_e, 0;\n"
           "    @%hgl_p ld.global.u64 %hgl_e, [%hgl_a];\n"
           "    mov.b64 {%hgl_i, %hgl_n}, %hgl_e;\n"
           "    setp.eq.and.u32 %hgl_p, %hgl_i, %hgl_g, %hgl_p;\n"
           "    @%hgl_p cvt.u64.u32 " + target + ", %hgl_n;\n"
           "    }\n";
}

}  // namespace hbfsim::ptx
