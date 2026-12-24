#pragma once

// Inlining of the device functions through which a kernel reads global memory.
//
// The FAST claims keep the warp's state (last page, epoch, open waits) in
// registers of the entry, so a load in a .func cannot take part. Libraries
// built with link-time optimization leave such functions: cuVS keeps the
// distance computation of its graph search behind a call. The pass therefore
// moves the bodies of these functions to their call sites first.

#include <string>
#include <vector>

namespace hbfsim::ptx {

struct InlineResult {
    std::string ptx;                   // the module; unchanged if nothing was inlined
    std::size_t calls{0};              // call sites replaced
    std::vector<std::string> kept;     // functions with global loads that remain, with the reason
};

// Replaces every direct call, from an entry, to a function of the module that
// loads from global memory (itself or through another such function), and drops
// functions nobody refers to any more. A function with a local variable, a
// recursive one, or one whose parameters are not passed as whole registers of
// 16, 32 or 64 bits is left as it is and listed in kept.
InlineResult inline_loading_functions(const std::string& ptx);

}  // namespace hbfsim::ptx
