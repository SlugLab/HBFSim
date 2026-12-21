#pragma once

// FAST capacity emission (include/hbfsim/fast_capacity.hpp): the PTX the pass
// adds to a settle module built with TransformRequest::fast_capacity.

#include "ptx_memory_op.hpp"

#include <cstdint>
#include <string>

namespace hbfsim::ptx::capacity {

// Registers of the translation, declared once per settle entry right after
// the settle prologue (needs %hbfsim_sl_area). An area
// without capacity ranges (or an unbound module) leaves the hull empty:
// every address stays untranslated.
std::string prologue(std::uint64_t id);

// Release the reader once the last group of threads returns.
std::string retire(std::uint64_t id);

struct Translation {
    std::string code;     // emitted before the load (and its settle log)
    std::string address;  // register holding the address to load from
};

// Translation of one global load: inside the capacity hull, the frame address
// of the page (last page of this thread, else the page-table entry after
// recording the launch's touch, else __hbfsim_capacity_miss) plus the offset
// in the page; outside, the address unchanged.
Translation translate(const PtxMemoryOp& op, std::uint64_t id);

// Definition of __hbfsim_capacity_miss, inserted once into a module that
// calls it.
std::string miss_function();

// Inserts miss_function() after the module's .address_size line.
void insert_miss_function(std::string& ptx);

}  // namespace hbfsim::ptx::capacity
