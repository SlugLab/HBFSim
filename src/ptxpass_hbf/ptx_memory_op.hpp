#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace hbfsim::ptx {

enum class AccessKind : std::uint32_t { Read = 0, Write = 1 };

struct PtxMemoryOp {
    std::string predicate;
    AccessKind kind;
    std::string opcode;
    std::string address_space;
    std::uint32_t bytes;
    std::string base_register;
    std::int64_t offset;
    std::string original_line;
    // Set only for the legacy 16-byte asynchronous copy
    // cp.async.cg.shared.global [dst], [src], 16, src_size: the src_size
    // operand (a register, 0 or 16). Empty for ordinary loads and stores.
    std::string source_size;
};

std::optional<PtxMemoryOp> parse_memory_op(std::string_view line);

}  // namespace hbfsim::ptx
