if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT)
    message(FATAL_ERROR "EmbedDevicePtx.cmake requires INPUT and OUTPUT")
endif()

file(READ "${INPUT}" helper_ptx)
string(REGEX REPLACE "(^|\n)[ \t]*\\.(version|target|address_size)[^\n]*(\n|$)" "\\1" helper_ptx "${helper_ptx}")
set(delimiter "HBFDEV80F5898")
# The helper PTX is several hundred kilobytes.  Building the string_view from
# the array size keeps the compiler from counting the characters in a constant
# expression, which GCC stops at -fconstexpr-loop-limit (262144 by default).
file(WRITE "${OUTPUT}"
    "#pragma once\n#include <string_view>\nnamespace hbfsim::ptx {\n"
    "inline constexpr char kEmbeddedDevicePtxText[] = R\"${delimiter}("
    "${helper_ptx}"
    ")${delimiter}\";\n"
    "inline constexpr std::string_view kEmbeddedDevicePtx{\n"
    "    kEmbeddedDevicePtxText, sizeof(kEmbeddedDevicePtxText) - 1};\n"
    "}  // namespace hbfsim::ptx\n")
if(TMA)
    file(READ "${OUTPUT}" contents)
    string(REPLACE "kEmbeddedDevicePtx" "kEmbeddedTmaDevicePtx" contents "${contents}")
    file(WRITE "${OUTPUT}" "${contents}")
endif()
