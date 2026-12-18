# Embed a PTX module as a C++ string constant.
#   cmake -DINPUT=<ptx> -DOUTPUT=<header> -DNAMESPACE=<ns> -DNAME=<identifier> -P EmbedPtxText.cmake
# Unlike EmbedDevicePtx.cmake (helper text that the PTX pass splices into
# another module), the module is kept whole, including .version and .target.
if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT OR NOT DEFINED NAMESPACE OR
   NOT DEFINED NAME)
    message(FATAL_ERROR "EmbedPtxText.cmake requires INPUT, OUTPUT, NAMESPACE and NAME")
endif()
file(READ "${INPUT}" ptx_text)
set(delimiter "HBFPTX7C21")
file(WRITE "${OUTPUT}"
    "#pragma once\n#include <string_view>\nnamespace ${NAMESPACE} {\n"
    "inline constexpr char ${NAME}Text[] = R\"${delimiter}("
    "${ptx_text}"
    ")${delimiter}\";\n"
    "inline constexpr std::string_view ${NAME}{\n"
    "    ${NAME}Text, sizeof(${NAME}Text) - 1};\n"
    "}  // namespace ${NAMESPACE}\n")
