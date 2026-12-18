# SASS discovery and recovered-kernel binding in the bpftime agent
# (patches/bpftime/0006): CPU test of the logic in
# attach/nv_attach_impl/sass_recovered_binding.hpp with a fake driver.
# Needs a C++20 compiler and OpenSSL headers; no CUDA, no GPU.
if(BUILD_TESTING AND HBFSIM_PYTHON3_EXECUTABLE)
    add_test(
        NAME bpftime_sass_binding
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_sass_workflow.py"
            --bpftime "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime"
            --prepare "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PreparePatchedBpftime.cmake"
            --patch-dir "${CMAKE_CURRENT_SOURCE_DIR}/patches/bpftime"
            --cxx "${CMAKE_CXX_COMPILER}"
    )
endif()

# Live test of a cubin-only kernel (tests/gpu/sass_cubin_only_live_test.py):
# the host program, the kernel assembled by ptxas into a cubin (the module the
# program loads has no PTX) and the bpftime probe naming the kernel. GPU, run
# by hand under the GPU lock; not a ctest.
if(TARGET hbf_microbench)
    add_executable(sass_cubin_only_live_test tests/gpu/sass_cubin_only_live_test.cu)
    target_link_libraries(sass_cubin_only_live_test PRIVATE
        hbfsim_core CUDA::cudart CUDA::cuda_driver OpenSSL::Crypto)
    target_include_directories(sass_cubin_only_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    set_target_properties(sass_cubin_only_live_test PROPERTIES
        CUDA_ARCHITECTURES "${HBFSIM_CUDA_ARCHITECTURE}-virtual"
        CUDA_RUNTIME_LIBRARY Shared
        ENABLE_EXPORTS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    find_program(HBFSIM_SASS_LIVE_PTXAS ptxas HINTS "${CUDAToolkit_BIN_DIR}")
    set(HBFSIM_SASS_LIVE_CUBIN "${CMAKE_BINARY_DIR}/tests/gpu/sass_cubin_only_kernel.cubin")
    add_custom_command(
        OUTPUT "${HBFSIM_SASS_LIVE_CUBIN}"
        COMMAND "${HBFSIM_SASS_LIVE_PTXAS}" "-arch=sm_${HBFSIM_CUDA_ARCHITECTURE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/sass_cubin_only_kernel.ptx"
                -o "${HBFSIM_SASS_LIVE_CUBIN}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/sass_cubin_only_kernel.ptx"
        VERBATIM)
    add_custom_target(sass_cubin_only_kernel ALL DEPENDS "${HBFSIM_SASS_LIVE_CUBIN}")
    add_dependencies(sass_cubin_only_live_test sass_cubin_only_kernel)
    if(HBFSIM_CLANG_EXECUTABLE)
        set(HBFSIM_SASS_CUBIN_PROBE "${CMAKE_BINARY_DIR}/sass_cubin_probe.bpf.o")
        add_custom_command(
            OUTPUT "${HBFSIM_SASS_CUBIN_PROBE}"
            COMMAND "${HBFSIM_CLANG_EXECUTABLE}" -target bpf -O2 -g -c
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/sass_cubin_probe.bpf.c"
                    -o "${HBFSIM_SASS_CUBIN_PROBE}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/sass_cubin_probe.bpf.c"
            VERBATIM)
        add_custom_target(sass_cubin_probe ALL DEPENDS "${HBFSIM_SASS_CUBIN_PROBE}")
    endif()
endif()
