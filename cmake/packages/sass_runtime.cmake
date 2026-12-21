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
# program loads has no PTX) and the bpftime probe naming the kernel. GPU tests below require a patched bpftime build.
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

set(HBFSIM_SASS_LIVE_BPFTIME_DIR "" CACHE PATH "Patched bpftime build for live SASS tests")
set(HBFSIM_SASS_VLLM_CUBIN "" CACHE FILEPATH "Recorded vLLM sm_120 cubin for the live SASS test")
if(BUILD_TESTING AND HBFSIM_SASS_LIVE_BPFTIME_DIR AND TARGET sass_cubin_probe AND HBFSIM_ENABLE_SASS_LIFTER)
    set(_sass_lock)
    if(HBFSIM_GPU_LOCK)
        set(_sass_lock flock "${HBFSIM_GPU_LOCK}")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sass/gpu_wide_rows.py")
        add_test(NAME sass_wide_rows_live COMMAND ${_sass_lock} "${CMAKE_COMMAND}" -E env
            "HBFSIM_SASS_LIFTER=${HBFSIM_SASS_LIFTER_EXECUTABLE}"
            "HBFSIM_PTXAS=${HBFSIM_SASS_LIVE_PTXAS}"
            "${HBFSIM_PYTHON3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/sass/gpu_wide_rows.py")
        set_tests_properties(sass_wide_rows_live PROPERTIES RUN_SERIAL TRUE LABELS "gpu;sass")
    endif()
    set(_sass_env "${CMAKE_COMMAND}" -E env
        "HBFSIM_BUILD_DIR=${CMAKE_BINARY_DIR}"
        "HBFSIM_DAEMON_PATH=${CMAKE_BINARY_DIR}/hbfsimd"
        "HBFSIM_BPFTIME_BUILD_DIR=${HBFSIM_SASS_LIVE_BPFTIME_DIR}"
        "PATH=${CUDAToolkit_BIN_DIR}:$ENV{PATH}"
        "${HBFSIM_PYTHON3_EXECUTABLE}" -B)
    add_test(NAME sass_cubin_only_live COMMAND ${_sass_lock} ${_sass_env}
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/sass_cubin_only_live_test.py"
        --build-dir "${CMAKE_BINARY_DIR}" --bpftime-build-dir "${HBFSIM_SASS_LIVE_BPFTIME_DIR}"
        --work "${CMAKE_BINARY_DIR}/tests/gpu/sass-cubin-live")
    set_tests_properties(sass_cubin_only_live PROPERTIES RUN_SERIAL TRUE LABELS "gpu;sass")
    add_test(NAME sass_cuda_library_live COMMAND ${_sass_lock} ${_sass_env}
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/sass_cubin_only_live_test.py"
        --build-dir "${CMAKE_BINARY_DIR}" --bpftime-build-dir "${HBFSIM_SASS_LIVE_BPFTIME_DIR}"
        --work "${CMAKE_BINARY_DIR}/tests/gpu/sass-library-live" --library)
    set_tests_properties(sass_cuda_library_live PROPERTIES RUN_SERIAL TRUE LABELS "gpu;sass")
    if(HBFSIM_SASS_VLLM_CUBIN)
        add_test(NAME sass_vllm_live COMMAND ${_sass_lock} ${_sass_env}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/test_sass_library_live.py"
            --clang "${HBFSIM_CLANG_EXECUTABLE}" --image "${HBFSIM_SASS_VLLM_CUBIN}"
            --work "${CMAKE_BINARY_DIR}/tests/gpu/sass-vllm-live")
        set_tests_properties(sass_vllm_live PROPERTIES RUN_SERIAL TRUE LABELS "gpu;sass")
    endif()
endif()
