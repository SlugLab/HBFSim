# Host entry hbfsim_prefetch_async: the launch gate enqueues a one-warp
# variant of the device prefetch helper on the caller's
# stream (include/hbfsim/prefetch.h).
if(TARGET hbfsim_launch_gate)
    target_sources(hbfsim_launch_gate PRIVATE src/cuda_runtime/prefetch_entry.cpp)
    target_include_directories(hbfsim_launch_gate
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
endif()

# The kernel module is compiled to PTX and embedded in the gate whenever the
# device helper PTX is built (same compiler, architecture and flags).
if(TARGET hbfsim_device_ptx AND TARGET hbfsim_launch_gate)
    set(HBFSIM_PREFETCH_PTX "${CMAKE_BINARY_DIR}/generated/hbf_prefetch.ptx")
    set(HBFSIM_PREFETCH_PTX_HEADER "${CMAKE_BINARY_DIR}/generated/hbf_prefetch_ptx.hpp")
    add_custom_command(
        OUTPUT "${HBFSIM_PREFETCH_PTX}" "${HBFSIM_PREFETCH_PTX_HEADER}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/generated"
        COMMAND
            "${CUDAToolkit_NVCC_EXECUTABLE}" ${HBFSIM_DEVICE_NVCC_FLAGS}
            --ptx --std=c++20
            "--gpu-architecture=compute_${HBFSIM_CUDA_ARCHITECTURE}"
            "--compiler-bindir=${HBFSIM_NVCC_HOST_COMPILER}"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DHBFSIM_ENABLE_TIMING_FUTURES=$<BOOL:${HBFSIM_ENABLE_TIMING_FUTURES}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device/prefetch_kernel.cu"
            -o "${HBFSIM_PREFETCH_PTX}"
            -MD -MF "${HBFSIM_PREFETCH_PTX}.d"
        COMMAND
            "${CMAKE_COMMAND}" "-DINPUT=${HBFSIM_PREFETCH_PTX}"
            "-DOUTPUT=${HBFSIM_PREFETCH_PTX_HEADER}" "-DNAMESPACE=hbfsim::prefetch"
            "-DNAME=kPrefetchKernelPtx" -P
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedPtxText.cmake"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device/prefetch_kernel.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device/hbf_device.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device/hbf_device.cuh"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/hbfsim/control_flags.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/hbfsim/arch_pool.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/hbfsim/graph_launches.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/hbfsim/timing_future_abi.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedPtxText.cmake"
        DEPFILE "${HBFSIM_PREFETCH_PTX}.d"
        VERBATIM
    )
    add_custom_target(hbfsim_prefetch_ptx DEPENDS "${HBFSIM_PREFETCH_PTX_HEADER}")
    add_dependencies(hbfsim_launch_gate hbfsim_prefetch_ptx)
    target_include_directories(hbfsim_launch_gate PRIVATE "${CMAKE_BINARY_DIR}/generated")
    target_compile_definitions(hbfsim_launch_gate PRIVATE HBFSIM_HAVE_PREFETCH_PTX=1)
    if(BUILD_TESTING)
        # The embedded module assembles for the target and carries the kernel
        # and the two control globals that the binding flow writes.
        add_test(NAME prefetch_kernel_ptx
            COMMAND sh -c "${CUDAToolkit_NVCC_EXECUTABLE} --cubin -arch=sm_${HBFSIM_CUDA_ARCHITECTURE} -o /dev/null \"$1\" && grep -q '^.visible .entry __hbfsim_prefetch_kernel_v1' \"$1\" && grep -q '.u64 __hbfsim_control;' \"$1\" && grep -q '.u64 __hbfsim_control_generation;' \"$1\""
                    prefetch_kernel_ptx "${HBFSIM_PREFETCH_PTX}")
    endif()
endif()

if(TARGET fake_cuda_lookup AND TARGET hbfsim_launch_gate)
    add_executable(prefetch_entry_test tests/integration/prefetch_entry_test.cpp)
    target_include_directories(prefetch_entry_test
        PRIVATE "${CUDAToolkit_INCLUDE_DIRS}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(prefetch_entry_test
        PRIVATE fake_cuda_lookup ${CMAKE_DL_LIBS})
    target_compile_features(prefetch_entry_test PRIVATE cxx_std_20)
    add_dependencies(prefetch_entry_test hbfsim_launch_gate)
    if(NOT TARGET hbfsim_device_ptx)
        # No device PTX (for example HBFSIM_ENABLE_CUDA=OFF): the gate carries no
        # prefetch kernel, so an in-range call must report it unavailable.
        target_compile_definitions(prefetch_entry_test
            PRIVATE HBFSIM_TEST_PREFETCH_PTX_ABSENT=1)
    endif()
    add_test(NAME prefetch_entry
        COMMAND prefetch_entry_test
                "$<TARGET_FILE:hbfsim_launch_gate>"
                "${CMAKE_CURRENT_BINARY_DIR}/prefetch-entry")
    add_test(NAME prefetch_entry_export
        COMMAND sh -c "nm -D --defined-only \"$1\" | grep -qw hbfsim_prefetch_async"
                prefetch_entry_export "$<TARGET_FILE:hbfsim_launch_gate>")
endif()

# GPU check of the row prefetch kernel and its GPU time.
if(TARGET hbfsim_prefetch_ptx AND TARGET settle_live_ptx AND BUILD_TESTING)
    add_executable(prefetch_rows_live_test tests/gpu/prefetch_rows_live_test.cpp)
    target_link_libraries(prefetch_rows_live_test PRIVATE hbfsim_core CUDA::cuda_driver)
    target_include_directories(prefetch_rows_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(prefetch_rows_live_test PRIVATE cxx_std_20)
    target_compile_definitions(prefetch_rows_live_test PRIVATE
        "HBFSIM_SETTLE_LIVE_PTX=\"${HBFSIM_SETTLE_LIVE_PTX_FILE}\""
        "HBFSIM_PREFETCH_LIVE_PTX=\"${HBFSIM_PREFETCH_PTX}\"")
    set_target_properties(prefetch_rows_live_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    add_dependencies(prefetch_rows_live_test settle_live_ptx hbfsim_prefetch_ptx)
    if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
        add_test(NAME prefetch_rows_live
            COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:prefetch_rows_live_test>")
    else()
        add_test(NAME prefetch_rows_live COMMAND prefetch_rows_live_test)
    endif()
    set_tests_properties(prefetch_rows_live PROPERTIES
        LABELS gpu SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
endif()
