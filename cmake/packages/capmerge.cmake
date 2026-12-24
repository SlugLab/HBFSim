# FAST capacity: capacity ranges (hbfsim_map_file) inside the FAST settle
# mode. The page table lives on the device, misses go through a host-mapped
# mailbox to the capacity page service, and the PTX pass emits the address
# translation only for modules built with HBFSIM_CAPACITY=1
# (include/hbfsim/fast_capacity.hpp, docs/reference/capacity-fast.md).
add_executable(fast_capacity_test tests/cpu/fast_capacity_test.cpp)
target_include_directories(fast_capacity_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(fast_capacity_test PRIVATE cxx_std_20)
add_test(NAME fast_capacity COMMAND fast_capacity_test)

add_executable(ptx_capacity_transform_test tests/cpu/ptx_capacity_transform_test.cpp)
target_link_libraries(ptx_capacity_transform_test PRIVATE hbfsim_core)
target_include_directories(ptx_capacity_transform_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf")
add_test(NAME ptx_capacity_transform COMMAND ptx_capacity_transform_test)
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(ptx_capacity_transform_test PRIVATE HBFSIM_TEST_DEVICE_HELPER_PTX=1)
endif()

target_sources(hbfsim_core PRIVATE src/ptxpass_hbf/capacity_emit.cpp
    src/cuda_runtime/capacity_fast.cpp)

# HbmCache eviction veto used by the capacity engine.
add_executable(hbm_cache_veto_test tests/cpu/hbm_cache_veto_test.cpp)
target_link_libraries(hbm_cache_veto_test PRIVATE hbfsim_core)
add_test(NAME hbm_cache_veto COMMAND hbm_cache_veto_test)

# GPU check (exit 77 without a device): capacity range read by a capacity
# module; hits stay on the GPU, misses and reclaims give native bytes.
if(HBFSIM_ENABLE_CUDA AND BUILD_TESTING)
    set(HBFSIM_CAPACITY_LIVE_PTX_FILE "${CMAKE_BINARY_DIR}/tests/gpu/capacity_fast_live_kernels.ptx")
    add_custom_command(
        OUTPUT "${HBFSIM_CAPACITY_LIVE_PTX_FILE}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/tests/gpu"
        COMMAND
            "${CUDAToolkit_NVCC_EXECUTABLE}" --ptx -O3
            "--gpu-architecture=compute_${HBFSIM_CUDA_ARCHITECTURE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/capacity_fast_live_kernels.cu"
            -o "${HBFSIM_CAPACITY_LIVE_PTX_FILE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/capacity_fast_live_kernels.cu"
        VERBATIM)
    add_custom_target(capacity_fast_live_ptx DEPENDS "${HBFSIM_CAPACITY_LIVE_PTX_FILE}")
    add_executable(capacity_fast_live_test tests/gpu/capacity_fast_live_test.cpp)
    target_link_libraries(capacity_fast_live_test PRIVATE hbfsim_core CUDA::cuda_driver CUDA::cudart)
    target_include_directories(capacity_fast_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu"
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(capacity_fast_live_test PRIVATE cxx_std_20)
    target_compile_definitions(capacity_fast_live_test PRIVATE
        "HBFSIM_CAPACITY_LIVE_PTX=\"${HBFSIM_CAPACITY_LIVE_PTX_FILE}\"")
    if(HBFSIM_SETTLE_PTXAS)
        target_compile_definitions(capacity_fast_live_test PRIVATE
            "HBFSIM_SETTLE_LIVE_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
    endif()
    set_target_properties(capacity_fast_live_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    add_dependencies(capacity_fast_live_test capacity_fast_live_ptx)
    if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
        add_test(NAME fast_capacity_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:capacity_fast_live_test>")
        add_test(NAME fast_capacity_wait_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:capacity_fast_live_test>" --wait)
    else()
        add_test(NAME fast_capacity_live COMMAND capacity_fast_live_test)
        add_test(NAME fast_capacity_wait_live COMMAND capacity_fast_live_test --wait)
    endif()
    set_tests_properties(fast_capacity_live fast_capacity_wait_live PROPERTIES
        LABELS "tier-fast;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
endif()
