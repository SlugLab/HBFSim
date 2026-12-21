# Zero-injected wait control and on-device wait counters.
add_executable(wait_mode_context_test tests/cpu/wait_mode_context_test.cpp)
target_link_libraries(wait_mode_context_test PRIVATE hbfsim_core)
add_dependencies(wait_mode_context_test hbfsimd)
if(NOT HBFSIM_ENABLE_MQSIM)
    # hbfsimd has no MQSim engine and must not advertise capacity media.
    target_compile_definitions(wait_mode_context_test
        PRIVATE HBFSIM_TEST_MQSIM_DISABLED=1)
endif()
add_test(
    NAME wait_mode_context
    COMMAND wait_mode_context_test "$<TARGET_FILE:hbfsimd>"
            "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/nominal.json"
            "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/arch/a3.json"
)
set_tests_properties(
    wait_mode_context PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

if(TARGET fake_cuda_lookup AND TARGET hbfsim_launch_gate)
    add_executable(wait_stats_layout_test tests/cpu/wait_stats_layout_test.cpp)
    target_link_libraries(wait_stats_layout_test
        PRIVATE hbfsim_core fake_cuda_lookup)
    if(NOT HBFSIM_ENABLE_CUDA)
        # Without the CUDA runtime, context creation refuses; the layout and
        # CPU-transport checks still run.
        target_compile_definitions(wait_stats_layout_test
            PRIVATE HBFSIM_TEST_CUDA_DISABLED=1)
    endif()
    add_dependencies(wait_stats_layout_test hbfsimd hbfsim_launch_gate)
    add_test(
        NAME wait_stats_layout
        COMMAND
            "${CMAKE_COMMAND}" -E env
            "LD_PRELOAD=$<TARGET_FILE:hbfsim_launch_gate>"
            "HBFSIM_DAEMON_PATH=$<TARGET_FILE:hbfsimd>"
            "$<TARGET_FILE:wait_stats_layout_test>"
            "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/nominal.json"
            "$<TARGET_FILE:hbfsimd>"
    )
endif()

# GPU check of the wait counters (wait_stats_synthetic). To run directly:
#   flock <lock> <build>/tests/gpu/wait_stats_live_test
if(HBFSIM_ENABLE_CUDA AND BUILD_TESTING)
    if(DEFINED HBFSIM_NVCC_HOST_COMPILER AND HBFSIM_NVCC_HOST_COMPILER)
        set(HBFSIM_WAIT_STATS_HOST_COMPILER "${HBFSIM_NVCC_HOST_COMPILER}")
    else()
        set(HBFSIM_WAIT_STATS_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
    endif()
    set(HBFSIM_WAIT_STATS_PTX "${CMAKE_BINARY_DIR}/tests/gpu/wait_stats_live.ptx")
    add_custom_command(
        OUTPUT "${HBFSIM_WAIT_STATS_PTX}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/tests/gpu"
        COMMAND
            "${CUDAToolkit_NVCC_EXECUTABLE}" --ptx --std=c++20 -O2
            "--gpu-architecture=compute_${HBFSIM_CUDA_ARCHITECTURE}"
            "--compiler-bindir=${HBFSIM_WAIT_STATS_HOST_COMPILER}"
            -DHBFSIM_LIVE_DEVICE_IMAGE=1
            "-DHBFSIM_ENABLE_TIMING_FUTURES=$<BOOL:${HBFSIM_ENABLE_TIMING_FUTURES}>"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/wait_stats_live_test.cu"
            -o "${HBFSIM_WAIT_STATS_PTX}"
            -MD -MF "${HBFSIM_WAIT_STATS_PTX}.d"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/wait_stats_live_test.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device/hbf_device.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device/hbf_device.cuh"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/hbfsim/control_flags.hpp"
        DEPFILE "${HBFSIM_WAIT_STATS_PTX}.d"
        VERBATIM
    )
    add_custom_target(wait_stats_live_ptx DEPENDS "${HBFSIM_WAIT_STATS_PTX}")
    add_executable(wait_stats_live_test tests/gpu/wait_stats_live_test.cu)
    target_include_directories(wait_stats_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_definitions(wait_stats_live_test PRIVATE
        "HBFSIM_WAIT_STATS_LIVE_PTX=\"${HBFSIM_WAIT_STATS_PTX}\"")
    target_link_libraries(wait_stats_live_test PRIVATE CUDA::cuda_driver)
    set_target_properties(wait_stats_live_test PROPERTIES
        CUDA_ARCHITECTURES
            "${HBFSIM_CUDA_ARCHITECTURE}-real;${HBFSIM_CUDA_ARCHITECTURE}-virtual"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    add_dependencies(wait_stats_live_test wait_stats_live_ptx)
endif()
