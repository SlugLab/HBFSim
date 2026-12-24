# FAST settle (log first touches, settle the delay at the launch boundary):
# CPU tests of the delay rule and the page-state plan.
# The pass reads each settle entry's native register count with this ptxas
# (overridable at run time with HBFSIM_PTXAS; "off" disables).
find_program(HBFSIM_SETTLE_PTXAS ptxas HINTS "${CUDAToolkit_BIN_DIR}" NO_CACHE)
if(HBFSIM_SETTLE_PTXAS)
    foreach(_settle_target ptxpass_hbf_plugin ptxpass_hbf_aggregate_plugin)
        if(TARGET ${_settle_target})
            target_compile_definitions(${_settle_target} PRIVATE
                "HBFSIM_DEFAULT_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
        endif()
    endforeach()
endif()
add_executable(fast_settle_test tests/cpu/fast_settle_test.cpp)
target_include_directories(fast_settle_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(fast_settle_test PRIVATE cxx_std_20)
add_test(NAME fast_settle COMMAND fast_settle_test)

add_executable(ptx_settle_transform_test tests/cpu/ptx_settle_transform_test.cpp)
target_link_libraries(ptx_settle_transform_test PRIVATE hbfsim_core)
target_include_directories(ptx_settle_transform_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf")
add_test(NAME ptx_settle_transform COMMAND ptx_settle_transform_test)
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(ptx_settle_transform_test PRIVATE HBFSIM_TEST_DEVICE_HELPER_PTX=1)
endif()

# GPU check of settle mode (needs a GPU; ctest label tier-fast;gpu, skipped
# with exit 77 when no device is visible). Kernels are compiled to PTX
# without the helper; the test runs the pass itself.
if(HBFSIM_ENABLE_CUDA AND BUILD_TESTING)
    set(HBFSIM_SETTLE_LIVE_PTX_FILE "${CMAKE_BINARY_DIR}/tests/gpu/settle_live_kernels.ptx")
    add_custom_command(
        OUTPUT "${HBFSIM_SETTLE_LIVE_PTX_FILE}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/tests/gpu"
        COMMAND
            "${CUDAToolkit_NVCC_EXECUTABLE}" --ptx -O3
            "--gpu-architecture=compute_${HBFSIM_CUDA_ARCHITECTURE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/settle_live_kernels.cu"
            -o "${HBFSIM_SETTLE_LIVE_PTX_FILE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/settle_live_kernels.cu"
        VERBATIM)
    add_custom_target(settle_live_ptx DEPENDS "${HBFSIM_SETTLE_LIVE_PTX_FILE}")
    add_executable(settle_live_test tests/gpu/settle_live_test.cpp)
    target_link_libraries(settle_live_test PRIVATE hbfsim_core CUDA::cuda_driver)
    target_include_directories(settle_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(settle_live_test PRIVATE cxx_std_20)
    target_compile_definitions(settle_live_test PRIVATE
        "HBFSIM_SETTLE_LIVE_PTX=\"${HBFSIM_SETTLE_LIVE_PTX_FILE}\"")
    if(HBFSIM_SETTLE_PTXAS)
        target_compile_definitions(settle_live_test PRIVATE
            "HBFSIM_SETTLE_LIVE_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
    endif()
    set_target_properties(settle_live_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    add_dependencies(settle_live_test settle_live_ptx)
    if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
        add_test(NAME settle_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:settle_live_test>")
    else()
        add_test(NAME settle_live COMMAND settle_live_test)
    endif()
    set_tests_properties(settle_live PROPERTIES
        LABELS "tier-fast;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
endif()
# The embedded device helper includes the settle and pool headers; rebuild it
# when they change (the rule in CMakeLists.txt lists only hbf_device.cu/.cuh).
if(DEFINED HBFSIM_DEVICE_PTX AND HBFSIM_DEVICE_PTX)
    add_custom_command(OUTPUT "${HBFSIM_DEVICE_PTX}" APPEND
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/hbfsim/fast_settle.hpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/include/hbfsim/fast_latency.hpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/include/hbfsim/arch_pool.hpp")
endif()
# Which FAST implementation a run gets (settle by default, helper on request
# or for a profile settle cannot model).
add_executable(fast_impl_choice_test tests/cpu/fast_impl_choice_test.cpp)
target_link_libraries(fast_impl_choice_test PRIVATE hbfsim_core)
target_compile_definitions(fast_impl_choice_test PRIVATE
    "HBFSIM_SOURCE_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\"")
add_test(NAME fast_impl_choice COMMAND fast_impl_choice_test)
# The pass's choice end to end through the plugin's process_input (needs the
# embedded device helper, i.e. a CUDA build).
if(TARGET hbfsim_device_ptx AND TARGET ptxpass_hbf_plugin)
    add_executable(fast_impl_plugin_test tests/cpu/fast_impl_plugin_test.cpp)
    target_link_libraries(fast_impl_plugin_test PRIVATE hbfsim_core ${CMAKE_DL_LIBS})
    target_include_directories(fast_impl_plugin_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
    add_dependencies(fast_impl_plugin_test ptxpass_hbf_plugin)
    add_test(NAME fast_impl_plugin
        COMMAND fast_impl_plugin_test "$<TARGET_FILE:ptxpass_hbf_plugin>" "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(fast_impl_plugin PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" LABELS "tier-fast")
endif()

if(HBFSIM_ENABLE_CUDA AND BUILD_TESTING)
    add_executable(shared_pool_live_test tests/gpu/shared_pool_live_test.cpp)
    target_link_libraries(shared_pool_live_test PRIVATE hbfsim_core CUDA::cuda_driver CUDA::cudart)
    target_include_directories(shared_pool_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf")
    target_compile_definitions(shared_pool_live_test PRIVATE
        "HBFSIM_SETTLE_LIVE_PTX=\"${HBFSIM_SETTLE_LIVE_PTX_FILE}\"")
    add_dependencies(shared_pool_live_test settle_live_ptx)
    if(HBFSIM_GPU_LOCK)
        add_test(NAME shared_pool_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:shared_pool_live_test>")
        add_test(NAME wait_shared_pool_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:shared_pool_live_test>" --wait)
        add_test(NAME shared_pool_ask_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:shared_pool_live_test>" --ask)
    else()
        add_test(NAME shared_pool_live COMMAND shared_pool_live_test)
        add_test(NAME wait_shared_pool_live COMMAND shared_pool_live_test --wait)
        add_test(NAME shared_pool_ask_live COMMAND shared_pool_live_test --ask)
    endif()
    set_tests_properties(shared_pool_live wait_shared_pool_live shared_pool_ask_live PROPERTIES LABELS "tier-fast;gpu"
        SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
endif()

add_executable(shared_pool_test tests/cpu/shared_pool_test.cpp)
target_compile_features(shared_pool_test PRIVATE cxx_std_20)
target_include_directories(shared_pool_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME shared_pool COMMAND shared_pool_test)
set_tests_properties(shared_pool PROPERTIES TIMEOUT 15)

add_executable(hbfsim_pool_broker src/cuda_runtime/shared_pool_broker.cpp)
target_compile_features(hbfsim_pool_broker PRIVATE cxx_std_20)
target_include_directories(hbfsim_pool_broker PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_executable(shared_pool_transport_test tests/cpu/shared_pool_transport_test.cpp)
target_compile_features(shared_pool_transport_test PRIVATE cxx_std_20)
target_include_directories(shared_pool_transport_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shared_pool_transport_test PRIVATE Threads::Threads)
add_test(NAME shared_pool_transport COMMAND shared_pool_transport_test)
set_tests_properties(shared_pool_transport PROPERTIES TIMEOUT 15)
