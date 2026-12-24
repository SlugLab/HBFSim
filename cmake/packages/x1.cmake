# Package x1: FAST settle for pools behind the HBM cache
# (include/hbfsim/fast_settle_cache.hpp).
add_executable(fast_settle_cache_test tests/cpu/fast_settle_cache_test.cpp)
target_include_directories(fast_settle_cache_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(fast_settle_cache_test PRIVATE cxx_std_20)
add_test(NAME fast_settle_cache COMMAND fast_settle_cache_test)

# Pages in HBM on the stacks of an interleaved pool (pool key native_traffic).
add_executable(native_traffic_test tests/cpu/native_traffic_test.cpp)
target_link_libraries(native_traffic_test PRIVATE hbfsim_core)
target_compile_features(native_traffic_test PRIVATE cxx_std_20)
add_test(NAME native_traffic COMMAND native_traffic_test WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

# The pass's cache claim (TransformRequest::fast_cache).
add_executable(ptx_settle_cache_transform_test tests/cpu/ptx_settle_cache_transform_test.cpp)
target_link_libraries(ptx_settle_cache_transform_test PRIVATE hbfsim_core)
target_include_directories(ptx_settle_cache_transform_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ptx_settle_cache_transform COMMAND ptx_settle_cache_transform_test)
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(ptx_settle_cache_transform_test PRIVATE HBFSIM_TEST_DEVICE_HELPER_PTX=1)
endif()
if(DEFINED HBFSIM_DEVICE_PTX AND HBFSIM_DEVICE_PTX)
    add_custom_command(OUTPUT "${HBFSIM_DEVICE_PTX}" APPEND
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/hbfsim/fast_settle_cache.hpp")
endif()

# GPU check (labels tier-fast;gpu; exit 77 without a device): uses the
# settle_live kernels and fixture.
if(HBFSIM_ENABLE_CUDA AND BUILD_TESTING AND TARGET settle_live_ptx)
    add_executable(settle_cache_live_test tests/gpu/settle_cache_live_test.cpp)
    target_link_libraries(settle_cache_live_test PRIVATE hbfsim_core CUDA::cuda_driver)
    target_include_directories(settle_cache_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(settle_cache_live_test PRIVATE cxx_std_20)
    target_compile_definitions(settle_cache_live_test PRIVATE
        "HBFSIM_SETTLE_LIVE_PTX=\"${HBFSIM_SETTLE_LIVE_PTX_FILE}\"")
    if(HBFSIM_SETTLE_PTXAS)
        target_compile_definitions(settle_cache_live_test PRIVATE
            "HBFSIM_SETTLE_LIVE_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
    endif()
    set_target_properties(settle_cache_live_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    add_dependencies(settle_cache_live_test settle_live_ptx)
    if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
        add_test(NAME settle_cache_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:settle_cache_live_test>")
        add_test(NAME wait_pools_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:settle_cache_live_test>" --wait)
    else()
        add_test(NAME settle_cache_live COMMAND settle_cache_live_test)
        add_test(NAME wait_pools_live COMMAND settle_cache_live_test --wait)
    endif()
    set_tests_properties(settle_cache_live wait_pools_live PROPERTIES
        LABELS "tier-fast;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
endif()

# Two cp.async copies in the same commit group, with banks enabled.
if(TARGET settle_cache_live_test AND HBFSIM_CUDA_ARCHITECTURE GREATER_EQUAL 80)
    add_executable(wait_bank_floor_live_test tests/gpu/wait_bank_floor_live_test.cpp)
    target_link_libraries(wait_bank_floor_live_test PRIVATE hbfsim_core CUDA::cuda_driver)
    target_include_directories(wait_bank_floor_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(wait_bank_floor_live_test PRIVATE cxx_std_20)
    target_compile_definitions(wait_bank_floor_live_test PRIVATE
        "HBFSIM_SETTLE_LIVE_PTX=\"${HBFSIM_SETTLE_LIVE_PTX_FILE}\"")
    if(HBFSIM_SETTLE_PTXAS)
        target_compile_definitions(wait_bank_floor_live_test PRIVATE
            "HBFSIM_SETTLE_LIVE_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
    endif()
    set_target_properties(wait_bank_floor_live_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    add_dependencies(wait_bank_floor_live_test settle_live_ptx)
    if(HBFSIM_GPU_LOCK)
        add_test(NAME wait_bank_floor_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:wait_bank_floor_live_test>")
    else()
        add_test(NAME wait_bank_floor_live COMMAND wait_bank_floor_live_test)
    endif()
    set_tests_properties(wait_bank_floor_live PROPERTIES
        LABELS "tier-fast;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 120)
endif()
