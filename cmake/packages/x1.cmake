# Package x1: FAST settle for pools behind the HBM cache
# (include/hbfsim/fast_settle_cache.hpp).
add_executable(fast_settle_cache_test tests/cpu/fast_settle_cache_test.cpp)
target_include_directories(fast_settle_cache_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(fast_settle_cache_test PRIVATE cxx_std_20)
add_test(NAME fast_settle_cache COMMAND fast_settle_cache_test)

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
    else()
        add_test(NAME settle_cache_live COMMAND settle_cache_live_test)
    endif()
    set_tests_properties(settle_cache_live PROPERTIES
        LABELS "tier-fast;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
endif()
