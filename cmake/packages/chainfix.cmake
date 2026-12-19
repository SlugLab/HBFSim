# Dependent-chain fixes of the FAST settle modules (package chainfix):
# GPU test of a latency-bound chain (cost per hop with no delay, modeled time
# on device and pinned host data) and the emission test of the ordinary-load
# claim (tests/cpu/ptx_chain_transform_test.cpp).
add_executable(ptx_chain_transform_test tests/cpu/ptx_chain_transform_test.cpp)
target_link_libraries(ptx_chain_transform_test PRIVATE hbfsim_core)
target_include_directories(ptx_chain_transform_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf")
add_test(NAME ptx_chain_transform COMMAND ptx_chain_transform_test)
set_tests_properties(ptx_chain_transform PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(ptx_chain_transform_test PRIVATE HBFSIM_TEST_DEVICE_HELPER_PTX=1)
endif()
if(HBFSIM_SETTLE_PTXAS)
    target_compile_definitions(ptx_chain_transform_test PRIVATE
        "HBFSIM_TEST_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
endif()

if(HBFSIM_ENABLE_CUDA AND BUILD_TESTING)
    set(HBFSIM_CHAIN_LIVE_PTX_FILE "${CMAKE_BINARY_DIR}/tests/gpu/chain_live_kernels.ptx")
    add_custom_command(
        OUTPUT "${HBFSIM_CHAIN_LIVE_PTX_FILE}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/tests/gpu"
        COMMAND
            "${CUDAToolkit_NVCC_EXECUTABLE}" --ptx -O3
            "--gpu-architecture=compute_${HBFSIM_CUDA_ARCHITECTURE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/chain_live_kernels.cu"
            -o "${HBFSIM_CHAIN_LIVE_PTX_FILE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/chain_live_kernels.cu"
        VERBATIM)
    add_custom_target(chain_live_ptx DEPENDS "${HBFSIM_CHAIN_LIVE_PTX_FILE}")
    add_executable(chain_live_test tests/gpu/chain_live_test.cpp)
    target_link_libraries(chain_live_test PRIVATE hbfsim_core CUDA::cuda_driver)
    target_include_directories(chain_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(chain_live_test PRIVATE cxx_std_20)
    target_compile_definitions(chain_live_test PRIVATE
        "HBFSIM_CHAIN_LIVE_PTX=\"${HBFSIM_CHAIN_LIVE_PTX_FILE}\"")
    if(HBFSIM_SETTLE_PTXAS)
        target_compile_definitions(chain_live_test PRIVATE
            "HBFSIM_SETTLE_LIVE_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
    endif()
    set_target_properties(chain_live_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    add_dependencies(chain_live_test chain_live_ptx)
    foreach(hbfsim_chain_mode wait slack settle)
        set(hbfsim_chain_name chain_live_${hbfsim_chain_mode})
        if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
            add_test(NAME ${hbfsim_chain_name} COMMAND flock "${HBFSIM_GPU_LOCK}"
                "$<TARGET_FILE:chain_live_test>" --mode ${hbfsim_chain_mode})
        else()
            add_test(NAME ${hbfsim_chain_name} COMMAND chain_live_test --mode ${hbfsim_chain_mode})
        endif()
        set_tests_properties(${hbfsim_chain_name} PROPERTIES
            LABELS "tier-fast;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
    endforeach()
endif()
