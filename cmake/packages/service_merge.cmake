# GPU check of HBFSIM_COMPREHENSIVE_MERGE=launch_page (needs a GPU and MQSim).
if(HBFSIM_ENABLE_CUDA AND HBFSIM_ENABLE_MQSIM AND BUILD_TESTING)
    set(merge_ptx "${CMAKE_BINARY_DIR}/tests/gpu/service_merge_live_kernels.ptx")
    set(merge_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/service_merge_live_kernels.cu")
    add_custom_command(
        OUTPUT "${merge_ptx}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/tests/gpu"
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" --ptx -O3
            "--gpu-architecture=compute_${HBFSIM_CUDA_ARCHITECTURE}" "${merge_source}" -o "${merge_ptx}"
        DEPENDS "${merge_source}"
        VERBATIM)
    add_custom_target(service_merge_live_ptx DEPENDS "${merge_ptx}")
    add_executable(service_merge_live_test tests/gpu/service_merge_live_test.cpp)
    target_link_libraries(service_merge_live_test PRIVATE hbfsim_core CUDA::cuda_driver)
    target_include_directories(service_merge_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf" "${CMAKE_CURRENT_SOURCE_DIR}/include")
    # The context looks the launch gate up in the process: the test provides it.
    set_target_properties(service_merge_live_test PROPERTIES
        ENABLE_EXPORTS ON RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    add_dependencies(service_merge_live_test service_merge_live_ptx hbfsimd)
    set(merge_lock)
    if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
        set(merge_lock flock "${HBFSIM_GPU_LOCK}")
    endif()
    add_test(NAME service_merge_live COMMAND ${merge_lock} "${CMAKE_COMMAND}" -E env
        HBFSIM_FAST_IMPL=helper "HBFSIM_DAEMON_PATH=$<TARGET_FILE:hbfsimd>"
        "$<TARGET_FILE:service_merge_live_test>" "${merge_ptx}"
        "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/arch/a3-single.json" "${CMAKE_BINARY_DIR}/service-merge-report")
    set_tests_properties(service_merge_live PROPERTIES
        LABELS "tier-fast;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
endif()
