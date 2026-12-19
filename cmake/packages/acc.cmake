# Package acc: accuracy options of the FAST fast path.
# L2 eviction priority of HBF reads (TransformRequest::l2_priority).
add_executable(ptx_l2_priority_test tests/cpu/ptx_l2_priority_test.cpp)
target_link_libraries(ptx_l2_priority_test PRIVATE hbfsim_core)
target_include_directories(ptx_l2_priority_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
add_test(NAME ptx_l2_priority COMMAND ptx_l2_priority_test)
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(ptx_l2_priority_test PRIVATE HBFSIM_TEST_DEVICE_HELPER_PTX=1)
endif()
set_tests_properties(ptx_l2_priority PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
# The same checks with the device the CUDA driver reports (sm_12x: copies
# not hinted whatever the module's .target).
if(HBFSIM_ENABLE_CUDA AND TARGET hbfsim_device_ptx)
    if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
        add_test(NAME ptx_l2_priority_device COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:ptx_l2_priority_test>" --device)
    else()
        add_test(NAME ptx_l2_priority_device COMMAND ptx_l2_priority_test --device)
    endif()
    set_tests_properties(ptx_l2_priority_device PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" LABELS "tier-fast;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
endif()
find_program(HBFSIM_ACC_PTXAS ptxas HINTS "${CUDAToolkit_BIN_DIR}" NO_CACHE)
if(HBFSIM_ACC_PTXAS AND HBFSIM_ENABLE_CUDA)
    target_compile_definitions(ptx_l2_priority_test PRIVATE "HBFSIM_TEST_PTXAS=\"${HBFSIM_ACC_PTXAS}\"")
endif()

# Re-fetch option, host side (include/hbfsim/fast_refetch.hpp).
add_executable(fast_refetch_test tests/cpu/fast_refetch_test.cpp)
target_include_directories(fast_refetch_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
target_compile_features(fast_refetch_test PRIVATE cxx_std_20)
add_test(NAME fast_refetch COMMAND fast_refetch_test)
set_tests_properties(fast_refetch PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
# Pool bandwidth by request size (profile key bandwidth_by_request_bytes).
add_executable(request_bandwidth_test tests/cpu/request_bandwidth_test.cpp)
target_link_libraries(request_bandwidth_test PRIVATE hbfsim_core)
target_include_directories(request_bandwidth_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
target_compile_features(request_bandwidth_test PRIVATE cxx_std_20)
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(request_bandwidth_test PRIVATE HBFSIM_TEST_DEVICE_HELPER_PTX=1)
endif()
add_test(NAME request_bandwidth COMMAND request_bandwidth_test)
set_tests_properties(request_bandwidth PROPERTIES LABELS "tier-fast")