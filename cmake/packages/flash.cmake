# Flash effects of the FAST claims (include/hbfsim/fast_flash.hpp) and the
# detailed HBF geometry of the Comprehensive path.
add_executable(fast_flash_test tests/cpu/fast_flash_test.cpp)
target_link_libraries(fast_flash_test PRIVATE hbfsim_core)
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(fast_flash_test PRIVATE HBFSIM_TEST_DEVICE_HELPER_PTX=1)
endif()
target_include_directories(fast_flash_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf")
if(HBFSIM_SETTLE_PTXAS)
    target_compile_definitions(fast_flash_test PRIVATE "HBFSIM_TEST_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
endif()
add_test(NAME fast_flash COMMAND fast_flash_test)
set_tests_properties(fast_flash PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

add_executable(service_clock_test tests/cpu/service_clock_test.cpp)
target_compile_features(service_clock_test PRIVATE cxx_std_20)
add_test(NAME service_clock COMMAND service_clock_test)

if(HBFSIM_ENABLE_MQSIM)
    add_executable(flash_geometry_test tests/integration/flash_geometry_test.cpp)
    target_link_libraries(flash_geometry_test PRIVATE hbfsim_core)
    add_test(NAME flash_geometry COMMAND flash_geometry_test)
    set_tests_properties(flash_geometry PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 180)
    add_executable(request_size_test tests/integration/request_size_test.cpp)
    target_link_libraries(request_size_test PRIVATE hbfsim_core)
    add_test(NAME request_size COMMAND request_size_test)
    set_tests_properties(request_size PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 300)
    add_executable(mqsim_schedule_test tests/integration/mqsim_schedule_test.cpp)
    target_link_libraries(mqsim_schedule_test PRIVATE hbfsim_core)
    add_test(NAME mqsim_schedule COMMAND mqsim_schedule_test)
    set_tests_properties(mqsim_schedule PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 300)
    # Reads of a device slower than the host, in real time against the daemon.
    add_executable(live_clock_test tests/integration/live_clock_test.cpp)
    target_link_libraries(live_clock_test PRIVATE hbfsim_core)
    add_test(NAME live_clock COMMAND live_clock_test "$<TARGET_FILE:hbfsimd>")
    set_tests_properties(live_clock PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 120)
    # The page tables of a device are built where requests touch them. One stack
    # of 512 GiB, eight stacks, and the largest geometry of the service profiles.
    add_executable(mqsim_memory_test tests/integration/mqsim_memory_test.cpp)
    target_link_libraries(mqsim_memory_test PRIVATE hbfsim_core)
    add_test(NAME mqsim_memory COMMAND mqsim_memory_test
        configs/profiles/arch/a3-flash.json configs/profiles/arch/a4-interleaved.json
        configs/profiles/cd8p-vmem-p50.json)
    set_tests_properties(mqsim_memory PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 300)
endif()

if(HBFSIM_ENABLE_CUDA AND BUILD_TESTING)
    set(HBFSIM_FLASH_LIVE_PTX_FILE "${CMAKE_BINARY_DIR}/tests/gpu/flash_live_kernels.ptx")
    add_custom_command(
        OUTPUT "${HBFSIM_FLASH_LIVE_PTX_FILE}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/tests/gpu"
        COMMAND
            "${CUDAToolkit_NVCC_EXECUTABLE}" --ptx -O3
            "--gpu-architecture=compute_${HBFSIM_CUDA_ARCHITECTURE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/flash_live_kernels.cu"
            -o "${HBFSIM_FLASH_LIVE_PTX_FILE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/flash_live_kernels.cu"
        VERBATIM)
    add_custom_target(flash_live_ptx DEPENDS "${HBFSIM_FLASH_LIVE_PTX_FILE}")
    add_executable(flash_live_test tests/gpu/flash_live_test.cpp)
    target_link_libraries(flash_live_test PRIVATE hbfsim_core CUDA::cuda_driver)
    target_include_directories(flash_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf" "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu"
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(flash_live_test PRIVATE cxx_std_20)
    if(HBFSIM_SETTLE_PTXAS)
        target_compile_definitions(flash_live_test PRIVATE
            "HBFSIM_SETTLE_LIVE_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
    endif()
    target_compile_definitions(flash_live_test PRIVATE
        "HBFSIM_FLASH_LIVE_PTX=\"${HBFSIM_FLASH_LIVE_PTX_FILE}\"")
    set_target_properties(flash_live_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    add_dependencies(flash_live_test flash_live_ptx)
    if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
        add_test(NAME flash_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:flash_live_test>")
    else()
        add_test(NAME flash_live COMMAND flash_live_test)
    endif()
    set_tests_properties(flash_live PROPERTIES
        LABELS "tier-fast;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
endif()
