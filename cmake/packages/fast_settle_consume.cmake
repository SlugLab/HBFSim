
# FAST settle with the consume-point wait (HBFSIM_FAST_CONSUME=1): emission
# test (wait placement at wait_group / first use, never at issue) and an
# assembly check of the output with the toolkit ptxas.
add_executable(ptx_consume_transform_test tests/cpu/ptx_consume_transform_test.cpp)
target_link_libraries(ptx_consume_transform_test PRIVATE hbfsim_core)
target_include_directories(ptx_consume_transform_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf")
add_test(NAME ptx_consume_transform COMMAND ptx_consume_transform_test)
set_tests_properties(ptx_consume_transform PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(ptx_consume_transform_test PRIVATE HBFSIM_TEST_DEVICE_HELPER_PTX=1)
endif()
if(HBFSIM_SETTLE_PTXAS)
    target_compile_definitions(ptx_consume_transform_test PRIVATE
        "HBFSIM_TEST_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
endif()

# The default in-kernel wait (TransformRequest::fast_wait): emission and
# assembly check.
add_executable(ptx_wait_transform_test tests/cpu/ptx_wait_transform_test.cpp)
target_link_libraries(ptx_wait_transform_test PRIVATE hbfsim_core)
target_include_directories(ptx_wait_transform_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf")
add_test(NAME ptx_wait_transform COMMAND ptx_wait_transform_test)
set_tests_properties(ptx_wait_transform PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(ptx_wait_transform_test PRIVATE HBFSIM_TEST_DEVICE_HELPER_PTX=1)
endif()
if(HBFSIM_SETTLE_PTXAS)
    target_compile_definitions(ptx_wait_transform_test PRIVATE
        "HBFSIM_TEST_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
endif()

# Device functions with global loads move into the kernel before the claims.
add_executable(ptx_inline_test tests/cpu/ptx_inline_test.cpp)
target_link_libraries(ptx_inline_test PRIVATE hbfsim_core)
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(ptx_inline_test PRIVATE HBFSIM_TEST_DEVICE_HELPER_PTX=1)
endif()
target_include_directories(ptx_inline_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf")
add_test(NAME ptx_inline COMMAND ptx_inline_test)
set_tests_properties(ptx_inline PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
if(HBFSIM_SETTLE_PTXAS)
    target_compile_definitions(ptx_inline_test PRIVATE "HBFSIM_TEST_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
endif()

# GPU check of the consume-point wait (needs a GPU; tier-fast;gpu, exit 77
# without a device). Shares the settle fixture (tests/gpu/settle_live_fixture.hpp).
if(HBFSIM_ENABLE_CUDA AND BUILD_TESTING)
    set(HBFSIM_CONSUME_LIVE_PTX_FILE "${CMAKE_BINARY_DIR}/tests/gpu/consume_live_kernels.ptx")
    add_custom_command(
        OUTPUT "${HBFSIM_CONSUME_LIVE_PTX_FILE}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/tests/gpu"
        COMMAND
            "${CUDAToolkit_NVCC_EXECUTABLE}" --ptx -O3
            "--gpu-architecture=compute_${HBFSIM_CUDA_ARCHITECTURE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/consume_live_kernels.cu"
            -o "${HBFSIM_CONSUME_LIVE_PTX_FILE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/consume_live_kernels.cu"
        VERBATIM)
    add_custom_target(consume_live_ptx DEPENDS "${HBFSIM_CONSUME_LIVE_PTX_FILE}")
    add_executable(consume_live_test tests/gpu/consume_live_test.cpp)
    target_link_libraries(consume_live_test PRIVATE hbfsim_core CUDA::cuda_driver)
    target_include_directories(consume_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(consume_live_test PRIVATE cxx_std_20)
    target_compile_definitions(consume_live_test PRIVATE
        "HBFSIM_CONSUME_LIVE_PTX=\"${HBFSIM_CONSUME_LIVE_PTX_FILE}\"")
    set_target_properties(consume_live_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    add_dependencies(consume_live_test consume_live_ptx)
    if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
        add_test(NAME consume_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:consume_live_test>")
    else()
        add_test(NAME consume_live COMMAND consume_live_test)
    endif()
    if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
        add_test(NAME consume_live_slack COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:consume_live_test>" --slack)
        add_test(NAME wait_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:consume_live_test>" --ready)
        add_test(NAME wait_live_together COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:consume_live_test>" --ready)
    else()
        add_test(NAME consume_live_slack COMMAND consume_live_test --slack)
        add_test(NAME wait_live COMMAND consume_live_test --ready)
        add_test(NAME wait_live_together COMMAND consume_live_test --ready)
    endif()
    set_tests_properties(wait_live_together PROPERTIES ENVIRONMENT "HBFSIM_FAST_LOAD_WAIT=together")
    set_tests_properties(consume_live consume_live_slack wait_live wait_live_together PROPERTIES
        LABELS "tier-fast;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
endif()
