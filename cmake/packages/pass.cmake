# Legacy 16-byte cp.async charged by the PTX pass.
add_executable(ptx_cp_async_charge_test tests/cpu/ptx_cp_async_charge_test.cpp)
target_link_libraries(ptx_cp_async_charge_test PRIVATE hbfsim_core)
target_include_directories(
    ptx_cp_async_charge_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
)
set(HBFSIM_PASS_TEST_PTXAS "")
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(
        ptx_cp_async_charge_test
        PRIVATE
            HBFSIM_TEST_DEVICE_HELPER_PTX=1
            "HBFSIM_TEST_DEVICE_PTX_ARCHITECTURE=${HBFSIM_CUDA_ARCHITECTURE}"
    )
    if(HBFSIM_PTXAS_EXECUTABLE)
        set(HBFSIM_PASS_TEST_PTXAS "${HBFSIM_PTXAS_EXECUTABLE}")
    endif()
endif()
add_test(
    NAME ptx_cp_async_charge
    COMMAND ptx_cp_async_charge_test "${HBFSIM_PASS_TEST_PTXAS}"
)
set_tests_properties(
    ptx_cp_async_charge PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)
