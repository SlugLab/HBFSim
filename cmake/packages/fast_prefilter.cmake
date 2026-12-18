# FAST-path pre-filter (R-C): an inline check before each rewritten access
# that skips the device helper when the per-launch charge filter has already
# decided the access's page in this launch.
add_executable(fast_prefilter_test tests/cpu/fast_prefilter_test.cpp)
target_include_directories(fast_prefilter_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(fast_prefilter_test PRIVATE cxx_std_20)
add_test(NAME fast_prefilter COMMAND fast_prefilter_test)
add_executable(ptx_prefilter_test tests/cpu/ptx_prefilter_test.cpp)
target_link_libraries(ptx_prefilter_test PRIVATE hbfsim_core)
target_include_directories(ptx_prefilter_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(HBFSIM_PREFILTER_TEST_PTXAS "")
if(TARGET hbfsim_device_ptx)
    target_compile_definitions(ptx_prefilter_test PRIVATE
        HBFSIM_TEST_DEVICE_HELPER_PTX=1
        "HBFSIM_TEST_DEVICE_PTX_ARCHITECTURE=${HBFSIM_CUDA_ARCHITECTURE}")
    if(HBFSIM_PTXAS_EXECUTABLE)
        set(HBFSIM_PREFILTER_TEST_PTXAS "${HBFSIM_PTXAS_EXECUTABLE}")
    endif()
endif()
add_test(NAME ptx_prefilter COMMAND ptx_prefilter_test "${HBFSIM_PREFILTER_TEST_PTXAS}")
set_tests_properties(ptx_prefilter PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")