# The device-helper PTX outputs list every header they include as a
# dependency (tests/integration/test_device_ptx_dependencies.py).
if(BUILD_TESTING AND HBFSIM_ENABLE_CUDA AND HBFSIM_PYTHON3_EXECUTABLE
   AND CMAKE_GENERATOR MATCHES "Ninja")
    add_test(
        NAME device_ptx_dependencies
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_device_ptx_dependencies.py"
            "${CMAKE_MAKE_PROGRAM}" "${CMAKE_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(device_ptx_dependencies PROPERTIES
        LABELS tier-fast SKIP_RETURN_CODE 77)
endif()
