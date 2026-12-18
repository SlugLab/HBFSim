# A configure without CMAKE_BUILD_TYPE builds optimised with assertions on
# (top-level CMakeLists.txt).
if(BUILD_TESTING AND HBFSIM_PYTHON3_EXECUTABLE)
    add_test(
        NAME default_build_type
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_default_build_type.py"
            "${CMAKE_COMMAND}" "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()
