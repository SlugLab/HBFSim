# CPU tests of the patched bpftime agent code (patches/bpftime): each prepares
# the patched source and compiles the actual function bodies against synthetic
# stand-ins. No CUDA, no GPU; needs a C++20 compiler (and OpenSSL headers for
# the native-binding test).
if(BUILD_TESTING AND HBFSIM_PYTHON3_EXECUTABLE)
    add_test(
        NAME bpftime_native_binding_caches
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_bpftime_native_binding_caches.py"
            --bpftime "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime"
            --prepare "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PreparePatchedBpftime.cmake"
            --patch-dir "${CMAKE_CURRENT_SOURCE_DIR}/patches/bpftime"
            --cxx "${CMAKE_CXX_COMPILER}"
    )
    add_test(
        NAME bpftime_module_cache
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_bpftime_module_cache.py"
            --bpftime "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime"
            --prepare "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PreparePatchedBpftime.cmake"
            --patch-dir "${CMAKE_CURRENT_SOURCE_DIR}/patches/bpftime"
            --cxx "${CMAKE_CXX_COMPILER}"
    )
endif()
