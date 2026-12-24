# Per-launch host cost of the FAST path (package host): CPU regressions for
# the gate's runtime launch wrapper and the patched bpftime agent's launch path.
if(BUILD_TESTING AND HBFSIM_PYTHON3_EXECUTABLE AND TARGET hbfsim_launch_gate)
    add_test(
        NAME gate_runtime_launch_cost
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_gate_runtime_launch_cost.py"
            --gate "$<TARGET_FILE:hbfsim_launch_gate>"
    )
    add_test(
        NAME gate_recovered_launch
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_gate_recovered_launch.py"
            --gate "$<TARGET_FILE:hbfsim_launch_gate>"
    )
endif()

if(BUILD_TESTING AND HBFSIM_PYTHON3_EXECUTABLE)
    add_test(
        NAME bpftime_host_symbol_cache
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_bpftime_host_symbol_cache.py"
            --bpftime "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime"
            --prepare "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PreparePatchedBpftime.cmake"
            --patch-dir "${CMAKE_CURRENT_SOURCE_DIR}/patches/bpftime"
            --cxx "${CMAKE_CXX_COMPILER}"
    )
endif()

if(BUILD_TESTING AND HBFSIM_PYTHON3_EXECUTABLE)
    add_test(
        NAME bpftime_launch_routes
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_bpftime_launch_routes.py"
            --bpftime "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime"
            --prepare "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PreparePatchedBpftime.cmake"
            --patch-dir "${CMAKE_CURRENT_SOURCE_DIR}/patches/bpftime"
            --cxx "${CMAKE_CXX_COMPILER}"
    )
endif()

# Coverage record serializer: byte-identical to the nlohmann::json record.
add_executable(coverage_record_line_test tests/cpu/coverage_record_line_test.cpp)
target_link_libraries(coverage_record_line_test PRIVATE hbfsim_core)
target_include_directories(coverage_record_line_test
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
add_test(NAME coverage_record_line COMMAND coverage_record_line_test)

if(TARGET fake_cuda_lookup AND TARGET hbfsim_launch_gate)
    add_executable(gate_param_layout_cache_test
        tests/integration/gate_param_layout_cache_test.cpp)
    target_include_directories(gate_param_layout_cache_test
        PRIVATE "${CUDAToolkit_INCLUDE_DIRS}")
    target_link_libraries(gate_param_layout_cache_test
        PRIVATE fake_cuda_lookup ${CMAKE_DL_LIBS})
    add_dependencies(gate_param_layout_cache_test hbfsim_launch_gate)
    add_test(NAME gate_param_layout_cache
        COMMAND gate_param_layout_cache_test
                "$<TARGET_FILE:hbfsim_launch_gate>"
                "${CMAKE_CURRENT_BINARY_DIR}/gate-param-layout-cache" 1000)
endif()

# Host cost per launch (benchmarks/cuda/host_launch_bench.cu); a GPU tool,
# not a test.  The kernel lives in a shared library, as PyTorch's do.
if(HBFSIM_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    add_library(host_launch_bench_kernels SHARED benchmarks/cuda/host_launch_bench.cu)
    target_link_libraries(host_launch_bench_kernels PRIVATE CUDA::cudart)
    set_target_properties(host_launch_bench_kernels PROPERTIES
        CUDA_RUNTIME_LIBRARY Shared
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/benchmarks/cuda")
    add_executable(host_launch_bench benchmarks/cuda/host_launch_bench_main.cpp)
    target_link_libraries(host_launch_bench PRIVATE host_launch_bench_kernels)
    set_target_properties(host_launch_bench PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/benchmarks/cuda")
endif()
