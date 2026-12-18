# Access-cost micro-benchmark (docs/perf/access-cost.md).
# Builds benchmarks/cuda/access_cost_bench, the PTX of its kernel, and the
# bpftime probe that attaches to that kernel; registers the CPU test of the
# driver script scripts/perf/run_access_cost.py.
if(TARGET hbf_microbench)
    add_executable(access_cost_bench benchmarks/cuda/access_cost_bench.cu)
    target_link_libraries(access_cost_bench PRIVATE
        hbfsim_core CUDA::cudart CUDA::cuda_driver ${CMAKE_DL_LIBS})
    target_include_directories(access_cost_bench PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/cuda")
    set_target_properties(access_cost_bench PROPERTIES
        CUDA_ARCHITECTURES "${HBFSIM_CUDA_ARCHITECTURE}-virtual"
        CUDA_RUNTIME_LIBRARY Shared
        ENABLE_EXPORTS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/benchmarks/cuda")
    set(HBFSIM_ACCESS_COST_PTX "${CMAKE_BINARY_DIR}/benchmarks/cuda/access_cost_kernels.ptx")
    add_custom_command(
        OUTPUT "${HBFSIM_ACCESS_COST_PTX}"
        COMMAND
            "${CMAKE_CUDA_COMPILER}" --ptx --std=c++20 -O3
            "--gpu-architecture=compute_${HBFSIM_CUDA_ARCHITECTURE}"
            "--compiler-bindir=${HBFSIM_NVCC_HOST_COMPILER}"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/cuda"
            "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/cuda/access_cost_kernels.cu"
            -o "${HBFSIM_ACCESS_COST_PTX}"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/cuda/access_cost_kernels.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/cuda/access_cost_shape.hpp"
        VERBATIM)
    add_custom_target(access_cost_ptx DEPENDS "${HBFSIM_ACCESS_COST_PTX}")
    add_dependencies(access_cost_bench access_cost_ptx)
    target_compile_definitions(access_cost_bench PRIVATE
        "HBFSIM_ACCESS_COST_PTX_PATH=\"${HBFSIM_ACCESS_COST_PTX}\"")
endif()

if(TARGET hbfsim_microbench_probe)
    set(HBFSIM_ACCESS_COST_PROBE "${CMAKE_BINARY_DIR}/access_cost_probe.bpf.o")
    add_custom_command(
        OUTPUT "${HBFSIM_ACCESS_COST_PROBE}"
        COMMAND
            "${HBFSIM_CLANG_EXECUTABLE}" -target bpf -O2 -g -c
            "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/cuda/access_cost_probe.bpf.c"
            -o "${HBFSIM_ACCESS_COST_PROBE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/cuda/access_cost_probe.bpf.c"
        VERBATIM)
    add_custom_target(access_cost_probe ALL DEPENDS "${HBFSIM_ACCESS_COST_PROBE}")
endif()

if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME access_cost_runner
            COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/perf/test_run_access_cost.py"
                CaseMetricsTest ThresholdTest FloorProfileTest BaselineSampleTest
                ZeroInjectedModeTest ProcessPerCaseTest)
        set_tests_properties(access_cost_runner PROPERTIES TIMEOUT 60)
        # M1 thresholds of the device-helper fix on the recorded run of the
        # fixed helper against integration/main 98fa924 (docs/perf).
        add_test(NAME access_cost_m1_gate
            COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/perf/test_run_access_cost.py"
                RecordedSampleGate)
        set_tests_properties(access_cost_m1_gate PROPERTIES TIMEOUT 60)
    endif()
endif()