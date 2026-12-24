cmake_minimum_required(VERSION 3.25)

project(HBFSim VERSION 1.1.0 LANGUAGES CXX)

# Optimised by default: with an empty build type nothing is compiled with -O,
# and the launch gate, the vLLM extension and the PTX pass run on every kernel
# launch.  Assertions stay on in every configuration because the CPU tests
# check with assert(); no source under src/ or include/ uses assert().
get_property(hbfsim_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT CMAKE_BUILD_TYPE AND NOT hbfsim_multi_config)
    set(CMAKE_BUILD_TYPE Release CACHE STRING
        "Build type (Debug, Release, RelWithDebInfo, MinSizeRel); default Release" FORCE)
endif()
foreach(hbfsim_flags_config IN ITEMS RELEASE RELWITHDEBINFO MINSIZEREL)
    string(REPLACE "-DNDEBUG" "" CMAKE_CXX_FLAGS_${hbfsim_flags_config}
           "${CMAKE_CXX_FLAGS_${hbfsim_flags_config}}")
endforeach()

option(HBFSIM_ENABLE_CUDA "Build CUDA instrumentation and runtime components" ON)
option(HBFSIM_ENABLE_MQSIM "Build the MQSim-backed host service" ON)
# Correctness fixes, on by default.  Turn one off only to reproduce a number
# recorded before the fix; docs/build/cpu-build-and-tests.md lists what each
# one changes.
option(HBFSIM_FIX_MQSIM_GC_PROGRESS
       "Apply MQSim patches 0005 (first-read page bookkeeping) and 0006 (GC victim fallback) so writes to a nearly full plane complete"
       ON)
option(HBFSIM_FIX_CAPACITY_PROGRAM_CARRY
       "Keep the modeled NAND Program of a dirty eviction when the fill after it fails"
       ON)
# The two MQSim patches used to have separate options; neither is enough on
# its own, so they were merged into HBFSIM_FIX_MQSIM_GC_PROGRESS.
foreach(hbfsim_replaced_fix IN ITEMS HBFSIM_FIX_LAZY_READ_MATERIALIZATION
                                     HBFSIM_FIX_RGA_GC_PROGRESS_FALLBACK)
    if(DEFINED ${hbfsim_replaced_fix})
        message(WARNING "${hbfsim_replaced_fix} is ignored; use "
                        "HBFSIM_FIX_MQSIM_GC_PROGRESS (currently ${HBFSIM_FIX_MQSIM_GC_PROGRESS})")
        unset(${hbfsim_replaced_fix} CACHE)
    endif()
endforeach()
option(HBFSIM_GATE_TEST_HOOKS "Enable tested CUDA launch gate ABI hooks" OFF)
# launch_gate.cpp binds its wrappers to the libcudart.so.12 and libcudart.so.13
# symbol versions with .symver, so the gate links only with a version script
# that defines those nodes.  An empty value falls back to the one in cmake/.
set(HBFSIM_GATE_CUDART_VERSION_MAP "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cudart-versions.map"
    CACHE FILEPATH "CUDA runtime symbol version map for launch gate")
if(NOT HBFSIM_GATE_CUDART_VERSION_MAP)
    set_property(CACHE HBFSIM_GATE_CUDART_VERSION_MAP PROPERTY VALUE
                 "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cudart-versions.map")
endif()
option(HBFSIM_ENABLE_LLM_TESTS "Enable llama.cpp and vLLM integration tests" OFF)
option(HBFSIM_ENABLE_TIMING_FUTURES "Build explicitly selected scalar TIMING futures" OFF)
option(HBFSIM_ENABLE_EVAL_TOOLS "Build offline evaluation models and replay tools" OFF)
option(HBFSIM_BUILD_KNOWN_DELAY_BENCHMARK
       "Build explicit EQ1-A delay experiment" OFF)
option(HBFSIM_BUILD_C6_FUTURE_DELAY_DIAGNOSTIC
       "Build the bounded C6 future known-delay diagnostic" OFF)
if(HBFSIM_BUILD_C6_FUTURE_DELAY_DIAGNOSTIC AND
   NOT HBFSIM_ENABLE_TIMING_FUTURES)
    message(FATAL_ERROR
        "C6 future-delay diagnostic requires HBFSIM_ENABLE_TIMING_FUTURES=ON")
endif()

if(HBFSIM_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(
            CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING
            "Single CUDA architecture supported by the embedded HBFSim helper"
        )
    endif()
    if(NOT "${CMAKE_CUDA_ARCHITECTURES}" MATCHES "^[1-9][0-9]*$")
        message(
            FATAL_ERROR
            "HBFSim requires one numeric baseline CUDA architecture because "
            "the device helper PTX is embedded into instrumented modules; "
            "found '${CMAKE_CUDA_ARCHITECTURES}'"
        )
    endif()
    set(HBFSIM_CUDA_ARCHITECTURE "${CMAKE_CUDA_ARCHITECTURES}")
    if(HBFSIM_CUDA_ARCHITECTURE LESS 70)
        message(
            FATAL_ERROR
            "HBFSim requires compute capability 7.0 or newer for "
            "__match_any_sync, __nanosleep, and acquire/release system atomics; "
            "found sm_${HBFSIM_CUDA_ARCHITECTURE}"
        )
    endif()
    set(HBFSIM_CUDA_PTX_TARGET "sm_${HBFSIM_CUDA_ARCHITECTURE}")
    if(NOT HBFSIM_CUDA_ARCHITECTURE STREQUAL "120")
        message(
            WARNING
            "sm_${HBFSIM_CUDA_ARCHITECTURE} is a non-reference HBFSim target. "
            "A successful build does not establish live host/GPU control "
            "protocol validation on that platform."
        )
    endif()
endif()

include(CTest)
include(cmake/Dependencies.cmake)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

if(HBFSIM_ENABLE_EVAL_TOOLS OR HBFSIM_ENABLE_TIMING_FUTURES)
    add_library(hbfsim_eval_ptx STATIC src/ptxpass_hbf/ptx_ir.cpp
        src/ptxpass_hbf/ptx_async_op.cpp src/ptxpass_hbf/ptx_analysis.cpp)
    target_include_directories(hbfsim_eval_ptx PUBLIC src/ptxpass_hbf)
    target_compile_features(hbfsim_eval_ptx PUBLIC cxx_std_20)
    set_target_properties(hbfsim_eval_ptx PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
if(HBFSIM_ENABLE_TIMING_FUTURES)
    add_library(hbfsim_future_emitter STATIC src/ptxpass_hbf/future_transform.cpp)
    target_link_libraries(hbfsim_future_emitter PUBLIC hbfsim_eval_ptx)
    set_target_properties(hbfsim_future_emitter PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

add_library(
    hbfsim_core STATIC
    src/api.cpp
    src/cuda_runtime/context.cpp
    src/cuda_runtime/capacity_runtime.cpp
    src/cuda_runtime/coverage.cpp
    src/cuda_runtime/hbm_cache.cpp
    src/cuda_runtime/module_identity.cpp
    src/cuda_runtime/range_table.cpp
    src/cuda_runtime/timing_binding.cpp
    src/cuda_runtime/vmm.cpp
    src/hybrid/calibrator.cpp
    src/profile/profile.cpp
    src/host_service/request_dispatcher.cpp
    src/host_service/backing_store.cpp
    src/host_service/capacity_backing_router.cpp
    src/host_service/capacity_page_service.cpp
    src/host_service/capacity_worker.cpp
    src/protocol/page_directory.cpp
    src/ptxpass_hbf/ptx_memory_op.cpp
    src/ptxpass_hbf/transform.cpp
    src/ptxpass_hbf/flash_emit.cpp
    src/ptxpass_hbf/inline_calls.cpp
    src/ptxpass_hbf/wait_emit.cpp
    src/ptxpass_hbf/wait_pages_emit.cpp
    src/reporting/coverage_writer.cpp
    src/reporting/durable_append.cpp
)
target_include_directories(
    hbfsim_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
)

add_executable(hbfsimd src/host_service/main.cpp)
target_link_libraries(hbfsimd PRIVATE hbfsim_core)
target_include_directories(
    hbfsimd PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/host_service"
)
target_compile_features(hbfsim_core PUBLIC cxx_std_20)
if(HBFSIM_ENABLE_TIMING_FUTURES)
    target_compile_definitions(hbfsim_core PUBLIC HBFSIM_ENABLE_TIMING_FUTURES=1)
    target_link_libraries(hbfsim_core PUBLIC hbfsim_future_emitter)
endif()
target_link_libraries(hbfsim_core PUBLIC ${CMAKE_DL_LIBS} OpenSSL::Crypto)
set_target_properties(hbfsim_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(
    hbfsim_core
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party"
)

add_library(hbfsim SHARED src/cuda_runtime/shared_library.cpp)
target_link_libraries(
    hbfsim PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,hbfsim_core>"
)
set_target_properties(
    hbfsim PROPERTIES OUTPUT_NAME hbfsim VERSION 0.1.1 SOVERSION 0
)

add_executable(hbfsim_cpu_tests tests/cpu/build_smoke.cpp)
target_link_libraries(hbfsim_cpu_tests PRIVATE hbfsim_core)

add_test(NAME build_smoke COMMAND hbfsim_cpu_tests)

add_executable(hbfsim_profile_tests tests/cpu/profile_test.cpp)
target_link_libraries(hbfsim_profile_tests PRIVATE hbfsim_core)

add_test(NAME profile COMMAND hbfsim_profile_tests)
set_tests_properties(profile PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(hbfsim_calibrator_tests tests/cpu/calibrator_test.cpp)
target_link_libraries(hbfsim_calibrator_tests PRIVATE hbfsim_core)
add_test(NAME calibrator COMMAND hbfsim_calibrator_tests)

add_executable(hbfsim_protocol_tests tests/cpu/protocol_layout_test.cpp)
target_link_libraries(hbfsim_protocol_tests PRIVATE hbfsim_core)
add_test(NAME protocol COMMAND hbfsim_protocol_tests)

add_executable(hbfsim_page_directory_tests tests/cpu/page_directory_test.cpp)
target_link_libraries(hbfsim_page_directory_tests PRIVATE hbfsim_core)
add_test(NAME page_directory COMMAND hbfsim_page_directory_tests)

add_executable(hbfsim_range_table_tests tests/cpu/range_table_test.cpp)
target_link_libraries(hbfsim_range_table_tests PRIVATE hbfsim_core)
add_test(NAME range_table COMMAND hbfsim_range_table_tests)

add_executable(hbfsim_timing_binding_tests tests/cpu/timing_binding_test.cpp)
target_link_libraries(hbfsim_timing_binding_tests PRIVATE hbfsim_core)
add_test(NAME timing_binding COMMAND hbfsim_timing_binding_tests)

add_executable(
    hbfsim_device_helper_abi_tests tests/cpu/device_helper_abi_test.cpp
)
target_link_libraries(hbfsim_device_helper_abi_tests PRIVATE hbfsim_core)
add_test(NAME device_helper_abi COMMAND hbfsim_device_helper_abi_tests)

add_executable(hbfsim_backing_store_tests tests/cpu/backing_store_test.cpp)
target_link_libraries(hbfsim_backing_store_tests PRIVATE hbfsim_core)
add_test(NAME backing_store COMMAND hbfsim_backing_store_tests)

add_executable(
    hbfsim_capacity_backing_router_tests
    tests/cpu/capacity_backing_router_test.cpp
)
target_link_libraries(hbfsim_capacity_backing_router_tests PRIVATE hbfsim_core)
add_test(
    NAME capacity_backing_router COMMAND hbfsim_capacity_backing_router_tests
)

add_executable(hbfsim_hbm_cache_tests tests/cpu/hbm_cache_test.cpp)
target_link_libraries(hbfsim_hbm_cache_tests PRIVATE hbfsim_core)
add_test(NAME hbm_cache COMMAND hbfsim_hbm_cache_tests)

find_package(Threads REQUIRED)
add_executable(hbfsim_arch_pool_tests tests/cpu/arch_pool_test.cpp)
target_link_libraries(hbfsim_arch_pool_tests PRIVATE hbfsim_core Threads::Threads)
add_test(NAME arch_pool COMMAND hbfsim_arch_pool_tests)
set_tests_properties(arch_pool PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(launch_pages_test tests/cpu/launch_pages_test.cpp)
target_link_libraries(launch_pages_test PRIVATE hbfsim_core Threads::Threads)
add_test(NAME launch_pages COMMAND launch_pages_test)

add_executable(hbfsim_vmm_tests tests/cpu/vmm_test.cpp)
target_link_libraries(hbfsim_vmm_tests PRIVATE hbfsim_core)
add_test(NAME vmm COMMAND hbfsim_vmm_tests)

add_executable(
    hbfsim_capacity_page_service_tests
    tests/cpu/capacity_page_service_test.cpp
)
target_link_libraries(hbfsim_capacity_page_service_tests PRIVATE hbfsim_core)
target_link_options(
    hbfsim_capacity_page_service_tests PRIVATE "LINKER:--wrap=fdatasync"
)
add_test(
    NAME capacity_page_service COMMAND hbfsim_capacity_page_service_tests
)
add_executable(hbfsim_capacity_program_obligations_tests
    tests/cpu/capacity_program_obligations_test.cpp)
target_link_libraries(hbfsim_capacity_program_obligations_tests PRIVATE hbfsim_core)
add_test(NAME capacity_program_obligations COMMAND hbfsim_capacity_program_obligations_tests)
set_tests_properties(capacity_program_obligations PROPERTIES TIMEOUT 10)

add_executable(
    hbfsim_capacity_handoff_tests tests/cpu/capacity_handoff_test.cpp
)
target_link_libraries(hbfsim_capacity_handoff_tests PRIVATE hbfsim_core)
add_test(NAME capacity_handoff COMMAND hbfsim_capacity_handoff_tests)

add_executable(
    hbfsim_capacity_dispatch_tests tests/cpu/capacity_dispatch_test.cpp
)
target_link_libraries(hbfsim_capacity_dispatch_tests PRIVATE hbfsim_core)
add_test(NAME capacity_dispatch COMMAND hbfsim_capacity_dispatch_tests)

add_executable(
    hbfsim_capacity_worker_tests tests/cpu/capacity_worker_test.cpp
)
target_link_libraries(hbfsim_capacity_worker_tests PRIVATE hbfsim_core)
add_test(NAME capacity_worker COMMAND hbfsim_capacity_worker_tests)

add_executable(
    hbfsim_device_ordering_reference_tests
    tests/cpu/device_ordering_reference_test.cpp
)
target_link_libraries(
    hbfsim_device_ordering_reference_tests PRIVATE hbfsim_core
)
add_test(
    NAME device_ordering_reference
    COMMAND hbfsim_device_ordering_reference_tests
)

add_executable(context_lifecycle_test tests/cpu/context_lifecycle_test.cpp)
target_link_libraries(context_lifecycle_test PRIVATE hbfsim_core)
add_library(hbfsim_marker_preload SHARED tests/integration/marker_preload.cpp)
add_dependencies(context_lifecycle_test hbfsim_marker_preload hbfsimd)
if(NOT HBFSIM_ENABLE_CUDA)
    target_compile_definitions(
        context_lifecycle_test PRIVATE HBFSIM_TEST_CUDA_DISABLED=1
    )
endif()
add_test(
    NAME context_lifecycle
    COMMAND context_lifecycle_test "$<TARGET_FILE:hbfsimd>"
            "$<TARGET_FILE:hbfsim_marker_preload>"
)
set_tests_properties(
    context_lifecycle PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(daemon_protocol_test tests/integration/daemon_protocol_test.cpp)
target_link_libraries(daemon_protocol_test PRIVATE hbfsim_core)
add_test(
    NAME daemon_protocol
    COMMAND daemon_protocol_test "$<TARGET_FILE:hbfsimd>"
)
set_tests_properties(
    daemon_protocol PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(coverage_gate_test tests/cpu/coverage_gate_test.cpp)
target_link_libraries(coverage_gate_test PRIVATE hbfsim_core)
add_test(NAME coverage_gate COMMAND coverage_gate_test)

add_executable(durable_append_test tests/cpu/durable_append_test.cpp)
target_link_libraries(durable_append_test PRIVATE hbfsim_core)
target_link_options(
    durable_append_test PRIVATE
    "LINKER:--wrap=write,--wrap=fdatasync,--wrap=fsync"
)
add_test(NAME durable_append COMMAND durable_append_test)

add_executable(module_identity_test tests/cpu/module_identity_test.cpp)
target_link_libraries(module_identity_test PRIVATE hbfsim_core)
add_test(NAME module_identity COMMAND module_identity_test)

add_executable(ptx_transform_test tests/cpu/ptx_transform_test.cpp)
target_link_libraries(ptx_transform_test PRIVATE hbfsim_core)
target_include_directories(
    ptx_transform_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
)
add_test(NAME ptx_transform COMMAND ptx_transform_test)
set_tests_properties(
    ptx_transform PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(
    ptx_async_copy_coverage_test tests/cpu/ptx_async_copy_coverage_test.cpp
)
target_link_libraries(ptx_async_copy_coverage_test PRIVATE hbfsim_core)
target_include_directories(
    ptx_async_copy_coverage_test
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
)
add_test(NAME ptx_async_copy_coverage COMMAND ptx_async_copy_coverage_test)
set_tests_properties(
    ptx_async_copy_coverage
    PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(ptxpass_hbf src/ptxpass_hbf/main.cpp)
target_link_libraries(ptxpass_hbf PRIVATE hbfsim_core)
target_include_directories(
    ptxpass_hbf
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party"
)
set_target_properties(
    ptxpass_hbf PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/src/ptxpass_hbf"
)

add_library(ptxpass_hbf_plugin SHARED src/ptxpass_hbf/plugin.cpp)
target_link_libraries(
    ptxpass_hbf_plugin PRIVATE hbfsim_core OpenSSL::Crypto
)
target_include_directories(
    ptxpass_hbf_plugin
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party"
)
set_target_properties(
    ptxpass_hbf_plugin PROPERTIES
    OUTPUT_NAME ptxpass_hbf
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# Independent metadata profile for native aggregate parameter layouts.  The
# ordinary ptxpass_hbf_plugin target remains the norm CVTA profile.
add_library(ptxpass_hbf_aggregate_plugin SHARED src/ptxpass_hbf/plugin_aggregate_metadata.cpp)
target_link_libraries(
    ptxpass_hbf_aggregate_plugin PRIVATE hbfsim_core OpenSSL::Crypto
)
target_include_directories(
    ptxpass_hbf_aggregate_plugin PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party"
)
set_target_properties(
    ptxpass_hbf_aggregate_plugin PROPERTIES
    OUTPUT_NAME ptxpass_hbf_aggregate
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(BUILD_TESTING)
    find_program(HBFSIM_PYTHON3_EXECUTABLE python3 REQUIRED)
endif()

if(BUILD_TESTING)
    add_test(
        NAME llama_cpp_adapter
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_llama_cpp.py"
    )
    add_test(
        NAME thermal_logp
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_thermal_logp.py"
    )
    add_test(
        NAME vmem_tuning
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_vmem_tuning.py"
    )
    add_test(
        NAME bpftime_patch
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_bpftime_patch.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/bpftime/0002-supported-weights-from-ec26.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime"
    )
    add_test(
        NAME build_patched_bpftime
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_build_patched_bpftime.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_patched_bpftime.sh"
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime"
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PreparePatchedBpftime.cmake"
    )

    add_executable(
        coverage_manifest_flow_test
        tests/integration/coverage_manifest_flow_test.cpp
    )
    target_link_libraries(
        coverage_manifest_flow_test PRIVATE hbfsim_core ${CMAKE_DL_LIBS}
    )
    target_include_directories(
        coverage_manifest_flow_test
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party"
    )
    add_test(
        NAME coverage_manifest_flow
        COMMAND
            coverage_manifest_flow_test
            "$<TARGET_FILE:ptxpass_hbf_plugin>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ptx/unsupported_pointer.ptx"
    )

    add_test(
        NAME run_with_bpftime
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_run_with_bpftime.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_with_bpftime.sh"
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/bpftime"
    )
endif()

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(LIBBPF QUIET IMPORTED_TARGET libbpf)
endif()
find_program(HBFSIM_CLANG_EXECUTABLE NAMES clang-19 clang)
find_program(HBFSIM_LLVM_OBJDUMP_EXECUTABLE NAMES llvm-objdump-19 llvm-objdump)
if(TARGET PkgConfig::LIBBPF AND HBFSIM_CLANG_EXECUTABLE)
    add_executable(
        hbfsim_bpftime_attach_loader
        src/cuda_runtime/bpftime_attach_loader.cpp
    )
    target_link_libraries(hbfsim_bpftime_attach_loader PRIVATE PkgConfig::LIBBPF)
    set(HBFSIM_COVERAGE_PROBE "${CMAKE_BINARY_DIR}/coverage_probe.bpf.o")
    add_custom_command(
        OUTPUT "${HBFSIM_COVERAGE_PROBE}"
        COMMAND
            "${HBFSIM_CLANG_EXECUTABLE}" -target bpf -O2 -g -c
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/coverage_probe.bpf.c"
            -o "${HBFSIM_COVERAGE_PROBE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/coverage_probe.bpf.c"
        VERBATIM
    )
    add_custom_target(hbfsim_coverage_probe ALL DEPENDS "${HBFSIM_COVERAGE_PROBE}")
    set(HBFSIM_MICROBENCH_PROBE "${CMAKE_BINARY_DIR}/microbench_probe.bpf.o")
    add_custom_command(
        OUTPUT "${HBFSIM_MICROBENCH_PROBE}"
        COMMAND
            "${HBFSIM_CLANG_EXECUTABLE}" -target bpf -O2 -g -c
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/microbench_probe.bpf.c"
            -o "${HBFSIM_MICROBENCH_PROBE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/microbench_probe.bpf.c"
        VERBATIM
    )
    add_custom_target(
        hbfsim_microbench_probe ALL DEPENDS "${HBFSIM_MICROBENCH_PROBE}"
    )
    set(
        HBFSIM_VMEM_TUNING_PROBE
        "${CMAKE_BINARY_DIR}/vmem_tuning_probe.bpf.o"
    )
    add_custom_command(
        OUTPUT "${HBFSIM_VMEM_TUNING_PROBE}"
        COMMAND
            "${HBFSIM_CLANG_EXECUTABLE}" -target bpf -O2 -g -c
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/vmem_tuning_probe.bpf.c"
            -o "${HBFSIM_VMEM_TUNING_PROBE}"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/vmem_tuning_probe.bpf.c"
        VERBATIM
    )
    add_custom_target(
        hbfsim_vmem_tuning_probe ALL DEPENDS "${HBFSIM_VMEM_TUNING_PROBE}"
    )
    set(HBFSIM_LLAMA_PROBE "${CMAKE_BINARY_DIR}/llama_probe.bpf.o")
    add_custom_command(
        OUTPUT "${HBFSIM_LLAMA_PROBE}"
        COMMAND
            "${HBFSIM_CLANG_EXECUTABLE}" -target bpf -O2 -g -c
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/llama_probe.bpf.c"
            -o "${HBFSIM_LLAMA_PROBE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/llama_probe.bpf.c"
        VERBATIM
    )
    add_custom_target(hbfsim_llama_probe ALL DEPENDS "${HBFSIM_LLAMA_PROBE}")
    if(HBFSIM_ENABLE_CUDA)
        set(HBFSIM_LLAMA_PROBE_PTX "${CMAKE_BINARY_DIR}/hbfsim_llama_probe.ptx")
        add_custom_command(
            OUTPUT "${HBFSIM_LLAMA_PROBE_PTX}"
            COMMAND
                "${CMAKE_CUDA_COMPILER}" --ptx
                "${CMAKE_CURRENT_SOURCE_DIR}/adapters/llama_cpp/hbfsim_llama_probe.cu"
                -std=c++17 "--gpu-architecture=compute_${HBFSIM_CUDA_ARCHITECTURE}"
                -o "${HBFSIM_LLAMA_PROBE_PTX}"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/adapters/llama_cpp/hbfsim_llama_probe.cu"
            VERBATIM
        )
        add_custom_target(
            hbfsim_llama_probe_ptx ALL DEPENDS "${HBFSIM_LLAMA_PROBE_PTX}"
        )
        add_library(
            hbfsim_llama_probe_module SHARED
            adapters/llama_cpp/hbfsim_llama_probe.cu
        )
        set_target_properties(
            hbfsim_llama_probe_module PROPERTIES
            OUTPUT_NAME hbfsim_llama_probe
            CUDA_ARCHITECTURES "${HBFSIM_CUDA_ARCHITECTURE}"
            POSITION_INDEPENDENT_CODE ON
        )
    endif()
    set(HBFSIM_VLLM_PROBE "${CMAKE_BINARY_DIR}/vllm_fused_moe_probe.bpf.o")
    add_custom_command(
        OUTPUT "${HBFSIM_VLLM_PROBE}"
        COMMAND
            "${HBFSIM_CLANG_EXECUTABLE}" -target bpf -O2 -g -c
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/vllm_fused_moe_probe.bpf.c"
            -o "${HBFSIM_VLLM_PROBE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/vllm_fused_moe_probe.bpf.c"
        VERBATIM
    )
    add_custom_target(hbfsim_vllm_probe ALL DEPENDS "${HBFSIM_VLLM_PROBE}")
    if(BUILD_TESTING AND HBFSIM_LLVM_OBJDUMP_EXECUTABLE)
        add_test(
            NAME bpftime_coverage_probe
            COMMAND
                "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_bpftime_probe.py"
                "${HBFSIM_COVERAGE_PROBE}"
                "${HBFSIM_LLVM_OBJDUMP_EXECUTABLE}"
        )
        add_test(
            NAME bpftime_vllm_probe
            COMMAND
                "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_vllm_probe.py"
                "${HBFSIM_VLLM_PROBE}"
                "${HBFSIM_LLVM_OBJDUMP_EXECUTABLE}"
        )
    endif()
    if(BUILD_TESTING)
        add_test(
            NAME bpftime_attach_loader_shutdown
            COMMAND
                "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_attach_loader_shutdown.py"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/bpftime_attach_loader.cpp"
        )
    endif()
endif()

find_package(CUDAToolkit 12.8 QUIET)
if(CUDAToolkit_FOUND)
    if(HBFSIM_ENABLE_CUDA)
        if(HBFSIM_ENABLE_TIMING_FUTURES)
            if(CUDAToolkit_VERSION VERSION_LESS "13.0" OR NOT CUDAToolkit_VERSION VERSION_LESS "14.0" OR NOT HBFSIM_CUDA_ARCHITECTURE STREQUAL "120")
                message(FATAL_ERROR "Complete timing futures require CUDA 13 and numeric sm_120")
            endif()
            target_compile_definitions(hbfsim_core PUBLIC HBFSIM_TIMING_FUTURE_UNIT_COMPLETE=1)
        endif()
        if(CMAKE_CUDA_HOST_COMPILER)
            set(HBFSIM_NVCC_HOST_COMPILER "${CMAKE_CUDA_HOST_COMPILER}")
        else()
            unset(HBFSIM_NVCC_HOST_COMPILER CACHE)
            find_program(
                HBFSIM_NVCC_HOST_COMPILER NAMES g++-13 g++-12 g++-14 g++
            )
        endif()
        set(HBFSIM_DEVICE_PTX "${CMAKE_BINARY_DIR}/generated/hbf_device.ptx")
        set(
            HBFSIM_DEVICE_PTX_HEADER
            "${CMAKE_BINARY_DIR}/generated/hbf_device_ptx.hpp"
        )
        separate_arguments(HBFSIM_DEVICE_NVCC_FLAGS NATIVE_COMMAND
                           "${CMAKE_CUDA_FLAGS}")
        add_custom_command(
            OUTPUT "${HBFSIM_DEVICE_PTX}" "${HBFSIM_DEVICE_PTX_HEADER}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory
                    "${CMAKE_BINARY_DIR}/generated"
            COMMAND
                "${CUDAToolkit_NVCC_EXECUTABLE}" ${HBFSIM_DEVICE_NVCC_FLAGS}
                --ptx --std=c++20
                "--gpu-architecture=compute_${HBFSIM_CUDA_ARCHITECTURE}"
                --relocatable-device-code=true --keep-device-functions
                "--compiler-bindir=${HBFSIM_NVCC_HOST_COMPILER}"
                "-I${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device"
                "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
                "-DHBFSIM_ENABLE_TIMING_FUTURES=$<BOOL:${HBFSIM_ENABLE_TIMING_FUTURES}>"
                "-DHBFSIM_ENABLE_EVAL_CHAIN_DIAGNOSTIC=$<BOOL:${HBFSIM_BUILD_KNOWN_DELAY_BENCHMARK}>"
                "-DHBFSIM_ENABLE_EVAL_FUTURE_DELAY_DIAGNOSTIC=$<BOOL:${HBFSIM_BUILD_C6_FUTURE_DELAY_DIAGNOSTIC}>"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device/hbf_device.cu"
                -o "${HBFSIM_DEVICE_PTX}"
                -MD -MF "${HBFSIM_DEVICE_PTX}.d"
            COMMAND
                "${CMAKE_COMMAND}" "-DINPUT=${HBFSIM_DEVICE_PTX}"
                "-DOUTPUT=${HBFSIM_DEVICE_PTX_HEADER}" -P
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedDevicePtx.cmake"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device/hbf_device.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/device/hbf_device.cuh"
                "${CMAKE_CURRENT_SOURCE_DIR}/include/hbfsim/control_flags.hpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/include/hbfsim/timing_future_abi.hpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedDevicePtx.cmake"
            DEPFILE "${HBFSIM_DEVICE_PTX}.d"
            VERBATIM
        )
        add_custom_target(
            hbfsim_device_ptx DEPENDS "${HBFSIM_DEVICE_PTX_HEADER}"
        )
        add_dependencies(hbfsim_core hbfsim_device_ptx)
        target_include_directories(
            hbfsim_core PRIVATE "${CMAKE_BINARY_DIR}/generated"
        )
        target_compile_definitions(
            hbfsim_core
            PRIVATE
                HBFSIM_HAVE_DEVICE_HELPER_PTX=1
                "HBFSIM_DEVICE_PTX_ARCHITECTURE=${HBFSIM_CUDA_ARCHITECTURE}"
        )
        target_compile_definitions(
            ptx_transform_test
            PRIVATE
                HBFSIM_TEST_DEVICE_HELPER_PTX=1
                "HBFSIM_TEST_DEVICE_PTX_ARCHITECTURE=${HBFSIM_CUDA_ARCHITECTURE}"
        )
    endif()

    if(HBFSIM_ENABLE_CUDA)
        target_compile_definitions(
            ptx_async_copy_coverage_test PRIVATE HBFSIM_TEST_DEVICE_HELPER_PTX=1
        )
    endif()

    add_library(hbfsim_launch_gate SHARED src/cuda_runtime/launch_gate.cpp)
    target_link_libraries(hbfsim_launch_gate PRIVATE hbfsim_core ${CMAKE_DL_LIBS} OpenSSL::Crypto CUDA::cudart CUDA::cuda_driver)
    if(NOT EXISTS "${HBFSIM_GATE_CUDART_VERSION_MAP}")
        message(FATAL_ERROR "HBFSIM_GATE_CUDART_VERSION_MAP does not exist: ${HBFSIM_GATE_CUDART_VERSION_MAP}")
    endif()
    target_link_options(hbfsim_launch_gate PRIVATE "LINKER:--version-script=${HBFSIM_GATE_CUDART_VERSION_MAP}")
    set_property(TARGET hbfsim_launch_gate APPEND PROPERTY LINK_DEPENDS "${HBFSIM_GATE_CUDART_VERSION_MAP}")
    target_include_directories(
        hbfsim_launch_gate
        PRIVATE
            "${CUDAToolkit_INCLUDE_DIRS}"
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party"
    )
    set_target_properties(
        hbfsim_launch_gate PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    if(BUILD_TESTING OR HBFSIM_GATE_TEST_HOOKS)
        target_compile_definitions(
            hbfsim_launch_gate PRIVATE HBFSIM_ENABLE_TEST_HOOKS=1
        )
        add_library(
            fake_cuda_lookup SHARED
            tests/integration/fake_cuda_lookup.cpp
            tests/integration/fake_cuda_capacity_abi.cpp
        )
        target_include_directories(
            fake_cuda_lookup PRIVATE "${CUDAToolkit_INCLUDE_DIRS}"
        )
        set_target_properties(
            fake_cuda_lookup PROPERTIES OUTPUT_NAME cuda SOVERSION 1
            # Keep the CUDA test double off the search path of real GPU workloads.
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/fake-driver"
        )
        if(HBFSIM_ENABLE_CUDA)
            add_executable(
                capacity_runtime_test
                tests/integration/capacity_runtime_test.cpp
            )
            target_link_libraries(
                capacity_runtime_test PRIVATE hbfsim_core fake_cuda_lookup
            )
            add_test(NAME capacity_runtime COMMAND capacity_runtime_test)

            add_executable(
                device_range_validation_test
                tests/integration/device_range_validation_test.cpp
            )
            target_link_libraries(
                device_range_validation_test
                PRIVATE hbfsim_core fake_cuda_lookup
            )
            add_test(
                NAME device_range_validation
                COMMAND device_range_validation_test
            )
            add_executable(
                public_cuda_lifecycle_test
                tests/integration/public_cuda_lifecycle_test.cpp
            )
            target_link_libraries(
                public_cuda_lifecycle_test PRIVATE hbfsim_core fake_cuda_lookup
            )
            foreach(
                mode
                IN ITEMS clean timing-unregister daemon-death daemon-after-begin
                         unregister-failure register-destroy-race
            )
                add_test(
                    NAME public_cuda_lifecycle_${mode}
                    COMMAND
                        "${CMAKE_COMMAND}" -E env
                        "LD_PRELOAD=$<TARGET_FILE:hbfsim_launch_gate>"
                        "HBFSIM_DAEMON_PATH=$<TARGET_FILE:hbfsimd>"
                        "$<TARGET_FILE:public_cuda_lifecycle_test>"
                        "${mode}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/nominal.json"
                )
            endforeach()
            if(HBFSIM_ENABLE_MQSIM)
                set(public_cuda_capacity_modes
                    capacity capacity-destroy-failure
                    capacity-destroy-cleanup-failure)
            else()
                set(public_cuda_capacity_modes capacity-disabled)
            endif()
            foreach(public_cuda_capacity_mode IN LISTS public_cuda_capacity_modes)
                add_test(
                    NAME public_cuda_lifecycle_${public_cuda_capacity_mode}
                    COMMAND
                        "${CMAKE_COMMAND}" -E env
                        "LD_PRELOAD=$<TARGET_FILE:hbfsim_launch_gate>"
                        "HBFSIM_DAEMON_PATH=$<TARGET_FILE:hbfsimd>"
                        "$<TARGET_FILE:public_cuda_lifecycle_test>"
                        "${public_cuda_capacity_mode}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/nominal.json"
                )
            endforeach()
        endif()
        find_program(HBFSIM_NM_EXECUTABLE NAMES llvm-nm nm REQUIRED)
        add_test(
            NAME launch_gate_symbols
            COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_launch_gate_symbols.py"
                    "$<TARGET_FILE:hbfsim_launch_gate>"
                    "${HBFSIM_NM_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/launch_gate.cpp"
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime/context.cpp"
                    "${CUDAToolkit_VERSION}"
        )
        add_test(
            NAME cuda_lookup_interposition
            COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_cuda_lookup_interposition.py"
                    "$<TARGET_FILE:hbfsim_launch_gate>"
                    "$<TARGET_FILE:fake_cuda_lookup>"
                    "${CUDAToolkit_VERSION}"
        )
        if(HBFSIM_ENABLE_CUDA)
            add_test(
                NAME cuda_module_association
                COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_cuda_module_association.py"
                        "$<TARGET_FILE:hbfsim_launch_gate>"
                        "$<TARGET_FILE:fake_cuda_lookup>"
                        "$<TARGET_FILE:ptxpass_hbf_plugin>"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ptx/supported.ptx"
                        "${CUDAToolkit_VERSION}"
                        "${HBFSIM_CUDA_PTX_TARGET}"
            )
        endif()
        add_test(
            NAME timing_gate_binding
            COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_timing_gate_binding.py"
                    "$<TARGET_FILE:hbfsim_launch_gate>"
                    "$<TARGET_FILE:fake_cuda_lookup>"
        )
    endif()
elseif(HBFSIM_ENABLE_CUDA)
    message(FATAL_ERROR "HBFSIM_ENABLE_CUDA requires CUDA Toolkit 12.8 or newer")
endif()

if(BUILD_TESTING AND HBFSIM_ENABLE_CUDA)
    add_test(NAME timing_future_unit_plugin COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_timing_future_unit.py"
        "$<TARGET_FILE:ptxpass_hbf_plugin>" "$<IF:$<BOOL:${HBFSIM_ENABLE_TIMING_FUTURES}>,on,off>"
        "${CUDAToolkit_NVCC_EXECUTABLE}")
    set_tests_properties(timing_future_unit_plugin PROPERTIES TIMEOUT 90 WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    if(HBFSIM_ENABLE_TIMING_FUTURES)
        add_test(NAME timing_future_unit_loader COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_timing_future_unit_loader.py"
            "$<TARGET_FILE:hbfsim_launch_gate>" "$<TARGET_FILE:fake_cuda_lookup>" "$<TARGET_FILE:ptxpass_hbf_plugin>")
        set_tests_properties(timing_future_unit_loader PROPERTIES TIMEOUT 90 WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
endif()

if(HBFSIM_ENABLE_CUDA)
    target_compile_definitions(hbfsim_core PRIVATE HBFSIM_ENABLE_CUDA_RUNTIME=1)
    target_link_libraries(hbfsim_core PRIVATE CUDA::cudart CUDA::cuda_driver)
    enable_language(CUDA)

    add_subdirectory(benchmarks/cuda)

    add_executable(unsupported_kernel tests/gpu/unsupported_kernel.cu)
    target_link_libraries(
        unsupported_kernel PRIVATE hbfsim_core CUDA::cudart ${CMAKE_DL_LIBS}
    )
    set_target_properties(
        unsupported_kernel PROPERTIES
        CUDA_ARCHITECTURES
            "${HBFSIM_CUDA_ARCHITECTURE}-real;${HBFSIM_CUDA_ARCHITECTURE}-virtual"
        CUDA_RUNTIME_LIBRARY Shared
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu"
    )

    add_library(
        hbfsim_vllm_extension SHARED adapters/vllm/hbfsim_extension.cpp
    )
    target_include_directories(
        hbfsim_vllm_extension PRIVATE adapters/vllm
    )
    target_link_libraries(hbfsim_vllm_extension PRIVATE hbfsim_core)
    set_target_properties(
        hbfsim_vllm_extension PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )

    if(BUILD_TESTING AND TARGET fake_cuda_lookup AND TARGET hbfsim_launch_gate)
        add_executable(
            vllm_extension_test tests/integration/vllm_extension_test.cpp
        )
    target_link_libraries(
            vllm_extension_test
            PRIVATE hbfsim_vllm_extension fake_cuda_lookup
        )
        target_include_directories(
            vllm_extension_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
        )
        add_dependencies(vllm_extension_test hbfsimd)
        add_test(
            NAME vllm_extension
            COMMAND
                "${CMAKE_COMMAND}" -E env
                "LD_PRELOAD=$<TARGET_FILE:hbfsim_launch_gate>"
                "$<TARGET_FILE:vllm_extension_test>"
                "$<TARGET_FILE:hbfsimd>"
                "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/nominal.json"
        )
    endif()

    add_executable(
        capacity_runtime_live_test EXCLUDE_FROM_ALL
        tests/gpu/capacity_runtime_live_test.cu
    )
    target_link_libraries(
        capacity_runtime_live_test
        PRIVATE hbfsim_core CUDA::cudart CUDA::cuda_driver
    )
    set_target_properties(
        capacity_runtime_live_test PROPERTIES
        CUDA_ARCHITECTURES
            "${HBFSIM_CUDA_ARCHITECTURE}-real;${HBFSIM_CUDA_ARCHITECTURE}-virtual"
        CUDA_RUNTIME_LIBRARY Shared
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu"
    )
    if(TARGET hbfsim_bpftime_attach_loader AND TARGET hbfsim_coverage_probe)
        add_dependencies(
            unsupported_kernel hbfsim_bpftime_attach_loader hbfsim_coverage_probe
        )
    endif()
    if(TARGET hbfsim_launch_gate)
        add_dependencies(unsupported_kernel hbfsim_launch_gate ptxpass_hbf_plugin)
    endif()
    if(BUILD_TESTING)
        find_program(
            HBFSIM_PTXAS_EXECUTABLE NAMES ptxas
            HINTS "/usr/local/cuda-12.8/bin" "${CUDAToolkit_BIN_DIR}"
            REQUIRED
        )
        add_test(
            NAME ptxpass_plugin
            COMMAND
                "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_ptxpass_plugin.py"
                "$<TARGET_FILE:ptxpass_hbf_plugin>"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf/plugin.cpp"
                "${HBFSIM_PTXAS_EXECUTABLE}"
                "${HBFSIM_CUDA_PTX_TARGET}"
        )
        set_tests_properties(
            ptxpass_plugin PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        add_test(
            NAME unsupported_kernel_ptx
            COMMAND
                "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_cuda_ptx.py"
                "$<TARGET_FILE:unsupported_kernel>"
                "${CUDAToolkit_BIN_DIR}/cuobjdump"
                "${HBFSIM_CUDA_PTX_TARGET}"
        )
        add_test(
            NAME device_helper_ptx
            COMMAND
                "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_device_helper_ptx.py"
                "$<TARGET_FILE:ptxpass_hbf_plugin>"
                "${HBFSIM_DEVICE_PTX}"
                "${HBFSIM_PTXAS_EXECUTABLE}"
                "${HBFSIM_CUDA_PTX_TARGET}"
        )
        set_tests_properties(
            device_helper_ptx PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
    endif()
endif()

if(HBFSIM_ENABLE_MQSIM)
    include(cmake/MQSimPatchedBuild.cmake)
    hbfsim_add_patched_mqsim(mqsim_hbf)
    set_target_properties(mqsim_hbf PROPERTIES POSITION_INDEPENDENT_CODE ON)

    target_sources(hbfsim_core PRIVATE
        src/mqsim_adapter/mqsim_online.cpp
        src/ucie/bank_layout.cpp)
    target_link_libraries(hbfsim_core PRIVATE mqsim_hbf)
    target_compile_definitions(hbfsimd PRIVATE HBFSIM_ENABLE_MQSIM_RUNTIME=1)
    target_compile_definitions(
        daemon_protocol_test PRIVATE HBFSIM_TEST_MQSIM_ENABLED=1
    )

    if(BUILD_TESTING)
        add_executable(mqsim_lazy_read_test tests/integration/mqsim_lazy_read_test.cpp)
        target_link_libraries(mqsim_lazy_read_test PRIVATE hbfsim_core)
        add_test(NAME mqsim_lazy_read COMMAND mqsim_lazy_read_test)
        add_test(NAME mqsim_gc_progress_written COMMAND mqsim_lazy_read_test written)
        add_test(NAME mqsim_gc_progress_cold_read COMMAND mqsim_lazy_read_test cold-read)
        set_tests_properties(mqsim_lazy_read mqsim_gc_progress_written mqsim_gc_progress_cold_read
            PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 30)
        if(NOT HBFSIM_FIX_MQSIM_GC_PROGRESS)
            # Without the fix the 17th overwrite never completes; these tests
            # then prove that the switch really turns the fix off.
            set_tests_properties(mqsim_lazy_read mqsim_gc_progress_written mqsim_gc_progress_cold_read
                PROPERTIES WILL_FAIL TRUE)
        endif()
        add_executable(mqsim_gc_no_eligible_test tests/integration/mqsim_gc_no_eligible_test.cpp)
        target_link_libraries(mqsim_gc_no_eligible_test PRIVATE hbfsim_core)
        add_test(NAME mqsim_gc_no_eligible COMMAND mqsim_gc_no_eligible_test)
        set_tests_properties(mqsim_gc_no_eligible PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 30)
    endif()

    add_executable(mqsim_online_test tests/integration/mqsim_online_test.cpp)
    add_executable(capacity_program_bootstrap_test tests/integration/capacity_program_bootstrap_test.cpp)
    target_link_libraries(capacity_program_bootstrap_test PRIVATE hbfsim_core)
    add_test(NAME capacity_program_bootstrap
        COMMAND capacity_program_bootstrap_test $<TARGET_FILE:hbfsimd>)
    set_tests_properties(capacity_program_bootstrap PROPERTIES TIMEOUT 20)
    target_link_libraries(mqsim_online_test PRIVATE hbfsim_core)
    add_test(NAME mqsim_online COMMAND mqsim_online_test)
    set_tests_properties(
        mqsim_online PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )

    add_executable(
        mqsim_queue_depth_test tests/integration/mqsim_queue_depth_test.cpp
    )
    target_link_libraries(mqsim_queue_depth_test PRIVATE hbfsim_core)
    add_test(NAME mqsim_queue_depth COMMAND mqsim_queue_depth_test)
    set_tests_properties(
        mqsim_queue_depth
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )

    add_executable(
        hbf_mqsim_bench benchmarks/mqsim/hbf_mqsim_bench.cpp
    )
    target_link_libraries(hbf_mqsim_bench PRIVATE hbfsim_core)
    target_include_directories(
        hbf_mqsim_bench
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party"
    )

    if(BUILD_TESTING)
        find_program(HBFSIM_PYTHON3_EXECUTABLE python3 REQUIRED)
        add_test(
            NAME mqsim_benchmark
            COMMAND
                "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_mqsim_benchmark.py"
                "$<TARGET_FILE:hbf_mqsim_bench>"
        )
        set_tests_properties(
            mqsim_benchmark
            PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
    endif()
endif()

# Replay/model tools stay offline. The validated scalar parser/emitter is also
# linked by the explicit timing-future option above.
if(BUILD_TESTING AND HBFSIM_ENABLE_TIMING_FUTURES)
    foreach(future_test IN ITEMS abi state binding admission accounting)
        add_executable(timing_future_${future_test}_test tests/cpu/timing_future_${future_test}_test.cpp)
        target_link_libraries(timing_future_${future_test}_test PRIVATE hbfsim_core)
        add_test(NAME timing_future_${future_test} COMMAND timing_future_${future_test}_test)
    endforeach()
endif()
if(BUILD_TESTING AND HBFSIM_ENABLE_CUDA)
    add_test(NAME timing_future_plugin COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_timing_future_plugin.py"
        "$<TARGET_FILE:ptxpass_hbf_plugin>" "$<IF:$<BOOL:${HBFSIM_ENABLE_TIMING_FUTURES}>,on,off>")
    set_tests_properties(timing_future_plugin PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    if(HBFSIM_ENABLE_TIMING_FUTURES)
        add_executable(timing_future_context_test tests/integration/timing_future_context_test.cpp)
        target_link_libraries(timing_future_context_test PRIVATE hbfsim_core fake_cuda_lookup)
        target_link_options(timing_future_context_test PRIVATE -Wl,--export-dynamic)
        foreach(future_context IN ITEMS fast reference hybrid scaled)
            add_test(NAME timing_future_context_${future_context}
                COMMAND timing_future_context_test "${future_context}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/nominal.json")
            set_tests_properties(timing_future_context_${future_context} PROPERTIES
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 10)
        endforeach()
        add_test(NAME timing_future_loader COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_timing_future_loader.py"
            "$<TARGET_FILE:hbfsim_launch_gate>" "$<TARGET_FILE:fake_cuda_lookup>")
        add_test(NAME timing_future_device_ptx COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_timing_future_device_ptx.py"
            "${CMAKE_BINARY_DIR}/generated/hbf_device.ptx" "${CUDAToolkit_NVCC_EXECUTABLE}")
        set_tests_properties(timing_future_loader timing_future_device_ptx PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 60)
    endif()
endif()
if(HBFSIM_ENABLE_EVAL_TOOLS)
    if(BUILD_TESTING AND HBFSIM_ENABLE_MQSIM)
        add_executable(mqsim_observation_test tests/integration/mqsim_observation_test.cpp)
        target_link_libraries(mqsim_observation_test PRIVATE hbfsim_core)
        add_test(NAME mqsim_observation COMMAND mqsim_observation_test)
        set_tests_properties(mqsim_observation PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(mqsim_horizon_test tests/integration/mqsim_horizon_test.cpp)
        target_link_libraries(mqsim_horizon_test PRIVATE hbfsim_core)
        add_test(NAME mqsim_horizon COMMAND mqsim_horizon_test)
        set_tests_properties(mqsim_horizon PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    add_library(hbfsim_eval_future STATIC src/cuda_runtime/shadow_future.cpp)
    target_include_directories(hbfsim_eval_future PUBLIC include)
    target_compile_features(hbfsim_eval_future PUBLIC cxx_std_20)
    if(BUILD_TESTING)
        foreach(future_test IN ITEMS shadow_future shadow_future_gold)
            add_executable(${future_test}_test tests/cpu/${future_test}_test.cpp)
            target_link_libraries(${future_test}_test PRIVATE hbfsim_eval_future)
            add_test(NAME eval_${future_test} COMMAND ${future_test}_test)
        endforeach()
    endif()
    # Reuse the parser library for offline tests as well as explicit futures.
    if(BUILD_TESTING)
        foreach(eval_ptx_test IN ITEMS ptx_ir ptx_async_op ptx_ir_gold ptx_future_gold ptx_span ptx_setup)
            add_executable(${eval_ptx_test}_test
                tests/cpu/${eval_ptx_test}_test.cpp)
            target_link_libraries(${eval_ptx_test}_test PRIVATE hbfsim_eval_ptx)
            add_test(NAME eval_${eval_ptx_test} COMMAND ${eval_ptx_test}_test)
            set_tests_properties(eval_${eval_ptx_test} PROPERTIES
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        endforeach()
        if(HBFSIM_ENABLE_TIMING_FUTURES)
            # Direct emission tests complement the complete plugin tests.
            add_executable(ptx_future_emit_driver tests/cpu/ptx_future_emit_driver.cpp)
            target_link_libraries(ptx_future_emit_driver PRIVATE hbfsim_future_emitter)
            add_test(NAME timing_future_emitter_cpu COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_future_emitter.py"
                "$<TARGET_FILE:ptx_future_emit_driver>")
            add_test(NAME timing_future_globaltimer_cpu COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_future_globaltimer.py"
                "$<TARGET_FILE:ptx_future_emit_driver>")
            set_tests_properties(timing_future_globaltimer_cpu PROPERTIES TIMEOUT 30)
            add_executable(timing_future_store_guard_test tests/cpu/timing_future_store_guard_test.cpp)
            target_include_directories(timing_future_store_guard_test PRIVATE include src/cuda_runtime/device)
            target_compile_definitions(timing_future_store_guard_test PRIVATE HBFSIM_ENABLE_TIMING_FUTURES=1)
            target_compile_features(timing_future_store_guard_test PRIVATE cxx_std_20)
            add_test(NAME timing_future_store_guard COMMAND timing_future_store_guard_test)
            if(HBFSIM_ENABLE_CUDA)
                add_test(NAME timing_future_emitter_ptx COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_future_emitter_ptx.py"
                    "$<TARGET_FILE:ptx_future_emit_driver>"
                    "${CMAKE_BINARY_DIR}/generated/hbf_device.ptx" "${CUDAToolkit_NVCC_EXECUTABLE}")
                set_tests_properties(timing_future_emitter_ptx PROPERTIES TIMEOUT 60)
            endif()
            set_tests_properties(timing_future_emitter_cpu timing_future_store_guard PROPERTIES TIMEOUT 30)
        endif()
    endif()
    add_library(hbfsim_prefetch_model STATIC src/prefetch/prefetch_model.cpp)
    target_include_directories(hbfsim_prefetch_model PUBLIC include)
    target_compile_features(hbfsim_prefetch_model PUBLIC cxx_std_20)
    add_executable(hbf_prefetch_bench benchmarks/prefetch/hbf_prefetch_bench.cpp)
    target_link_libraries(hbf_prefetch_bench PRIVATE hbfsim_prefetch_model)
    if(BUILD_TESTING)
        add_executable(prefetch_model_test tests/cpu/prefetch_model_test.cpp)
        target_link_libraries(prefetch_model_test PRIVATE hbfsim_prefetch_model)
        add_test(NAME prefetch_model COMMAND prefetch_model_test)
        add_test(NAME prefetch_report
            COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_prefetch_report.py"
                "$<TARGET_FILE:hbf_prefetch_bench>")
    endif()
endif()


if(HBFSIM_ENABLE_EVAL_TOOLS)
    if(BUILD_TESTING)
        add_test(NAME capacity_trace_policy
            COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}" -m unittest discover
                -s "${CMAKE_CURRENT_SOURCE_DIR}/adapters/vllm_capacity/tests"
                -p "test_*.py")
        set_tests_properties(capacity_trace_policy PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/adapters/vllm_capacity")
        add_test(NAME prefetch_causal_core
            COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/eval/test_prefetch_replay.py")
        add_test(NAME storage_arrival_conversion
            COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/eval/test_storage_arrivals.py")
    endif()
    if(HBFSIM_ENABLE_MQSIM)
        add_executable(hbf_mqsim_service benchmarks/replay/hbf_mqsim_service.cpp)
        target_link_libraries(hbf_mqsim_service PRIVATE hbfsim_core mqsim_hbf)
        target_include_directories(hbf_mqsim_service PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
        if(BUILD_TESTING)
            add_test(NAME mqsim_service
                COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_mqsim_service.py"
                    "$<TARGET_FILE:hbf_mqsim_service>")
            add_test(NAME mqsim_service_client
                COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/eval/test_mqsim_service_client.py")
            set_tests_properties(mqsim_service_client PROPERTIES
                ENVIRONMENT "HBFSIM_MQSIM_SERVICE_BINARY=$<TARGET_FILE:hbf_mqsim_service>")
        endif()
        add_executable(hbf_concurrent_trace_timing benchmarks/replay/hbf_concurrent_trace_timing.cpp)
        target_link_libraries(hbf_concurrent_trace_timing PRIVATE hbfsim_core)
        target_include_directories(hbf_concurrent_trace_timing PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
        if(BUILD_TESTING)
            add_test(NAME concurrent_trace_timing
                COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_concurrent_trace_timing.py"
                    "$<TARGET_FILE:hbf_concurrent_trace_timing>")
        endif()
        add_executable(hbf_trace_timing benchmarks/replay/hbf_trace_timing.cpp)
        target_link_libraries(hbf_trace_timing PRIVATE hbfsim_core)
        target_include_directories(hbf_trace_timing PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
        if(BUILD_TESTING)
            foreach(eval_replay_test IN ITEMS trace_timing trace_replay_timing)
                add_test(NAME ${eval_replay_test}
                    COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_${eval_replay_test}.py"
                        "$<TARGET_FILE:hbf_trace_timing>")
            endforeach()
        endif()
    endif()
endif()

# Optional, CPU-only AoU/UCIe front end. Never enters the default daemon.
option(HBFSIM_ENABLE_UCIE "Build the optional AoU/UCIe multistack MQSim backend" OFF)
if(HBFSIM_ENABLE_UCIE)
    if(NOT HBFSIM_ENABLE_MQSIM)
        message(FATAL_ERROR "HBFSIM_ENABLE_UCIE requires the real MQSim backend")
    endif()
    add_library(hbfsim_ucie STATIC
        src/ucie/profile.cpp
        src/ucie/link.cpp
        src/ucie/engine_guard.cpp
        src/ucie/backing_registry.cpp
        src/ucie/device_coalescer.cpp
        src/ucie/device_frontend.cpp
        src/ucie/stack_frontend.cpp
        src/ucie/stack_router.cpp
        src/ucie/multistack_frontend.cpp
        src/ucie/multistack_profile.cpp
        src/ucie/worker_protocol.cpp
        src/ucie/worker_handler.cpp
        src/ucie/device_profile.cpp
        src/ucie/mqsim_frontend.cpp)
    target_include_directories(hbfsim_ucie PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_include_directories(hbfsim_ucie PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
    target_compile_features(hbfsim_ucie PUBLIC cxx_std_20)
    target_link_libraries(hbfsim_ucie PUBLIC hbfsim_core)

    target_sources(hbfsimd PRIVATE src/host_service/ucie_backend_adapter.cpp)
    target_link_libraries(hbfsimd PRIVATE hbfsim_ucie)
    target_include_directories(hbfsimd PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
    target_compile_definitions(hbfsimd PRIVATE HBFSIM_ENABLE_UCIE_BACKEND=1)
    # Match the normal host control ABI used by the accepted daemon.
    target_compile_options(hbfsimd PRIVATE
        "-include${CMAKE_CURRENT_SOURCE_DIR}/normal_control_abi_checks.hpp")

    add_executable(ucie_mqsim_bench benchmarks/mqsim/ucie_mqsim_bench.cpp)
    target_link_libraries(ucie_mqsim_bench PRIVATE hbfsim_ucie)
    add_executable(ucie_device_bench benchmarks/mqsim/ucie_device_bench.cpp)
    target_link_libraries(ucie_device_bench PRIVATE hbfsim_ucie)
    add_executable(ucie_stack_worker src/ucie/stack_worker.cpp)
    target_include_directories(ucie_stack_worker PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
    target_link_libraries(ucie_stack_worker PRIVATE hbfsim_ucie)
    add_executable(ucie_16k_sustained_bench
        benchmarks/mqsim/ucie_16k_sustained.cpp)
    target_link_libraries(ucie_16k_sustained_bench PRIVATE hbfsim_ucie)
    add_dependencies(ucie_16k_sustained_bench ucie_stack_worker)
    if(BUILD_TESTING)
        add_executable(ucie_link_test tests/cpu/ucie_link_test.cpp)
        target_link_libraries(ucie_link_test PRIVATE hbfsim_ucie)
        add_test(NAME ucie_link COMMAND ucie_link_test)
        add_executable(ucie_mqsim_test tests/integration/ucie_mqsim_test.cpp)
        target_link_libraries(ucie_mqsim_test PRIVATE hbfsim_ucie mqsim_hbf)
        add_test(NAME ucie_mqsim COMMAND ucie_mqsim_test)
        set_tests_properties(ucie_mqsim PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

        add_executable(ucie_bank_layout_test
            tests/integration/ucie_bank_layout_test.cpp)
        target_link_libraries(ucie_bank_layout_test PRIVATE hbfsim_ucie mqsim_hbf)
        add_test(NAME ucie_bank_layout COMMAND ucie_bank_layout_test)
        set_tests_properties(ucie_bank_layout PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_device_coalescer_test
            tests/cpu/ucie_device_coalescer_test.cpp)
        target_link_libraries(ucie_device_coalescer_test PRIVATE hbfsim_ucie)
        add_test(NAME ucie_device_coalescer COMMAND ucie_device_coalescer_test)
        add_executable(ucie_device_frontend_test
            tests/integration/ucie_device_frontend_test.cpp)
        target_link_libraries(ucie_device_frontend_test PRIVATE hbfsim_ucie mqsim_hbf)
        add_test(NAME ucie_device_frontend COMMAND ucie_device_frontend_test)
        set_tests_properties(ucie_device_frontend PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_device_frontend_fake_test
            tests/cpu/ucie_device_frontend_fake_test.cpp)
        target_link_libraries(ucie_device_frontend_fake_test PRIVATE hbfsim_ucie)
        add_test(NAME ucie_device_frontend_fake COMMAND ucie_device_frontend_fake_test)
        set_tests_properties(ucie_device_frontend_fake PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_device_profile_test
            tests/cpu/ucie_device_profile_test.cpp)
        target_include_directories(ucie_device_profile_test PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
        target_link_libraries(ucie_device_profile_test PRIVATE hbfsim_ucie)
        add_test(NAME ucie_device_profile COMMAND ucie_device_profile_test)
        set_tests_properties(ucie_device_profile PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_stack_frontend_test
            tests/integration/ucie_stack_frontend_test.cpp)
        target_link_libraries(ucie_stack_frontend_test PRIVATE hbfsim_ucie mqsim_hbf)
        add_test(NAME ucie_stack_frontend COMMAND ucie_stack_frontend_test)
        set_tests_properties(ucie_stack_frontend PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_worker_horizon_test
            tests/integration/ucie_worker_horizon_test.cpp)
        target_link_libraries(ucie_worker_horizon_test PRIVATE hbfsim_ucie)
        add_dependencies(ucie_worker_horizon_test ucie_stack_worker)
        add_test(NAME ucie_worker_horizon COMMAND ucie_worker_horizon_test
            "$<TARGET_FILE:ucie_stack_worker>")
        set_tests_properties(ucie_worker_horizon PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_stack_router_test
            tests/cpu/ucie_stack_router_test.cpp)
        target_link_libraries(ucie_stack_router_test PRIVATE hbfsim_ucie)
        add_test(NAME ucie_stack_router COMMAND ucie_stack_router_test)
        add_executable(ucie_multistack_profile_test
            tests/integration/ucie_multistack_profile_test.cpp)
        target_include_directories(ucie_multistack_profile_test PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
        target_link_libraries(ucie_multistack_profile_test PRIVATE hbfsim_ucie)
        add_dependencies(ucie_multistack_profile_test ucie_stack_worker)
        add_test(NAME ucie_multistack_profile COMMAND ucie_multistack_profile_test
            $<TARGET_FILE:ucie_stack_worker>)
        set_tests_properties(ucie_multistack_profile PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_multistack_balanced_test
            tests/integration/ucie_multistack_balanced_test.cpp)
        target_link_libraries(ucie_multistack_balanced_test PRIVATE hbfsim_ucie)
        add_dependencies(ucie_multistack_balanced_test ucie_stack_worker)
        add_test(NAME ucie_multistack_balanced COMMAND ucie_multistack_balanced_test
            $<TARGET_FILE:ucie_stack_worker>)
        set_tests_properties(ucie_multistack_balanced PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_multistack_compare
            benchmarks/mqsim/ucie_multistack_compare.cpp)
        target_link_libraries(ucie_multistack_compare PRIVATE hbfsim_ucie)
        add_dependencies(ucie_multistack_compare ucie_stack_worker)
        add_test(NAME ucie_multistack_compare COMMAND ucie_multistack_compare
            $<TARGET_FILE:ucie_stack_worker>)
        set_tests_properties(ucie_multistack_compare PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_multistack_profile_resolve
            benchmarks/mqsim/ucie_multistack_profile_resolve.cpp)
        target_include_directories(ucie_multistack_profile_resolve PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
        target_link_libraries(ucie_multistack_profile_resolve PRIVATE hbfsim_ucie)
        add_executable(ucie_multistack_frontend_test
            tests/integration/ucie_multistack_frontend_test.cpp)
        target_link_libraries(ucie_multistack_frontend_test PRIVATE hbfsim_ucie)
        add_dependencies(ucie_multistack_frontend_test ucie_stack_worker)
        add_test(NAME ucie_multistack_frontend COMMAND ucie_multistack_frontend_test
            "$<TARGET_FILE:ucie_stack_worker>")
        set_tests_properties(ucie_multistack_frontend PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_multistack_reassembly_test
            tests/integration/ucie_multistack_reassembly_test.cpp)
        target_link_libraries(ucie_multistack_reassembly_test PRIVATE hbfsim_ucie)
        add_dependencies(ucie_multistack_reassembly_test ucie_stack_worker)
        add_test(NAME ucie_multistack_reassembly COMMAND ucie_multistack_reassembly_test
            "$<TARGET_FILE:ucie_stack_worker>")
        set_tests_properties(ucie_multistack_reassembly PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_stack_capacity_test
            tests/integration/ucie_stack_capacity_test.cpp)
        target_link_libraries(ucie_stack_capacity_test PRIVATE hbfsim_ucie)
        add_dependencies(ucie_stack_capacity_test ucie_stack_worker)
        add_executable(ucie_multistack_lifecycle_test
            tests/integration/ucie_multistack_lifecycle_test.cpp)
        target_link_libraries(ucie_multistack_lifecycle_test PRIVATE hbfsim_ucie)
        add_dependencies(ucie_multistack_lifecycle_test ucie_stack_worker)
        add_test(NAME ucie_multistack_lifecycle COMMAND ucie_multistack_lifecycle_test
            "$<TARGET_FILE:ucie_stack_worker>")
        set_tests_properties(ucie_multistack_lifecycle PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_event_advance_test
            tests/integration/ucie_event_advance_test.cpp)
        target_link_libraries(ucie_event_advance_test PRIVATE hbfsim_ucie)
        add_dependencies(ucie_event_advance_test ucie_stack_worker)
        add_test(NAME ucie_event_advance COMMAND ucie_event_advance_test
            "$<TARGET_FILE:ucie_stack_worker>")
        set_tests_properties(ucie_event_advance PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(ucie_backend_adapter_test
            tests/integration/ucie_backend_adapter_test.cpp
            src/host_service/ucie_backend_adapter.cpp)
        target_include_directories(ucie_backend_adapter_test PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/host_service"
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
        target_link_libraries(ucie_backend_adapter_test PRIVATE hbfsim_ucie)
        add_dependencies(ucie_backend_adapter_test ucie_stack_worker)
        add_test(NAME ucie_backend_adapter COMMAND ucie_backend_adapter_test
            "$<TARGET_FILE:ucie_stack_worker>"
            "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/ucie/hbf-stage3-16k-small-top.json")
        set_tests_properties(ucie_backend_adapter PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
endif()

# Components register their sources and tests in cmake/packages/<name>.cmake.
# Every file there is included here, in name order, after all core targets exist.
file(GLOB HBFSIM_PACKAGE_CMAKE_FILES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/packages/*.cmake")
list(SORT HBFSIM_PACKAGE_CMAKE_FILES)
foreach(hbfsim_package_file IN LISTS HBFSIM_PACKAGE_CMAKE_FILES)
    include("${hbfsim_package_file}")
endforeach()
