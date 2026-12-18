# TMA (bulk tensor copy) support, ported in stages from the sm120 async/TMA
# branch. Stage A: host-side TensorMap provenance, tile expansion,
# asynchronous-group bookkeeping and the host/device reference helpers.

set(HBFSIM_TMA_CPU_TESTS
    tensormap_registry
    tma_tile
    tma_tile_property
    tma_async
    tma_multicast
    device_tensormap_reference
)
foreach(hbfsim_tma_test IN LISTS HBFSIM_TMA_CPU_TESTS)
    add_executable(${hbfsim_tma_test}_test
        tests/cpu/${hbfsim_tma_test}_test.cpp)
    target_link_libraries(${hbfsim_tma_test}_test PRIVATE hbfsim_core)
    add_test(NAME ${hbfsim_tma_test} COMMAND ${hbfsim_tma_test}_test)
endforeach()

target_sources(hbfsim_core PRIVATE
    src/cuda_runtime/tensormap.cpp
    src/cuda_runtime/tma_tile.cpp
    src/cuda_runtime/tma_async.cpp
    src/cuda_runtime/device_tensormap.cpp
)

# The driver-API interposer for cuTensorMapEncode* / cuTensorMapReplaceAddress
# is compiled here so it keeps building against main's headers, but it is not
# linked into the launch gate yet: the gate's driver-entry-point table and the
# fake driver used by the CPU suite gain the TensorMap entries in a later stage.
if(TARGET CUDA::cuda_driver)
    add_library(hbfsim_tensormap_interpose OBJECT
        src/cuda_runtime/tensormap_interpose.cpp)
    target_link_libraries(hbfsim_tensormap_interpose PRIVATE hbfsim_core CUDA::cuda_driver)
    set_target_properties(hbfsim_tensormap_interpose PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
# Stage B library. The pass uses the PTX IR parser, which the core library
# only gets when timing futures are enabled; build it here otherwise.
if(NOT TARGET hbfsim_eval_ptx)
    add_library(hbfsim_eval_ptx STATIC src/ptxpass_hbf/ptx_ir.cpp
        src/ptxpass_hbf/ptx_async_op.cpp src/ptxpass_hbf/ptx_analysis.cpp)
    target_include_directories(hbfsim_eval_ptx PUBLIC src/ptxpass_hbf)
    target_compile_features(hbfsim_eval_ptx PUBLIC cxx_std_20)
    set_target_properties(hbfsim_eval_ptx PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
add_library(hbfsim_tma_pass STATIC
    src/ptxpass_hbf/async_object_analysis.cpp
    src/ptxpass_hbf/tma_transform.cpp)
target_link_libraries(hbfsim_tma_pass PUBLIC hbfsim_eval_ptx)
set_target_properties(hbfsim_tma_pass PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(hbfsim_core PUBLIC hbfsim_tma_pass)

# Stage B: the PTX pass side. transform_tma rewrites bulk tensor copies,
# their mbarrier/bulk-group completion and TensorMap updates into calls to
# __hbfsim_tma_* / __hbfsim_tensormap_* helpers. transform_ptx does not splice
# that output yet (the helpers arrive with the device stage); it reports each
# tensor copy as unsupported with a TMA reason instead.
foreach(hbfsim_tma_pass_test IN ITEMS async_object_analysis ptx_tma_transform)
    add_executable(${hbfsim_tma_pass_test}_test
        tests/cpu/${hbfsim_tma_pass_test}_test.cpp)
    target_link_libraries(${hbfsim_tma_pass_test}_test PRIVATE hbfsim_core)
    target_include_directories(${hbfsim_tma_pass_test}_test
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf")
    add_test(NAME ${hbfsim_tma_pass_test} COMMAND ${hbfsim_tma_pass_test}_test)
    set_tests_properties(${hbfsim_tma_pass_test} PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endforeach()

add_executable(ptx_tma_transform_driver tests/cpu/ptx_tma_transform_driver.cpp)
target_link_libraries(ptx_tma_transform_driver PRIVATE hbfsim_core)
target_include_directories(ptx_tma_transform_driver
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf")

# The fixtures declare .version 9.0, which needs the ptxas of the configured
# CUDA 13 toolkit (HBFSIM_PTXAS_EXECUTABLE prefers 12.8).
# An older toolkit's ptxas makes the test report SKIPPED with the reason;
# -DHBFSIM_TMA_PTXAS=<path> selects another ptxas.
set(HBFSIM_TMA_PTXAS "" CACHE FILEPATH "ptxas for the tma_ptxpass test (CUDA 13.0 or newer)")
if(NOT HBFSIM_TMA_PTXAS AND CUDAToolkit_BIN_DIR AND EXISTS "${CUDAToolkit_BIN_DIR}/ptxas")
    set(HBFSIM_TMA_PTXAS "${CUDAToolkit_BIN_DIR}/ptxas")
endif()
if(HBFSIM_TMA_PTXAS AND HBFSIM_PYTHON3_EXECUTABLE AND TARGET ptxpass_hbf)
    add_test(
        NAME tma_ptxpass
        COMMAND
            "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_tma_ptxpass.py"
            "$<TARGET_FILE:ptx_tma_transform_driver>"
            "${HBFSIM_TMA_PTXAS}"
            "sm_120"
            "$<TARGET_FILE:ptxpass_hbf>"
    )
    set_tests_properties(tma_ptxpass PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        SKIP_RETURN_CODE 77)
endif()

if(TARGET ptxpass_hbf_plugin)
    add_executable(tma_gate_refusal_test tests/cpu/tma_gate_refusal_test.cpp)
    target_link_libraries(tma_gate_refusal_test PRIVATE hbfsim_core ${CMAKE_DL_LIBS})
    target_include_directories(tma_gate_refusal_test
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
    add_test(
        NAME tma_gate_refusal
        COMMAND tma_gate_refusal_test
            "$<TARGET_FILE:ptxpass_hbf_plugin>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ptx/tma_sm120.ptx"
    )
endif()
