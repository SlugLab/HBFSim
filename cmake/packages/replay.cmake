# Launches from CUDA graphs (include/hbfsim/graph_launches.hpp,
# src/cuda_runtime/graph_replay.hpp).
if(TARGET hbfsim_launch_gate)
    target_sources(hbfsim_launch_gate PRIVATE src/cuda_runtime/graph_replay.cpp)
endif()

if(BUILD_TESTING)
    add_executable(graph_launches_test tests/cpu/graph_launches_test.cpp)
    target_include_directories(graph_launches_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(graph_launches_test PRIVATE cxx_std_20)
    add_test(NAME graph_launches COMMAND graph_launches_test)
endif()

if(TARGET fake_cuda_lookup AND TARGET hbfsim_launch_gate)
    target_sources(fake_cuda_lookup PRIVATE tests/integration/fake_cuda_graph.cpp)
    add_executable(gate_graph_test tests/integration/gate_graph_test.cpp)
    target_include_directories(gate_graph_test
        PRIVATE "${CUDAToolkit_INCLUDE_DIRS}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(gate_graph_test PRIVATE fake_cuda_lookup ${CMAKE_DL_LIBS})
    target_compile_features(gate_graph_test PRIVATE cxx_std_20)
    set_target_properties(gate_graph_test PROPERTIES ENABLE_EXPORTS ON)
    add_dependencies(gate_graph_test hbfsim_launch_gate)
    add_test(NAME gate_graph
        COMMAND gate_graph_test "$<TARGET_FILE:hbfsim_launch_gate>" "${CMAKE_CURRENT_BINARY_DIR}/gate-graph")
endif()

# GPU check: replays of a graph against the same launches by the application.
if(TARGET hbfsim_prefetch_ptx AND TARGET settle_live_ptx AND TARGET consume_live_ptx AND BUILD_TESTING)
    add_executable(graph_live_test tests/gpu/graph_live_test.cpp src/cuda_runtime/graph_replay.cpp)
    target_link_libraries(graph_live_test PRIVATE hbfsim_core CUDA::cuda_driver CUDA::cudart)
    target_include_directories(graph_live_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ptxpass_hbf"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_runtime"
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(graph_live_test PRIVATE cxx_std_20)
    target_compile_definitions(graph_live_test PRIVATE
        "HBFSIM_SETTLE_LIVE_PTX=\"${HBFSIM_SETTLE_LIVE_PTX_FILE}\""
        "HBFSIM_CONSUME_LIVE_PTX=\"${HBFSIM_CONSUME_LIVE_PTX_FILE}\""
        "HBFSIM_PREFETCH_LIVE_PTX=\"${HBFSIM_PREFETCH_PTX}\"")
    if(HBFSIM_SETTLE_PTXAS)
        target_compile_definitions(graph_live_test PRIVATE
            "HBFSIM_SETTLE_LIVE_PTXAS=\"${HBFSIM_SETTLE_PTXAS}\"")
    endif()
    set_target_properties(graph_live_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    add_dependencies(graph_live_test settle_live_ptx consume_live_ptx hbfsim_prefetch_ptx)
    if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
        add_test(NAME graph_live COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:graph_live_test>")
    else()
        add_test(NAME graph_live COMMAND graph_live_test)
    endif()
    set_tests_properties(graph_live PROPERTIES
        LABELS gpu SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
endif()
