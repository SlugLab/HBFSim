# Per-launch host work of the launch gate: incremental pass-manifest reader,
# buffered coverage records, and the launch hook registry.
target_sources(hbfsim_core PRIVATE src/cuda_runtime/manifest_tail.cpp)

add_executable(manifest_tail_test tests/cpu/manifest_tail_test.cpp)
target_link_libraries(manifest_tail_test PRIVATE hbfsim_core)
add_test(NAME manifest_tail COMMAND manifest_tail_test)

add_executable(coverage_buffer_test tests/cpu/coverage_buffer_test.cpp)
target_link_libraries(coverage_buffer_test PRIVATE hbfsim_core)
target_link_options(coverage_buffer_test PRIVATE "LINKER:--wrap=fdatasync")
add_test(NAME coverage_buffer COMMAND coverage_buffer_test)

add_executable(launch_hooks_test tests/cpu/launch_hooks_test.cpp
    src/cuda_runtime/launch_hooks.cpp)
target_link_libraries(launch_hooks_test PRIVATE Threads::Threads)
target_compile_features(launch_hooks_test PRIVATE cxx_std_20)
add_test(NAME launch_hooks COMMAND launch_hooks_test)

if(TARGET hbfsim_launch_gate)
    target_sources(hbfsim_launch_gate PRIVATE src/cuda_runtime/launch_hooks.cpp)
endif()

if(TARGET fake_cuda_lookup AND TARGET hbfsim_launch_gate)
    add_executable(gate_launch_rate_test
        tests/integration/gate_launch_rate_test.cpp)
    target_include_directories(gate_launch_rate_test
        PRIVATE "${CUDAToolkit_INCLUDE_DIRS}")
    target_link_libraries(gate_launch_rate_test
        PRIVATE fake_cuda_lookup ${CMAKE_DL_LIBS})
    add_dependencies(gate_launch_rate_test hbfsim_launch_gate)
    add_test(NAME gate_launch_rate
        COMMAND gate_launch_rate_test
                "$<TARGET_FILE:hbfsim_launch_gate>"
                "${CMAKE_CURRENT_BINARY_DIR}/gate-launch-rate" 10000 3)

    add_executable(launch_hooks_gate_test
        tests/integration/launch_hooks_gate_test.cpp)
    target_include_directories(launch_hooks_gate_test
        PRIVATE "${CUDAToolkit_INCLUDE_DIRS}")
    target_link_libraries(launch_hooks_gate_test
        PRIVATE fake_cuda_lookup ${CMAKE_DL_LIBS})
    add_dependencies(launch_hooks_gate_test hbfsim_launch_gate)
    add_test(NAME launch_hooks_gate
        COMMAND launch_hooks_gate_test
                "$<TARGET_FILE:hbfsim_launch_gate>"
                "${CMAKE_CURRENT_BINARY_DIR}/launch-hooks-gate")
endif()
