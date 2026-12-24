# Resident capacity space: frames mapped at the logical addresses of a file
# larger than GPU memory (include/hbfsim/resident_space.hpp,
# docs/reference/capacity-resident.md).
target_sources(hbfsim_core PRIVATE src/cuda_runtime/resident_space.cpp)

add_executable(resident_space_test tests/cpu/resident_space_test.cpp)
target_include_directories(resident_space_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(resident_space_test PRIVATE cxx_std_20)
add_test(NAME resident_space COMMAND resident_space_test)

# Planning and packing for the vLLM adapter (no GPU, no torch).
find_program(HBFSIM_PYTHON3_EXECUTABLE NAMES python3)
if(HBFSIM_PYTHON3_EXECUTABLE)
    foreach(hbfsim_capacity_test IN ITEMS
            adapters/vllm/tests/test_resident_experts.py
            benchmarks/capacity/test_pack_experts.py)
        get_filename_component(hbfsim_capacity_name "${hbfsim_capacity_test}" NAME_WE)
        add_test(NAME capacity_${hbfsim_capacity_name}
            COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/${hbfsim_capacity_test}")
    endforeach()
endif()

# GPU check (exit 77 without a device).
if(HBFSIM_ENABLE_CUDA AND BUILD_TESTING)
    add_executable(resident_space_live_test tests/gpu/resident_space_live_test.cpp)
    target_link_libraries(resident_space_live_test PRIVATE hbfsim_core CUDA::cuda_driver CUDA::cudart)
    target_compile_features(resident_space_live_test PRIVATE cxx_std_20)
    set_target_properties(resident_space_live_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/gpu")
    if(DEFINED HBFSIM_GPU_LOCK AND HBFSIM_GPU_LOCK)
        add_test(NAME resident_space_live
            COMMAND flock "${HBFSIM_GPU_LOCK}" "$<TARGET_FILE:resident_space_live_test>")
    else()
        add_test(NAME resident_space_live COMMAND resident_space_live_test)
    endif()
    set_tests_properties(resident_space_live PROPERTIES
        LABELS "tier-fast;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 300)
endif()
