# Tests of the fake CUDA driver used by the CPU integration suite.
if(TARGET fake_cuda_lookup AND TARGET hbfsim_launch_gate AND TARGET hbfsimd)
    add_executable(fake_cuda_device_state_test
        tests/integration/fake_cuda_device_state_test.cpp)
    target_link_libraries(fake_cuda_device_state_test
        PRIVATE hbfsim_core fake_cuda_lookup)
    if(NOT HBFSIM_ENABLE_CUDA)
        # hbfsim_core is built without the CUDA runtime calls, so context
        # creation refuses; the test checks that refusal (as context_lifecycle).
        target_compile_definitions(fake_cuda_device_state_test
            PRIVATE HBFSIM_TEST_CUDA_DISABLED=1)
    endif()
    add_test(
        NAME fake_cuda_device_state
        COMMAND
            "${CMAKE_COMMAND}" -E env
            "LD_PRELOAD=$<TARGET_FILE:hbfsim_launch_gate>"
            "HBFSIM_DAEMON_PATH=$<TARGET_FILE:hbfsimd>"
            "$<TARGET_FILE:fake_cuda_device_state_test>"
            "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/nominal.json"
    )
endif()
