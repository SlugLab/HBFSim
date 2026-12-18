# Correctness switches HBFSIM_FIX_* (declared at the top of CMakeLists.txt)
# and the regressions that show what each one fixes.

set_property(SOURCE src/host_service/capacity_page_service.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS
    "HBFSIM_CAPACITY_PROGRAM_CARRY=$<BOOL:${HBFSIM_FIX_CAPACITY_PROGRAM_CARRY}>")

if(BUILD_TESTING AND TARGET hbfsim_capacity_page_service_tests)
    # A dirty page is written back, the fill that follows fails, and the
    # request is retried (or a modeling flush follows): exactly one modeled
    # Program must reach the caller.
    add_test(NAME capacity_page_service_fill_failure_program
        COMMAND hbfsim_capacity_page_service_tests --dirty-writeback-fill-failure)
    add_test(NAME capacity_page_service_fill_failure_flush
        COMMAND hbfsim_capacity_page_service_tests --dirty-writeback-fill-failure-flush)
    if(NOT HBFSIM_FIX_CAPACITY_PROGRAM_CARRY)
        set_tests_properties(capacity_page_service_fill_failure_program
            capacity_page_service_fill_failure_flush PROPERTIES WILL_FAIL TRUE)
    endif()
endif()

# The fake CUDA driver reports host-native atomics by default, so the
# public_cuda_lifecycle_* tests run the host-native producer mode only.  Run
# the same cases again as a GPU without host-native atomics, which keeps the
# timing state in cudaMalloc memory.  The mode list mirrors the one in
# CMakeLists.txt, minus "capacity" and "capacity-destroy-failure": they submit
# requests from the host through submit_for_test /
# submit_without_wait_for_test, and those test helpers return
# HBFSIM_UNSUPPORTED when the GPU is the only producer
# (src/cuda_runtime/context.cpp, enqueue_with_deadline and
# wait_for_completion_for_test).
if(BUILD_TESTING AND TARGET public_cuda_lifecycle_test AND TARGET hbfsim_launch_gate
   AND TARGET hbfsimd)
    set(hbfsim_device_state_lifecycle_modes
        clean timing-unregister daemon-death daemon-after-begin
        unregister-failure register-destroy-race)
    if(HBFSIM_ENABLE_MQSIM)
        list(APPEND hbfsim_device_state_lifecycle_modes
            capacity-destroy-cleanup-failure)
    else()
        list(APPEND hbfsim_device_state_lifecycle_modes capacity-disabled)
    endif()
    # Modes whose destroy completes must also free the timing state; the
    # daemon-loss and cleanup-failure modes quarantine the context, which
    # keeps it allocated on purpose.
    set(hbfsim_device_state_freed_modes
        clean timing-unregister unregister-failure register-destroy-race
        capacity-disabled)
    foreach(mode IN LISTS hbfsim_device_state_lifecycle_modes)
        if(mode IN_LIST hbfsim_device_state_freed_modes)
            set(hbfsim_freed_at_exit 1)
        else()
            set(hbfsim_freed_at_exit 0)
        endif()
        add_test(
            NAME public_cuda_lifecycle_device_state_${mode}
            COMMAND
                "${CMAKE_COMMAND}" -E env
                "HBFSIM_FAKE_CUDA_HOST_NATIVE_ATOMIC=0"
                "HBFSIM_FAKE_CUDA_DEVICE_MEMORY_FREED_AT_EXIT=${hbfsim_freed_at_exit}"
                "LD_PRELOAD=$<TARGET_FILE:hbfsim_launch_gate>"
                "HBFSIM_DAEMON_PATH=$<TARGET_FILE:hbfsimd>"
                "$<TARGET_FILE:public_cuda_lifecycle_test>"
                "${mode}"
                "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/nominal.json"
        )
    endforeach()
endif()
