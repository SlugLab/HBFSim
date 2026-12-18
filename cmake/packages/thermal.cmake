# Thermal observer interface and its default implementation (src/eq3_thermal),
# built as part of the main tree. With MQSim, hbfsimd links the thermal hook:
# when HBFSIM_THERMAL_CONFIG names a configuration file, the daemon reports
# every MQSim page read and program to the observer and applies the derating
# policy to later arrivals. Without that variable the daemon is unchanged.
option(HBFSIM_ENABLE_THERMAL
    "Build the thermal observer library and link its hook into hbfsimd" ON)

if(HBFSIM_ENABLE_THERMAL)
    # The subproject registers hbfsim_eq3_thermal_tests, hbfsim_eq3_observer_tests
    # and hbfsim_eq3_cpu_service_tests with the top-level ctest.
    add_subdirectory(src/eq3_thermal)
    if(BUILD_TESTING)
        add_executable(hbfsim_eq3_derating_tests tests/eq3_thermal/derating_tests.cpp)
        target_include_directories(hbfsim_eq3_derating_tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_compile_features(hbfsim_eq3_derating_tests PRIVATE cxx_std_20)
        add_test(NAME hbfsim_eq3_derating_tests COMMAND hbfsim_eq3_derating_tests)
    endif()

    if(HBFSIM_ENABLE_MQSIM)
        target_sources(hbfsimd PRIVATE src/host_service/thermal_hook.cpp)
        target_link_libraries(hbfsimd PRIVATE hbfsim_eq3_observer)
        target_include_directories(hbfsimd PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
        target_compile_definitions(hbfsimd PRIVATE HBFSIM_ENABLE_THERMAL_HOOK=1)

        if(BUILD_TESTING)
            # The adapter test of the subproject needs prebuilt archives when built
            # alone; in the main tree it links the core library directly.
            add_executable(hbfsim_eq3_mqsim_observer_tests
                tests/eq3_thermal/mqsim_observer_tests.cpp)
            target_link_libraries(hbfsim_eq3_mqsim_observer_tests
                PRIVATE hbfsim_eq3_observer hbfsim_core)
            add_test(NAME hbfsim_eq3_mqsim_observer_tests
                COMMAND hbfsim_eq3_mqsim_observer_tests
                    "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/nominal.json")

            add_executable(thermal_daemon_test
                tests/integration/thermal_daemon_test.cpp)
            target_link_libraries(thermal_daemon_test PRIVATE hbfsim_core)
            target_include_directories(thermal_daemon_test PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
            add_dependencies(thermal_daemon_test hbfsimd)
            add_test(
                NAME thermal_daemon
                COMMAND thermal_daemon_test "$<TARGET_FILE:hbfsimd>"
                    "${CMAKE_CURRENT_SOURCE_DIR}/configs/eq3_thermal/daemon_default.json"
                    "${CMAKE_CURRENT_SOURCE_DIR}/configs/profiles/nominal.json"
            )
            set_tests_properties(thermal_daemon PROPERTIES
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 120)
        endif()
    endif()
endif()
