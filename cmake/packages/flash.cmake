# Detailed HBF geometry of the Comprehensive path.
if(HBFSIM_ENABLE_MQSIM)
    add_executable(flash_geometry_test tests/integration/flash_geometry_test.cpp)
    target_link_libraries(flash_geometry_test PRIVATE hbfsim_core)
    add_test(NAME flash_geometry COMMAND flash_geometry_test)
    set_tests_properties(flash_geometry PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 180)
    # The page tables of a device are built where requests touch them. One stack
    # of 512 GiB, eight stacks, and the largest geometry of the service profiles.
    add_executable(mqsim_memory_test tests/integration/mqsim_memory_test.cpp)
    target_link_libraries(mqsim_memory_test PRIVATE hbfsim_core)
    add_test(NAME mqsim_memory COMMAND mqsim_memory_test
        configs/profiles/arch/a3-flash.json configs/profiles/arch/a4-interleaved.json
        configs/profiles/cd8p-vmem-p50.json)
    set_tests_properties(mqsim_memory PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 300)
endif()
