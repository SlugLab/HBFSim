# Read-latency provider of FAST settle mode (include/hbfsim/fast_latency.hpp):
# CPU tests of the accumulator packing, page classes, fixed and model entries,
# the double-buffered table update and the time-varying sources.
add_executable(fast_latency_test tests/cpu/fast_latency_test.cpp)
target_include_directories(fast_latency_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
target_compile_features(fast_latency_test PRIVATE cxx_std_20)
add_test(NAME fast_latency COMMAND fast_latency_test)

# The profile pool key read_latency_provider (parsed by src/profile/profile.cpp).
add_executable(fast_latency_profile_test tests/cpu/fast_latency_profile_test.cpp)
target_link_libraries(fast_latency_profile_test PRIVATE hbfsim_core)
target_include_directories(fast_latency_profile_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bpftime/third_party")
add_test(NAME fast_latency_profile COMMAND fast_latency_profile_test)
