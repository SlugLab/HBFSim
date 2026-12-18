# Test tiers (docs/perf/fastpath.md).  Every test carries exactly one of
#   tier-fast     needed by the FAST path (real GPU execution, modeled HBF delay
#                 only): core runtime, PTX pass, launch gate, device helper ABI,
#                 bpftime agent patches, harness;
#   tier-complex  needs or exercises MQSim, timing futures, the SASS lifter,
#                 thermal, UCIe, TMA, capacity mode (range mode 2, VMM, backing
#                 store, HBM cache), the reference timing model, prefetch or the
#                 eval-delay / trace-replay paths;
# and tier-native is added (with tier-fast) to tests whose subject is the
# uninstrumented baseline and its records.  A test whose name matches none of
# the complex patterns below is tier-fast: a new complex test must extend the
# list.  tier_labels checks that every test has exactly one tier.
# Included last (name order), after every package has added its tests.
set(HBFSIM_TIER_COMPLEX_PATTERNS
    "^mqsim_" "^timing_future_" "^ucie_" "^sass_" "^bpftime_sass_"
    "^tma_" "^ptx_tma_" "^tensormap_" "^device_tensormap_" "^async_object_analysis$"
    "^capacity_" "^public_cuda_lifecycle_(device_state_)?capacity" "^backing_store$"
    "^hbm_cache$" "^vmm$" "^device_ordering_reference$"
    "^thermal" "^hbfsim_eq3_"
    "^prefetch_" "^eval_" "^storage_arrival_conversion$" "^concurrent_trace_timing$"
    "^trace_timing$" "^trace_replay_timing$"
    # Asserts the capacity-media capability bit, which only an MQSim build
    # publishes (see the comment at the top of tests/cpu/wait_mode_context_test.cpp).
    "^wait_mode_context$")
set(HBFSIM_TIER_NATIVE_TESTS fastpath_run_tiers)

if(BUILD_TESTING AND HBFSIM_PYTHON3_EXECUTABLE)
    add_test(NAME fastpath_run_tiers
        COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/perf/fastpath/test_run_tiers.py" -v)
    add_test(NAME tier_labels
        COMMAND "${HBFSIM_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/perf/fastpath/check_tier_labels.py"
            "${CMAKE_CTEST_COMMAND}" "${CMAKE_BINARY_DIR}")
endif()

function(hbfsim_tier_of test result)
    set(tier tier-fast)
    foreach(pattern IN LISTS HBFSIM_TIER_COMPLEX_PATTERNS)
        if(test MATCHES "${pattern}")
            set(tier tier-complex)
            break()
        endif()
    endforeach()
    if(test IN_LIST HBFSIM_TIER_NATIVE_TESTS)
        list(APPEND tier tier-native)
    endif()
    set(${result} "${tier}" PARENT_SCOPE)
endfunction()

get_property(hbfsim_tier_tests DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY TESTS)
foreach(hbfsim_tier_test IN LISTS hbfsim_tier_tests)
    hbfsim_tier_of("${hbfsim_tier_test}" hbfsim_tier)
    set_property(TEST "${hbfsim_tier_test}" APPEND PROPERTY LABELS ${hbfsim_tier})
endforeach()

# Tests registered in subdirectories (benchmarks/cuda, src/eq3_thermal, ...):
# labelling them from here needs set_property(TEST ... DIRECTORY), CMake 3.28.
set(hbfsim_tier_dirs "")
get_property(hbfsim_tier_pending DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY SUBDIRECTORIES)
while(hbfsim_tier_pending)
    list(POP_FRONT hbfsim_tier_pending hbfsim_tier_dir)
    list(APPEND hbfsim_tier_dirs "${hbfsim_tier_dir}")
    get_property(hbfsim_tier_children DIRECTORY "${hbfsim_tier_dir}" PROPERTY SUBDIRECTORIES)
    list(APPEND hbfsim_tier_pending ${hbfsim_tier_children})
endwhile()
foreach(hbfsim_tier_dir IN LISTS hbfsim_tier_dirs)
    get_property(hbfsim_tier_tests DIRECTORY "${hbfsim_tier_dir}" PROPERTY TESTS)
    if(hbfsim_tier_tests AND CMAKE_VERSION VERSION_LESS 3.28)
        message(WARNING "CMake < 3.28: tests in ${hbfsim_tier_dir} get no tier label")
        continue()
    endif()
    foreach(hbfsim_tier_test IN LISTS hbfsim_tier_tests)
        get_property(hbfsim_tier_labels TEST "${hbfsim_tier_test}"
            DIRECTORY "${hbfsim_tier_dir}" PROPERTY LABELS)
        if(hbfsim_tier_labels MATCHES "tier-")
            continue()   # labelled where it is defined
        endif()
        hbfsim_tier_of("${hbfsim_tier_test}" hbfsim_tier)
        set_property(TEST "${hbfsim_tier_test}" DIRECTORY "${hbfsim_tier_dir}"
            APPEND PROPERTY LABELS ${hbfsim_tier})
    endforeach()
endforeach()
