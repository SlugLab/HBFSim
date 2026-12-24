option(HBFSIM_ENABLE_PIM_POOL "Build experimental expert command replay and live adapters" OFF)
if(HBFSIM_ENABLE_PIM_POOL)
  add_executable(hbfsim_pim_replay experiments/pim_pool/replay.cpp)
  add_executable(pim_pool_test tests/cpu/pim_pool_test.cpp)
  add_executable(pim_node_test tests/cpu/pim_node_test.cpp)
  add_executable(hbfsim_pim_cluster experiments/pim_pool/cluster.cpp)
  add_executable(pim_cluster_test tests/cpu/pim_cluster_test.cpp)
  add_library(hbfpim SHARED src/pim/live.cpp)
  foreach(t hbfsim_pim_replay pim_pool_test pim_node_test hbfsim_pim_cluster
      pim_cluster_test hbfpim)
    target_include_directories(${t} PRIVATE "${PROJECT_SOURCE_DIR}/include")
    target_compile_features(${t} PRIVATE cxx_std_20)
  endforeach()
  add_test(NAME pim_pool COMMAND pim_pool_test)
  add_test(NAME pim_node COMMAND pim_node_test)
  add_test(NAME pim_cluster COMMAND pim_cluster_test)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  foreach(test pim_live pim_rpc)
    add_test(NAME ${test} COMMAND "${CMAKE_COMMAND}" -E env
      "HBFPIM_LIB=$<TARGET_FILE:hbfpim>" "PYTHONPATH=${PROJECT_SOURCE_DIR}/adapters"
      "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/cpu/${test}_test.py")
  endforeach()
  add_test(NAME pim_cluster_cli COMMAND "${CMAKE_COMMAND}" -E env
    "PIM_CLUSTER=$<TARGET_FILE:hbfsim_pim_cluster>"
    "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/cpu/pim_cluster_cli_test.py")
  add_test(NAME pim_requests COMMAND
    "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/cpu/pim_requests_test.py")
endif()
