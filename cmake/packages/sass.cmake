# SASS-to-PTX lifter (sass/lifter) and the SASS recovery tests.
option(HBFSIM_ENABLE_SASS_LIFTER
    "Build the SASS-to-PTX lifter with cargo and register the SASS recovery tests" OFF)
set(HBFSIM_CARGO_FLAGS "" CACHE STRING
    "Extra arguments for cargo when building the lifter, for example --offline")
set(HBFSIM_SASS_ORACLE_RESEARCH_ROOT "" CACHE PATH
    "Directory holding the research SASS listings named in tests/sass/lifter_oracles.json")
set(HBFSIM_SASS_ORACLE_GEMVX_ROOT "" CACHE PATH
    "Directory holding the cuBLAS gemvx SASS listings named in tests/sass/lifter_oracles.json")

# Runs without Rust: a fake cargo/rustc pair checks how the lifter is built.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME sass_cmake_toolchain
        COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_sass_cmake_toolchain.py")
endif()

if(HBFSIM_ENABLE_SASS_LIFTER)
    find_program(HBFSIM_CARGO cargo HINTS "$ENV{CARGO_HOME}/bin" "$ENV{HOME}/.cargo/bin")
    if(NOT HBFSIM_CARGO)
        message(FATAL_ERROR
            "HBFSIM_ENABLE_SASS_LIFTER=ON needs cargo: install Rust, or set HBFSIM_CARGO "
            "to the cargo executable, or configure with -DHBFSIM_ENABLE_SASS_LIFTER=OFF")
    endif()

    # cargo runs rustc from PATH. cargo is often found through the hints above
    # while its directory is not on PATH (a non-interactive shell), so every
    # cargo command runs with that directory first on PATH and RUSTC set to the
    # rustc next to it when there is one.
    get_filename_component(_sass_cargo_dir "${HBFSIM_CARGO}" DIRECTORY)
    set(_sass_cargo_env "PATH=${_sass_cargo_dir}:$ENV{PATH}")
    if(EXISTS "${_sass_cargo_dir}/rustc")
        list(APPEND _sass_cargo_env "RUSTC=${_sass_cargo_dir}/rustc")
    endif()

    set(_sass_crate "${CMAKE_CURRENT_SOURCE_DIR}/sass/lifter")
    set(_sass_target_dir "${CMAKE_BINARY_DIR}/sass-lifter")
    # tools/sass_runtime/instrument.py looks for the lifter at this path.
    set(HBFSIM_SASS_LIFTER_EXECUTABLE
        "${_sass_target_dir}/release/hbfsim_sass_recovery_diagnostic")
    file(GLOB_RECURSE _sass_sources CONFIGURE_DEPENDS "${_sass_crate}/src/*.rs")
    separate_arguments(_sass_cargo_flags UNIX_COMMAND "${HBFSIM_CARGO_FLAGS}")
    add_custom_command(
        OUTPUT "${HBFSIM_SASS_LIFTER_EXECUTABLE}"
        COMMAND "${CMAKE_COMMAND}" -E env ${_sass_cargo_env}
                "${HBFSIM_CARGO}" build --locked --release ${_sass_cargo_flags}
                --manifest-path "${_sass_crate}/Cargo.toml"
                --bin hbfsim_sass_recovery_diagnostic
                --target-dir "${_sass_target_dir}"
        COMMAND "${CMAKE_COMMAND}" -E touch "${HBFSIM_SASS_LIFTER_EXECUTABLE}"
        DEPENDS ${_sass_sources} "${_sass_crate}/Cargo.toml" "${_sass_crate}/Cargo.lock"
        COMMENT "Building the SASS-to-PTX lifter with cargo"
        USES_TERMINAL
        VERBATIM
    )
    add_custom_target(hbfsim_sass_lifter ALL DEPENDS "${HBFSIM_SASS_LIFTER_EXECUTABLE}")

    set(_sass_tool_hints)
    if(CUDAToolkit_BIN_DIR)
        list(APPEND _sass_tool_hints "${CUDAToolkit_BIN_DIR}")
    endif()
    if(DEFINED ENV{HBFSIM_CUDA_ROOT})
        list(APPEND _sass_tool_hints "$ENV{HBFSIM_CUDA_ROOT}/bin")
    endif()
    find_program(HBFSIM_PTXAS ptxas HINTS ${_sass_tool_hints})
    find_program(HBFSIM_CUOBJDUMP cuobjdump HINTS ${_sass_tool_hints})
    find_program(HBFSIM_FATBINARY fatbinary HINTS ${_sass_tool_hints})
    find_package(Python3 COMPONENTS Interpreter)

    if(NOT HBFSIM_PTXAS OR NOT HBFSIM_CUOBJDUMP OR NOT HBFSIM_FATBINARY OR NOT Python3_Interpreter_FOUND)
        message(WARNING
            "SASS recovery tests are not registered: they need ptxas, cuobjdump, fatbinary "
            "and python3 (found: '${HBFSIM_PTXAS}' '${HBFSIM_CUOBJDUMP}' '${HBFSIM_FATBINARY}' "
            "'${Python3_EXECUTABLE}'). Set HBFSIM_CUDA_ROOT or CUDAToolkit_ROOT.")
    else()
        get_filename_component(_sass_cuda_bin "${HBFSIM_PTXAS}" DIRECTORY)
        add_test(
            NAME sass_lifter_cargo_test
            COMMAND "${CMAKE_COMMAND}" -E env "HBFSIM_PTXAS=${HBFSIM_PTXAS}" ${_sass_cargo_env}
                    "${HBFSIM_CARGO}" test --locked --release ${_sass_cargo_flags}
                    --manifest-path "${_sass_crate}/Cargo.toml"
                    # cargo test may relink the binary while parallel tests check its digest.
                    --target-dir "${_sass_target_dir}-tests"
        )
        if(TARGET ptxpass_hbf AND TARGET ptxpass_hbf_plugin)
            add_test(
                NAME sass_runtime_unit
                COMMAND "${CMAKE_COMMAND}" -E env
                        "HBFSIM_SASS_LIFTER=${HBFSIM_SASS_LIFTER_EXECUTABLE}"
                        "HBFSIM_BUILD_DIR=${CMAKE_BINARY_DIR}"
                        "PATH=${_sass_cuda_bin}:$ENV{PATH}"
                        "${Python3_EXECUTABLE}" -B
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/sass/run_unittests_strict.py"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tools/sass_runtime"
            )
            add_test(
                NAME sass_mixed_instrument
                COMMAND "${Python3_EXECUTABLE}" -B
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_mixed_instrument.py"
                        --ptxpass "$<TARGET_FILE:ptxpass_hbf>"
                        --lifter "${HBFSIM_SASS_LIFTER_EXECUTABLE}"
                        --ptxas "${HBFSIM_PTXAS}" --cuobjdump "${HBFSIM_CUOBJDUMP}"
            )
            add_test(
                NAME sass_workflow_steps
                COMMAND "${CMAKE_COMMAND}" -E env
                        "HBFSIM_BUILD_DIR=${CMAKE_BINARY_DIR}"
                        "PATH=${_sass_cuda_bin}:$ENV{PATH}"
                        "${Python3_EXECUTABLE}" -B
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_sass_workflow_steps.py"
            )
        else()
            message(WARNING "sass_runtime_unit and sass_mixed_instrument need the ptxpass_hbf targets")
        endif()
        if(HBFSIM_SASS_ORACLE_RESEARCH_ROOT OR HBFSIM_SASS_ORACLE_GEMVX_ROOT)
            if(NOT HBFSIM_SASS_ORACLE_RESEARCH_ROOT OR NOT HBFSIM_SASS_ORACLE_GEMVX_ROOT)
                message(FATAL_ERROR "set both HBFSIM_SASS_ORACLE_RESEARCH_ROOT and HBFSIM_SASS_ORACLE_GEMVX_ROOT, or neither")
            endif()
            add_test(
                NAME sass_lifter_oracles
                COMMAND "${CMAKE_COMMAND}" -E env
                        "HBFSIM_SASS_ORACLE_RESEARCH_ROOT=${HBFSIM_SASS_ORACLE_RESEARCH_ROOT}"
                        "HBFSIM_SASS_ORACLE_GEMVX_ROOT=${HBFSIM_SASS_ORACLE_GEMVX_ROOT}"
                        "${Python3_EXECUTABLE}" -B
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/sass/run_unittests_strict.py"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/sass"
            )
            set_tests_properties(sass_lifter_oracles PROPERTIES
                ENVIRONMENT "HBFSIM_SASS_LIFTER=${HBFSIM_SASS_LIFTER_EXECUTABLE}")
        endif()
    endif()
endif()
