# SASS recovery

A kernel that ships without PTX (a closed library's cubin, for example) has nothing for the HBF pass to rewrite. SASS recovery disassembles the kernel, lifts the SASS back to PTX with the lifter in `sass/lifter/`, and hands that PTX to the same pass as native PTX.

## Build

```sh
HBFSIM_ENABLE_SASS_LIFTER=ON HBFSIM_CUDA_ROOT=/usr/local/cuda-13.0 ./scripts/bootstrap.sh
cmake --build build
```

The option is off by default. It needs `cargo`; `-DHBFSIM_CARGO_FLAGS=--offline` builds from a filled cargo cache. The lifter lands in `build/sass-lifter/release/hbfsim_sass_recovery_diagnostic`, where `tools/sass_runtime/instrument.py` looks for it.

## Tests

With the option on and ptxas, cuobjdump and fatbinary found, ctest runs:

- `sass_lifter_cargo_test`: the lifter's Rust unit tests.
- `sass_runtime_unit`: the tests in `tools/sass_runtime`; any skipped test fails the run.
- `sass_mixed_instrument`: `tests/integration/test_mixed_instrument.py` through the command line.
- `sass_lifter_oracles`: eight closed-library kernels (cuBLAS gemvx, CUTLASS BF16 GEMM, vLLM RMS norm, PyTorch index select), registered only when `HBFSIM_SASS_ORACLE_RESEARCH_ROOT` and `HBFSIM_SASS_ORACLE_GEMVX_ROOT` name the directories that hold their SASS listings. The listings are not in the repository. `tests/sass/lifter_oracles.json` records, for each kernel, the PTX an earlier lifter produced, why the current output differs from it, and the current output's SHA-256.

The CI workflow `.github/workflows/sass.yml` builds the lifter and runs its Rust tests; the other three need a CUDA build of the HBF pass.

For GPU tests use a fresh build directory. Set `HBFSIM_SASS_LIVE_BPFTIME_DIR` to the patched bpftime build and, optionally, `HBFSIM_SASS_VLLM_CUBIN` to the recorded SM120 vLLM cubin. Run `ctest --test-dir build -R "^sass_.*live$" --output-on-failure`. These tests exercise wide arithmetic, module launches and CUDA Library launches, including unload and reload. The optional vLLM test checks two real normalization entries.

Older test builds put a mock `libcuda.so.1` next to the application libraries. If the loader reports an undefined `cuInit`, use a clean build directory and check the driver search path. Current builds isolate that library under `tests/fake-driver`.

For GPU tests, configure `HBFSIM_SASS_LIVE_BPFTIME_DIR` with the patched bpftime build and build the BPF probe with Clang. Set `HBFSIM_SASS_VLLM_CUBIN` to a recorded sm_120 vLLM image to include its live binding test. Run `ctest --test-dir build -L gpu -R '^sass_' --output-on-failure` to exercise the configured cases, including the CUDA Module and Library APIs.

## Runtime files

```sh
python3 tools/sass_runtime/instrument.py kernels.cubin -o out --runtime-out runtime
```

`--runtime-out` names a new directory and requires the HBF pass plugin (`--pass-library`, default `build/libptxpass_hbf.so`). It holds:

- `<sha256>.recovered.ptx`: the module before instrumentation, named by the SHA-256 of its bytes. Entries recovered from SASS and native entries with inline SASS blocks sit in it beside the native entries of the same input.
- `pass-manifests.jsonl`: one line per recovered kernel, written by the pass plugin when it instruments that module, in the schema the launch gate reads from `HBFSIM_PASS_MANIFEST_PATH`. Its `module_id` is `ptx:sha256:` followed by the file's SHA-256.
- `recovered-variants.json` (schema `hbfsim.sass_recovered_variants.v1`): per recovered kernel its symbol, how it was recovered (`sass` or `inline_sass`), the SHA-256 of the input file, the recovered module and its SHA-256, the lifter's SHA-256, and the parameter layout. For a cubin or fatbin input the original layout comes from the binary's `EIATTR_KPARAM_INFO` and must equal the recovered one (`checked_against_binary`: true). A text listing has no launch ABI, so `original` and `map` are null.

## Limits

- The lifter targets sm_120 and reads `cuobjdump --dump-sass` text.
- `instrument.py` still rejects shared and local memory, unmapped constant-bank reads and the SASS forms listed in `sass_recovery.py`. The research kernels in the oracle list use those forms; they are lifted by the lifter's command line, not by `instrument.py`.
- Inline SASS blocks reject multi-line scoped lowerings other than IADD3 (for example IMAD.HI.U32 with a pair addend) with an error.
- For a recorded binary, the workflow can admit domain or synchronization annotations after a GPU comparison. It rejects unknown lowerings. Strict mode requires exact recovery. See [discovery and binding](#discovery-and-binding-in-the-agent).

## Admission test

Binding requires a successful GPU comparison. By default every byte must match. `tools/sass_runtime/admission.py run` loads the original kernel from its module image and the recovered kernel from its PTX (assembled with ptxas), launches both on the GPU with the same parameter bytes and the same buffer contents, and compares every buffer and 4 KiB of guard bytes on each side, byte for byte. A case (see `tests/sass/admission_cases.json`) holds the packed parameter bytes of one recorded launch, its grid, block and dynamic shared size, and the buffers its pointers referred to (historical base and size); pointers are moved to fresh buffers. Three input sets run by default: two seeds, and one that places every buffer across a 4 GiB virtual-address boundary, so that 64-bit address arithmetic carries out of the low word. The original kernel runs twice per input set; if its two outputs differ the input set is inconclusive.

A case can opt a named BF16 output into a one-ULP tolerance with `"bf16_output_ulps": {"output": 1}`. Replace `output` with the buffer name. Both runs must write the buffer and agree on which elements changed. Values must be finite and have matching signs. Guard regions and all other buffers must still match exactly. The admission report identifies any buffer that used the tolerance.

The recovered kernel gets the original bytes through the parameter byte map of `tools/sass_runtime/param_map.py`. The lifter names a parameter after the 8-byte constant-bank slot it reads (`out` is slot 0, `in` slot 1, `paramN` slot N), but PTX packs two u32 parameters 4 bytes apart: in vLLM `rms_norm_kernel` the parameter the lifter calls `param9` (hidden_size, original offset 0x48) sits at 0x44 of the recovered entry. The map gives each recovered parameter the bytes of its slot.

`admission.decide` admits a kernel only if every input set passed comparison and the lifter either accepted the kernel or gave only reasons the test answers: `REQUIRES_SEMANTIC_PROOF` (BSSY/BSYNC/BAR lowerings) and `DOMAIN_RESTRICTED_REQUIRED`. Any other reason, for example `UPSTREAM_UNSUPPORTED` (an instruction the lifter could not lower), keeps the kernel out even if the bytes matched, because the input sets may not have reached that instruction. An admission holds for the launch domain of the case: grid, block, dynamic shared size and every non-pointer parameter byte that is read. A struct passed by value also carries padding and unused fields with leftover stack contents. The test lists the bytes that the recovered PTX never loads, overwrites them, and runs the original again. If its output does not change, the domain records them as `ignored_ranges` and a launch may differ in them.

`tests/gpu/sass_admission_selftest.py` checks the tool itself with a hand-written kernel: an equivalent recovery passes, one that drops a negative load displacement fails at output offset 0, one that drops the carry passes the two seeds and fails the straddling input set. `tests/sass/run_admission_oracles.py` runs the test on the oracle kernels of `lifter_oracles.json` that have a recorded launch.

## Discovery and binding in the agent

Set `HBFSIM_SASS_DISCOVERY_DIR` to an absolute directory. The agent saves each 64-bit cubin or fatbin containing a cubin once as `<sha256>.bin`. A mixed fatbin can contain PTX for some entries and only SASS for others. The agent keeps the whole image so the digest identifies the exact input. PTX-only images are skipped. With `HBFSIM_SASS_RECORD_LAUNCHES=1` it also writes `launches.jsonl`: one line per launch of a kernel from such an image, with grid, block, dynamic shared size, parameter bytes and what ran (`recovered`, `ptx`, `original`, `unbound`, `outside_domain` or `refused`). Admission cases can be built from these lines.

The agent tracks `cuModuleLoadData`, `cuModuleLoadDataEx`, `cuModuleLoadFatBinary` and `cuLibraryLoadData`. The discovery log records distinct images, kernel lookups and unmodeled launches. Looking up a kernel does not establish that the program launched it.

With `HBFSIM_ENABLE_SASS_LIFTER=1` and `HBFSIM_SASS_RECOVERED_MANIFEST=<recovered-variants.json>`, the agent matches the image SHA-256 and kernel symbol. It resolves `cuLibraryGetKernel` handles when the application calls `cuKernelGetFunction` or launches the handle directly in the current context. It also tracks functions obtained through `cuLibraryGetModule` and `cuModuleGetFunction`. Successful unload retires the corresponding handles and aliases.

Only an admitted variant enters the HBF pass and the launch gate. For `cuLaunchKernel` and `cuLaunchKernelEx`, the agent checks the launch domain and repacks parameters using the admitted byte map. A domain mismatch is refused, except under `HBFSIM_INSTRUMENTATION_POLICY=partial` without Capacity ranges: then the original kernel runs, and the launch is recorded as not modeled. The launch gate accepts bindings only while a timing session is open; a kernel looked up earlier is bound at its first launch after that. Without an admitted variant, auto mode retains native execution and strict mode can refuse an unmodeled HBF access. The adjacent `bindings.jsonl` records binding outcomes and domain refusals.

`scripts/run_with_bpftime.sh` requires, for either variable, an agent that exports `hbfsim_sass_recovered_binding_abi_v1` (built from the current patch series), and for the switch a readable absolute manifest path.

## One command

```sh
scripts/sass_workflow.py all --work DIR --cases CASES.json -- program [args ...]
```

The workflow discovers images, recovers PTX, checks recorded launch cases on the GPU, stages the variants and runs the program with binding enabled. The `modeled_launches` field counts modeled gate decisions. A launch checked at both the original and the patched function can produce two decisions.

The following GPU test loads a cubin without PTX, checks strict refusal and native fallback, and verifies the output and HBF requests across an unload and reload. It exercises a private driver lookup of `cuLaunchKernel` with a direct kernel handle and an explicit `cuKernelGetFunction` followed by `cuLaunchKernelEx`. Omit `--library` for the original Module API test.

```sh
python3 tests/gpu/sass_cubin_only_live_test.py --library \
  --build-dir "$HBFSIM_BUILD_DIR" --bpftime-build-dir "$HBFSIM_BPFTIME_BUILD_DIR" \
  --work "$(mktemp -d)"
```
