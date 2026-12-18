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
- Binding recovered kernels at launch is not part of this step.
## Admission test

A recovered kernel is bound in place of the original only after it produced the same bytes. `tools/sass_runtime/admission.py run` loads the original kernel from its module image and the recovered kernel from its PTX (assembled with ptxas), launches both on the GPU with the same parameter bytes and the same buffer contents, and compares every buffer and 4 KiB of guard bytes on each side, byte for byte. A case (see `tests/sass/admission_cases.json`) holds the packed parameter bytes of one recorded launch, its grid, block and dynamic shared size, and the buffers its pointers referred to (historical base and size); pointers are moved to fresh buffers. Three input sets run by default: two seeds, and one that places every buffer across a 4 GiB virtual-address boundary, so that 64-bit address arithmetic carries out of the low word. The original kernel runs twice per input set; if its two outputs differ the input set is inconclusive.

The recovered kernel gets the original bytes through the parameter byte map of `tools/sass_runtime/param_map.py`. The lifter names a parameter after the 8-byte constant-bank slot it reads (`out` is slot 0, `in` slot 1, `paramN` slot N), but PTX packs two u32 parameters 4 bytes apart: in vLLM `rms_norm_kernel` the parameter the lifter calls `param9` (hidden_size, original offset 0x48) sits at 0x44 of the recovered entry. The map gives each recovered parameter the bytes of its slot.

`admission.decide` admits a kernel only if every input set was byte-equal and the lifter either accepted the kernel or gave only reasons the test answers: `REQUIRES_SEMANTIC_PROOF` (BSSY/BSYNC/BAR lowerings) and `DOMAIN_RESTRICTED_REQUIRED`. Any other reason, for example `UPSTREAM_UNSUPPORTED` (an instruction the lifter could not lower), keeps the kernel out even if the bytes matched, because the input sets may not have reached that instruction. An admission holds for the launch domain of the case: grid, block, dynamic shared size and every non-pointer parameter byte.

`tests/gpu/sass_admission_selftest.py` checks the tool itself with a hand-written kernel: an equivalent recovery passes, one that drops a negative load displacement fails at output offset 0, one that drops the carry passes the two seeds and fails the straddling input set. `tests/sass/run_admission_oracles.py` runs the test on the oracle kernels of `lifter_oracles.json` that have a recorded launch.

## Discovery and binding in the agent

`patches/bpftime/0006-sass-discovery-and-recovered-binding.patch` adds to the agent:

- `HBFSIM_SASS_DISCOVERY_DIR=<absolute dir>`: module images loaded with `cuModuleLoadData`, `cuModuleLoadDataEx` or `cuModuleLoadFatBinary` that carry no PTX (a 64-bit ELF cubin, or a fatbin without a PTX member) are saved once as `<sha256>.bin`; `discovery.jsonl` gets one line per image, per (kernel, image) looked up with `cuModuleGetFunction`, and per (kernel, image) launched without a recovered binding.
- `HBFSIM_ENABLE_SASS_LIFTER=1` with `HBFSIM_SASS_RECOVERED_MANIFEST=<recovered-variants.json>`: at the first `cuModuleGetFunction` of a kernel from such an image, the agent looks up (kernel symbol, image SHA-256). A variant whose admission passed is loaded through the native PTX path (HBF pass, compile, load inside the launch gate's module-load transaction) and bound to the original function with the exact alias the gate approves. At each `cuLaunchKernel` the original parameters are packed with the original layout and the recovered kernel receives them through the byte map; a launch outside the admitted domains is refused. `bindings.jsonl` next to the manifest records `bound`, `not_bound`, `bind_failed` and `refused_outside_domain`, with source `sass_recovered`.

`scripts/run_with_bpftime.sh` requires, for either variable, an agent that exports `hbfsim_sass_recovered_binding_abi_v1` (built from the current patch series), and for the switch a readable absolute manifest path.

## One command

```sh
scripts/sass_workflow.py all --work DIR --cases CASES.json -- program [args ...]
```

runs discovery, recovery (`instrument.py --runtime-out` per saved image), the admission test for every recovered kernel with a recorded launch in `CASES.json`, staging, and the timed run with the switch on; it prints the numbers of kernels discovered, recovered, admitted and bound and of modeled launches. The admission step needs the GPU. `tests/gpu/sass_cubin_only_live_test.py` runs it on a kernel that the build assembles from `tests/gpu/sass_cubin_only_kernel.ptx` into a cubin, and checks that with the switch off and the strict policy the launch is not modeled, and with the workflow it is bound, modeled and byte-equal to the native run.
