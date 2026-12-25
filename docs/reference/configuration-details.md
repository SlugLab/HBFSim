# Configuration details

These notes accompany the build options table in the [README](../../README.md#configuration):
how build options are passed, every run-time environment variable, the profiles, and the
current scope.

## How the build options are passed

`scripts/bootstrap.sh` reads `HBFSIM_ENABLE_CUDA`, `HBFSIM_ENABLE_MQSIM`,
`HBFSIM_ENABLE_LLM_TESTS` and `HBFSIM_ENABLE_SASS_LIFTER` from the environment and forwards
them to CMake. Set the other options with `cmake -D...`. Test and diagnostic switches are in
[CMakeLists.txt](../../CMakeLists.txt) and [cmake/packages](../../cmake/packages).

`HBFSIM_ENABLE_SASS_LIFTER` has two meanings. For `bootstrap.sh` and CMake it builds the
lifter (`ON`/`OFF`). For a run it binds recovered kernels (`1`/`0`); see the
[SASS table](#sass-recovery) below.

[EQ3](../eq3_thermal/README.md) is an optional module. The thermal interface of the daemon is
described in [Thermal interface in the daemon](thermal.md).

## Run-time options

The tables list the environment variables that the runtime, the PTX pass, the daemon, the
patched bpftime agent, the adapters and the scripts read. "Unset" means that the feature is
off or that the text in the Effect column applies.

Two moments matter. The PTX pass reads its variables when it rewrites a module, and the
runtime reads its own when a context is created. Set all of them before the application
starts and keep them fixed for the process. A module that was rewritten earlier (staged
Triton PTX, a module cache) keeps the settings of that time.

### Model and placement

| Variable | Default | Effect | Details |
|---|---|---|---|
| `HBFSIM_PLACEMENT` | unset; `scripts/deploy.sh`: all five | Placement by name, short word or letter. The launchers resolve it to a profile and set `HBFSIM_FAST_PROFILE`. The launch gate also reads it to admit split tensors of `side-by-side` and `interleaved` | [placements](placements.md) |
| `HBFSIM_FAST_PROFILE` | unset | Profile the PTX pass builds the kernels for. Without it the pass uses the per-access helper | [settle](../perf/fast-settle.md) |
| `HBFSIM_ARCH_CONFIG` | unset | vLLM: JSON file with the placement and prefetch policy | [vLLM](../../adapters/vllm/README.md) |
| `HBFSIM_COMPREHENSIVE_RATIO` | unset | Hybrid: share of the timing requests sent to MQSim, 0 to 1. Setting it selects the per-access helper. Any other timing model refuses it | [hybrid](hybrid.md) |
| `HBFSIM_HYBRID_SEED` | 0 | Hybrid: first phase of the request selection. Refused without a ratio | [hybrid](hybrid.md) |
| `HBFSIM_COMPREHENSIVE_MERGE` | `off` | `launch_page`: Hybrid and Comprehensive send one request per page and launch | [hybrid](hybrid.md) |
| `HBFSIM_COMPREHENSIVE_CLOCK` | `free` | `live`: MQSim follows the GPU clock, which predicts the time on a device slower than the host ([hybrid](hybrid.md#predict-the-time-on-a-slow-device)). `scaled`: MQSim follows the GPU clock `time_scale` times slower, which separates device time from the cost of the host | [hybrid](hybrid.md#device-time-without-the-cost-of-the-host) |
| `HBFSIM_HBF_WAIT_MODE` | `nominal` | `zero_injected`: do all bookkeeping but never wait. This is the control run for the simulation cost | [timing modes](../perf/fast-timing-modes.md) |
| `HBFSIM_THERMAL_CONFIG` | unset | Thermal configuration of the daemon (MQSim path only) | [thermal](thermal.md) |

### Fast timing

| Variable | Default | Effect | Details |
|---|---|---|---|
| `HBFSIM_FAST_IMPL` | unset (`auto`) | `auto`: settle modules if the profile allows them, else the helper. `settle` forces them. `helper` or `per-access` selects the older call per access | [settle](../perf/fast-settle.md) |
| `HBFSIM_FAST_CONSUME` | unset | Unset: wait in the kernel at the first use of a page; what this does not cover gets the computed stall. `wait` or `1`: the same, with the consume-point wait as fallback. `slack`: computed stall after the kernel. `settle` or `0`: settle rule after the kernel | [timing modes](../perf/fast-timing-modes.md) |
| `HBFSIM_FAST_LOAD_WAIT` | `each` | `each`: the first use of an ordinary load waits for that load, and a forward branch waits for none. `together`: the first use of any pending load, or a branch, waits for all of them | [timing modes](../perf/fast-timing-modes.md#ordinary-loads-together-or-each-on-its-own) |
| `HBFSIM_FAST_COPY_CLAIMS` | unset | `exposed`: on a pool with one queue, the deadline of a `cp.async` group moves by the time its page claims hold the warp back, as on other pools | [timing modes](../perf/fast-timing-modes.md#the-in-kernel-wait-default) |
| `HBFSIM_FAST_BANKS` | on | `0`: no bank queues. They exist for a single pool of kind `hbf` that the L2 caches | [flash](flash-geometry.md) |
| `HBFSIM_FAST_FLASH` | off | `1`: build kernels for the flash effects set with `hbfsim_flash_configure`; replaces the bank queues | [flash](flash-geometry.md) |
| `HBFSIM_FAST_LATENCY_PROVIDER` | from the configuration, else `fixed` | `fixed` or `model`: one read latency, or one per page class | [settle](../perf/fast-settle.md) |
| `HBFSIM_FAST_LATENCY_CONFIG` | the profile's `read_latency_provider` | JSON file of the latency provider | [settle](../perf/fast-settle.md) |
| `HBFSIM_FAST_REFETCH` | off | `measure`: charge pages that a launch reads from memory again | [timing modes](../perf/fast-timing-modes.md) |
| `HBFSIM_FAST_REFETCH_TABLE` | unset | Table of measured bytes for `HBFSIM_FAST_REFETCH` | [timing modes](../perf/fast-timing-modes.md) |
| `HBFSIM_HBF_L2_PRIORITY` | profile key `hbf_l2_priority`, else `unchanged` | `unchanged`, `normal`, `first` or `last`: L2 eviction priority of HBF loads | [timing modes](../perf/fast-timing-modes.md) |
| `HBFSIM_DEVICE_CC` | asked from the driver | `major.minor` of the GPU, for the L2 hint on copies | [timing modes](../perf/fast-timing-modes.md) |
| `HBFSIM_FAST_ACCESS_COUNT` | off | `1`: count loads in kernels with the in-kernel wait. `run_timing.sh --request-accounting` sets it | [timing modes](../perf/fast-timing-modes.md) |
| `HBFSIM_FAST_SERIAL_KERNEL` | unset | With `HBFSIM_FAST_CONSUME=settle`: entry name of a kernel that is one chain of dependent reads | [timing modes](../perf/fast-timing-modes.md) |
| `HBFSIM_FAST_SETTLE_MODE` | `apply` | `accumulate`: record the delay after the kernel, do not wait for it | [settle](../perf/fast-settle.md) |
| `HBFSIM_FAST_WAIT_CAP_NS` | no cap | Upper limit of the wait after the kernel, in ns | [timing modes](../perf/fast-timing-modes.md) |
| `HBFSIM_FAST_PREFILTER` | off | `1` or `2`: inline check before the helper call. Ignored in settle modules | [pre-filter](../perf/fastpath-prefilter.md) |
| `HBFSIM_FAST_BLOCK_FREQUENCY` | on with driver 580 or later | `0` or `1`: emit PTX block frequency hints with the in-kernel wait | [source](../../include/hbfsim/device_cc.hpp) |
| `HBFSIM_PTXAS` | `ptxas` found at build time; tools: `ptxas` on `PATH` | `ptxas` that reports the native register counts to the pass; `off` skips this. The SASS tools use the same variable | [settle](../perf/fast-settle.md) |

### Capacity and shared pool

| Variable | Default | Effect | Details |
|---|---|---|---|
| `HBFSIM_CAPACITY` | off | `1`: read-only file ranges are served on the GPU by the Fast path | [capacity](capacity-fast.md) |
| `HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS` | off | `1`: strict accounting of owed page programs on the reference path; needs a request timeout | [CPU build](../build/cpu-build-and-tests.md#correctness-fixes-that-are-on-by-default) |
| `HBFSIM_SHARED_POOL` | unset; required by `a5-hbf-pool` | Absolute path of the link shared by all clients of the pool. Any other profile refuses it | [shared pool](../perf/shared-hbf-pool.md) |
| `HBFSIM_SHARED_POOL_TRANSPORT` | `file` | `unix`: the path is a socket of `hbfsim_pool_broker` | [shared pool](../perf/shared-hbf-pool.md) |

### Launch gate and reports

| Variable | Default | Effect | Details |
|---|---|---|---|
| `HBFSIM_INSTRUMENTATION_POLICY` | `auto` | `strict`: refuse launches that would read registered memory without being modeled | [workflow](../../adapters/vllm/AUTO_PTX_WORKFLOW.md) |
| `HBFSIM_COVERAGE_PATH` | `coverage.json`; vLLM: `coverage.jsonl` | File with one record per launch decision | [launch cost](../perf/launch-overhead.md) |
| `HBFSIM_COVERAGE_SYNC` | `buffered` | `record`: sync the file to disk after every record | [launch cost](../perf/launch-overhead.md) |
| `HBFSIM_COVERAGE_FLUSH_RECORDS` | 1024 | Buffered mode: records between two syncs | [launch cost](../perf/launch-overhead.md) |
| `HBFSIM_COVERAGE_FLUSH_MS` | 200 | Buffered mode: longest time between two syncs, in ms | [launch cost](../perf/launch-overhead.md) |
| `HBFSIM_PASS_MANIFEST_PATH` | `hbfsim-pass-manifests.jsonl`; vLLM: `pass-manifests.jsonl` | What the pass did to each module. Without the launchers there is no default: the pass writes and the gate reads nothing | [timing modes](../perf/fast-timing-modes.md) |
| `HBFSIM_PRESTAGED_PASS_MANIFEST_PATH` | unset; set by `run_timing.sh` | Manifest of modules rewritten before the run | [launcher](../../scripts/run_with_bpftime.sh) |
| `HBFSIM_DAEMON_PATH` | `hbfsimd` on `PATH` | Daemon that a context starts | [vLLM](../../adapters/vllm/README.md) |

### bpftime agent

| Variable | Default | Effect | Details |
|---|---|---|---|
| `HBFSIM_MODULE_CACHE_DIR` | unset; `run_timing.sh`: `$HBFSIM_VLLM_CACHE/modules` | Absolute directory for compiled modules. An empty value turns the vLLM default off | [agent](../build/bpftime-agent.md) |
| `HBFSIM_NVPTX_MAX_REGISTERS` | unset | Register limit for the PTX compiler, 1 to 255 | [patch](../../patches/bpftime/0002-supported-weights-from-ec26.patch) |
| `HBFSIM_NVPTX_OPT_LEVEL` | 3 | Optimization level of the PTX compiler, 0 to 3 | [patch](../../patches/bpftime/0002-supported-weights-from-ec26.patch) |
| `HBFSIM_NVPTX_OPT_LEVEL_BY_RAW_SHA256` | unset | The same for single modules: `sha256=level,...` | [patch](../../patches/bpftime/0002-supported-weights-from-ec26.patch) |
| `HBFSIM_NATIVE_BINDING_MANIFEST_PATH` | unset | Manifest that binds kernels of libraries by their identity | [agent](../build/bpftime-agent.md) |
| `HBFSIM_ATTACH_TIMEOUT_MS` | 5000 | How long the launcher waits for the agent to attach | [launcher](../../scripts/run_with_bpftime.sh) |
| `HBFSIM_BPFTIME_LOADER` | `$HBFSIM_BUILD_DIR/hbfsim_bpftime_attach_loader` | Attach loader | [launcher](../../scripts/run_with_bpftime.sh) |
| `HBFSIM_BPFTIME_PROBE` | `$HBFSIM_BUILD_DIR/coverage_probe.bpf.o`; vLLM: `vllm_fused_moe_probe.bpf.o` | Probe that selects the kernels | [launcher](../../scripts/run_with_bpftime.sh) |

### SASS recovery

| Variable | Default | Effect | Details |
|---|---|---|---|
| `HBFSIM_ENABLE_SASS_LIFTER` | 0; `run_with_sass_research.sh`: 1 | `1`: bind the recovered kernels of the manifest | [SASS](sass-recovery.md) |
| `HBFSIM_SASS_RECOVERED_MANIFEST` | unset; required with the switch above | Absolute path of `recovered-variants.json` | [SASS](sass-recovery.md) |
| `HBFSIM_SASS_DISCOVERY_DIR` | unset | Absolute directory in which the agent saves modules without PTX | [SASS](sass-recovery.md) |
| `HBFSIM_SASS_RECORD_LAUNCHES` | off | `1`: also write `launches.jsonl` there, one line per launch of a kernel from such a module | [SASS](sass-recovery.md) |
| `HBFSIM_SASS_LIFTER` | lifter in the build directory | Lifter program for the recovery tools | [lifter](../../sass/lifter/README.md) |
| `HBFSIM_SASS_LIFTER_STRICT` | off | `1`: accept exact recoveries only | [lifter](../../sass/lifter/README.md) |

### vLLM and llama.cpp adapters

| Variable | Default | Effect | Details |
|---|---|---|---|
| `HBFSIM_VLLM_EXTENSION` | `$HBFSIM_BUILD_DIR/libhbfsim_vllm_extension.so` | Native part of the adapter | [vLLM](../../adapters/vllm/README.md) |
| `HBFSIM_VLLM_CACHE` | `/dev/shm/hbfsim-vllm-live-cache` | Triton and module caches | [vLLM](../../adapters/vllm/README.md) |
| `HBFSIM_TRITON_PTX_STAGE` | `/dev/shm/hbfsim-vllm-ptx-stage` | Directory for rewritten Triton PTX | [launcher](../../adapters/vllm/run_timing.sh) |
| `HBFSIM_OCCUPY_GAPS` | on | `0`: do not fill the memory between registered weights. Filling keeps other tensors out of the pages charged as HBF | [loader](../../adapters/vllm/hbfsim_loader.py) |
| `LLAMA_HBFSIM_CONFIG` | unset; set by `run.py` | Configuration file of the llama.cpp adapter | [runner](../../adapters/llama_cpp/run.py) |

The launchers have command-line options for the common choices, for example `--placement`,
`--hbf-timing-model`, `--comprehensive-ratio`, `--hybrid-seed` and `--request-accounting`. Run
`adapters/vllm/run_timing.sh --help` for the full list.

### Building and scripts

| Variable | Default | Effect | Details |
|---|---|---|---|
| `HBFSIM_BUILD_DIR` | `build`; `deploy.sh`: `build-deploy`; `adapters/llama_cpp/build.sh`: `/dev/shm/hbfsim-release-gpu13`; required by `run_timing.sh` | Build directory of HBFSim | [deploy](../perf/deploy.md) |
| `HBFSIM_BPFTIME_BUILD_DIR` | `build-bpftime-hbfsim` | Build directory of the patched bpftime | [agent](../build/bpftime-agent.md) |
| `HBFSIM_CUDA_ROOT` | `/usr/local/cuda-13.0` | CUDA toolkit | [deploy](../perf/deploy.md) |
| `HBFSIM_CUDA_ARCHITECTURES` | `120` | GPU architectures to compile for | [deploy](../perf/deploy.md) |
| `HBFSIM_BUILD_JOBS` | 2 for bpftime; `deploy.sh`: 6 | Parallel build jobs | [deploy](../perf/deploy.md) |
| `HBFSIM_BPFTIME_LLVM_DIR` | LLVM 20 if installed, else CMake's search | LLVM CMake directory for the bpftime build | [agent](../build/bpftime-agent.md) |
| `HBFSIM_ENABLE_CUDA`, `HBFSIM_ENABLE_MQSIM` | `ON`; `adapters/vllm/build.sh` builds without MQSim | Read by `bootstrap.sh`, see above | [README](../../README.md#configuration) |
| `HBFSIM_ENABLE_LLM_TESTS` | `OFF` | Read by `bootstrap.sh`, see above | [README](../../README.md#configuration) |
| `HBFSIM_GPU_LOCK` | unset; `deploy.sh`: `gpu.lock` in the build directory | File that GPU tests and checks lock, so that they do not overlap | [deploy](../perf/deploy.md) |
| `HBFSIM_VLLM_BUILD`, `HBFSIM_VLLM_PLUGIN_SITE` | `/dev/shm/hbfsim-vllm-gpu13`, `/dev/shm/hbfsim-vllm-plugin` | Output directories of `adapters/vllm/build.sh` | [script](../../adapters/vllm/build.sh) |
| `HBFSIM_BUILD_CUDA_ROOT`, `HBFSIM_BUILD_NVCC`, `HBFSIM_BUILD_CC`, `HBFSIM_BUILD_CXX` | `/usr/local/cuda-13`, `/usr/local/cuda-13.0/bin/nvcc`, `gcc-15`, `g++-15` | Toolchain of `adapters/vllm/build.sh` | [script](../../adapters/vllm/build.sh) |
| `HBFSIM_ARCH_PARAMS`, `HBFSIM_ARCH_FIGURE_DIR` | the parameter file in the repository; `arch-figure-data` | Input of `gen_profiles.py`, output of `collect.py` | [matrix](../../scripts/eval/arch/README.md) |
| `HBFSIM_CHECK_DIR`, `HBFSIM_CHECK_JOBS`, `HBFSIM_CHECK_SEQUENCES`, `HBFSIM_CHECK_KEEP`, `HBFSIM_CHECK_KEEP_GOING` | `$TMPDIR` or `/tmp`; all cores; all three; 0; 0 | Scratch directory, jobs, sequences, keep the directory, continue after a failure | [script](../../scripts/ci/check_clean_build.sh) |

### UCIe backend

Set the first four together or none of them.

| Variable | Default | Effect | Details |
|---|---|---|---|
| `HBFSIM_UCIE_TOP_PROFILE` | unset | Absolute path of the multistack profile | [UCIe](../ucie/README.md) |
| `HBFSIM_UCIE_WORKER` | unset | Absolute path of the worker program | [UCIe](../ucie/README.md) |
| `HBFSIM_UCIE_PLACEMENT_MANIFEST` | unset | Absolute path of the placement manifest | [UCIe](../ucie/README.md) |
| `HBFSIM_UCIE_WAIT_MODE` | unset | `nominal`, `zero` or `zero_injected`; the vLLM adapter accepts `nominal` and `zero_injected` | [UCIe](../ucie/README.md) |
| `HBFSIM_UCIE_CANONICAL_LAYOUT` | unset | vLLM: layout from which the adapter writes the placement manifest | [loader](../../adapters/vllm/hbfsim_loader.py) |
| `HBFSIM_UCIE_SHM_RPC`, `HBFSIM_UCIE_TYPED_RPC` | off | `1`: shared-memory or typed messages to the workers | [UCIe](../ucie/README.md) |
| `HBFSIM_UCIE_LOCAL_STACK_ID` | unset | Run a single stack in the frontend | [source](../../src/ucie/multistack_frontend.cpp) |
| `HBFSIM_UCIE_COALESCER_EMPTY_WAIT` | off | `1`: fast path for an empty wait | [source](../../src/ucie/device_coalescer.cpp) |

These switches select protocol variants of the same backend for speed tests. All are off by
default and take `1`: `HBFSIM_UCIE_ADVANCE_GATHER_V1`, `HBFSIM_UCIE_CAPACITY_SNAPSHOT_V1`,
`HBFSIM_UCIE_CAPACITY_ZERO_INACTIVE_V1`, `HBFSIM_UCIE_CLOSE_ADVANCE_GATHER_V1`,
`HBFSIM_UCIE_COMPACT_CONSUME_ORDERED_V1`, `HBFSIM_UCIE_COMPACT_CONSUME_WAVE_V1`,
`HBFSIM_UCIE_DEFERRED_INITIAL_HELLO_V1`, `HBFSIM_UCIE_NEXT_EVENT_SNAPSHOT_V1`,
`HBFSIM_UCIE_ORDERED_ADMISSION_V1`, `HBFSIM_UCIE_RELEASABLE_CHILD_INDEX_V1` and
`HBFSIM_UCIE_RESERVE_SUBMIT_SINGLE_V1`. `HBFSIM_UCIE_SHM_FD` is internal: the frontend sets it for
its workers.

### Diagnostics

Normal runs do not need these. All are unset by default.

| Variable | Default | Effect | Details |
|---|---|---|---|
| `HBFSIM_LAUNCH_DIAGNOSTICS` | off | Any value but `0`: print launch decisions of the gate | [source](../../src/cuda_runtime/launch_gate.cpp) |
| `HBFSIM_STRICT_STOP_ON_DENIAL_PATH` | unset | Strict policy: write the first refused launch to this file and end the process | [workflow](../../adapters/vllm/AUTO_PTX_WORKFLOW.md) |
| `HBFSIM_GATE_DIAG_EX_DIRECT_PASSTHROUGH` | off | Any value but `0`: diagnostic path for `cuLaunchKernelEx` | [source](../../src/cuda_runtime/launch_gate.cpp) |
| `HBFSIM_CAPACITY_STATS_V1` | off | `1`: collect capacity statistics | [source](../../src/cuda_runtime/capacity_runtime.cpp) |
| `HBFSIM_FIRST_FAULT_BACKING_PATH`, `HBFSIM_FIRST_FAULT_EPOCH` | unset | vLLM: record the first device fault; set both | [loader](../../adapters/vllm/hbfsim_loader.py) |
| `HBFSIM_SHORT_OBSERVER_MAILBOX`, `HBFSIM_SHORT_OBSERVER_REPORT` | unset | UCIe observer; set both | [source](../../src/ucie/private_observer_gate.hpp) |
| `HBFSIM_NATIVE_REGISTRATION_LOG_PATH`, `HBFSIM_STRICT_RUNTIME_LOG_PATH`, `HBFSIM_STRICT_BRIDGE_LOG_PATH` | unset | Log files of the agent | [patch](../../patches/bpftime/0002-supported-weights-from-ec26.patch) |
| `HBFSIM_NATIVE_BINDING_DSO_DIGEST_CACHE_V1`, `HBFSIM_NATIVE_BINDING_PTX_INPUT_AUTH_CACHE_V1`, `HBFSIM_NATIVE_BINDING_CHUNKED_READ_V1` | off | `1`: faster file checks for native binding | [patch](../../patches/bpftime/0004-native-binding-caches.patch) |

`scripts/run_with_sass_research.sh` reads further variables for one archived experiment:
`HBFSIM_QKV_COMBINED_V1`, `HBFSIM_QKV_RECOVERED_ABI_V1`, `HBFSIM_SASS_BUILD_MANIFEST`,
`HBFSIM_SASS_BUILD_MANIFEST_SHA256`, `HBFSIM_SASS_PROVIDER`, `HBFSIM_SASS_CONFIGURATION_SOURCE`,
`HBFSIM_TARGET_CUDART12_PRELOAD` and `HBFSIM_TARGET_EXTRA_LD_PRELOAD`. The launcher itself sets
`HBFSIM_TARGET_ORIGINAL_LD_PRELOAD`.

## Profiles

| Files | Use |
|---|---|
| `configs/profiles/arch/` | The five [placements](placements.md) and controls, with [pools](arch-pools.md), 4 KiB pages and `time_scale` 1. Fast timing only |
| `configs/profiles/arch/a3-single.json` | HBF only as one device, for [Hybrid and Comprehensive](hybrid.md) |
| `configs/profiles/{conservative,nominal,aggressive}.json` | Older synthetic devices: 1 TiB, 16 KiB pages, `time_scale` 100. Every modeled time is multiplied by 100, so do not read their wall times as device times |
| `configs/profiles/cd8p-vmem-p50.json` | Calibrated on the software path of an NVMe drive, not on HBF |

A typed loader ([`src/profile/profile.cpp`](../../src/profile/profile.cpp)) reads and checks the
files. The fields are also described in a [JSON Schema](../../configs/schema/hbf-profile.schema.json).
Save the profile with every result.

## Current scope

- **Waiting.** Fast waits in the kernel where a page is first needed. The kernels this does not
  cover are listed under [the in-kernel wait](../perf/fast-timing-modes.md#the-in-kernel-wait-default).
  The device-future path (`HBFSIM_ENABLE_TIMING_FUTURES`) is a separate experiment with its own
  [admission conditions](../51-defect-review-and-fixes.md).
- **Writes.** Fast does not time stores in settle modules. The per-access helper and the reference
  path charge a write per request, not per 4 KiB program. An HBM cache in the model does not write
  back.
- **Capacity.** Fast serves read-only files. The reference path can reuse a frame before the GPU
  has read it; see the [defect review](../51-defect-review-and-fixes.md).
- **[UCIe](../ucie/README.md).** HBF devices share a link and run separate MQSim workers.
- **Thermal.** Acts on the MQSim path only. Wear is counted, but there is no lifetime model.
- **GPUs.** Fast was tested on sm_120.

Open work is listed in [TODO.md](../../TODO.md).
