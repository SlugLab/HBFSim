# HBF architecture evaluation harness (`scripts/eval/arch/`)

This directory runs the HBF architecture comparison (experiments EQ1-EQ5) on
a GPU host and turns the raw outputs into figure-data override files for a
plotting pipeline. The vLLM path has not yet produced a modeled access on a
GPU; see "Status" at the end.

## Files

| Path | Role |
|---|---|
| `gen_profiles.py` | Writes one timing profile per architecture to `configs/profiles/arch/<arch>.json`, plus a `<arch>.provenance.json` sidecar, `INDEX.json`, and the EQ1 latency-only profiles in `configs/profiles/arch/eq1/`. |
| `fallback_architectures.json` | Values used only for keys that the parameter file does not define. Every value in it has status `assumed`. |
| `run_matrix.py` | Builds the run matrix (architecture x model x batch x placement x prefetch policy x sweep point x repeat x phase) and launches the existing vLLM drivers `adapters/vllm/run.py` (native) and `adapters/vllm/run_timing.sh` (timed). |
| `run_eq1_micro.sh` | EQ1 microbenchmark driver for `benchmarks/cuda/eq1_stall.cu`. |
| `run_eq2_cost.sh` | EQ2 wrapper: `run_matrix.py --preset eq2 --tpot-method total`. |
| `params/architectures.json` | Default parameter file: every value with a status and, where one exists, a public source. |
| `collect.py` | Turns results into `<figure-data dir>/overrides/<run>__<fig>.json` (`--out-dir`, or `HBFSIM_ARCH_FIGURE_DIR`). |
| `tests/` | CPU tests for the generator, the matrix, the collector, the adapter hooks and the scripts' dry runs. |
| `../../../adapters/vllm/arch_placement.py` | Adapter side: static hot placement for A2, prefetch hooks for EQ4c, routing counts. It does nothing unless `HBFSIM_ARCH_CONFIG` is set. |
| `../../../tests/gpu/run_arch_smoke.py` | GPU smoke test. Run it first. |

## How the data flows

1. The parameter file `scripts/eval/arch/params/architectures.json` (or the
   file given with `--params` or `HBFSIM_ARCH_PARAMS`) is the only source of
   architecture parameters. `gen_profiles.py` reads it.
   Keys that file does not define come from `fallback_architectures.json`, and
   the provenance sidecar records which file each value came from.
2. `run_matrix.py` writes, for every cell, `cells/<id>/profile.json` (the
   same generator, with that cell's sweep overrides), `arch-config.json` (read
   by `arch_placement.py` through `HBFSIM_ARCH_CONFIG`), and `cell.json`.
   It then runs the cell. The vLLM driver writes `report/result.json`; the
   adapter writes `report/arch-placement.json` and `report/arch-runtime.json`.
3. `collect.py` pairs each timed cell with its zero-delay control and its
   native run. It writes one override file per figure id: for each figure,
   panel and series, a `y` list aligned to the figure's x values. A `null`
   entry keeps the value derived from the model.
4. The plotting pipeline merges the overrides, marks those points
   `measured`, and replots.

Definitions used by `collect.py` (`time_scale` is 1 in every generated profile):

- **Step time.** `(T(out=8) - T(out=1)) / 7`. The two runs come from the
  decode cell and its prefill companion. With `--tpot-method total` the step
  time is `T / out`.
- **TPOT.** Native step time + exposed wait / time_scale. The exposed wait is the
  on-device critical wait of the timed cell (`result.json` `wait_stats`
  `critical_wait_ns`: per launch, the largest cumulative charged wait of one
  warp, summed over launches), split per step like the step time. When a cell
  has no `wait_stats`, the exposed wait is (timed step time - zero-delay step
  time). The difference is always kept beside it as a cross-check;
  `collect-summary.json` lists both per nominal cell under `tpot`, and
  `collect.py` prints one line per nominal cell.
- **Normalized TPOT.** TPOT divided by the native step time of the same model,
  batch, repeat and SM clock.

A cell is rejected, and listed in `collect-summary.json` with the reason, in
three cases: its output tokens differ from the native run; its result is not
COMPLETE; or a prefetch policy ran without the runtime prefetch API.

## What the harness expects from the runtime

- **Profile keys** `pools`, `hbm_cache` and `charge_filter`, as
  [docs/reference/arch-pools.md](../../../docs/reference/arch-pools.md) defines them. `pools[].bandwidth_bytes_per_s` is the aggregate
  bandwidth of the pool (stacks x per-stack bandwidth). Each profile also fills
  the legacy single-pool keys, so origin/main can still load it: latency = pool
  latency + link round-trip time, and bandwidth = min(pool, link). On a build
  without per-pool support the result is only that single-pool approximation.
- **The device-side HBM-cache model** for A1, A4 and NVMe. Without it, pass
  `--cache-model static_hot_fallback`. The cached architectures then use the
  same static hot placement as A2, and any report of the results must say so.
- **The prefetch API `int hbfsim_prefetch_async(void* ptr, size_t bytes, cudaStream_t stream)`**,
  found by symbol lookup in the process or in
  `HBFSIM_VLLM_EXTENSION`. The launch gate exports it
  (`include/hbfsim/prefetch.h`), so it is present whenever the gate is
  preloaded. If the symbol is missing, every prefetch policy becomes a
  recorded no-op and `collect.py` drops those cells. No EQ4c cell has run
  under vLLM yet.
- **A routing hook.** `arch_placement.py` wraps `select_experts` on each MoE
  layer instance (`routing_hook: auto`); the alternative is the vLLM 0.15.1
  `RoutedExpertsCapturer` tap (`routing_hook: capturer`). Neither has run
  under vLLM yet. The smoke test and the `routing_hook.calls` count in
  `arch-runtime.json` are the check.

## Commands on the GPU host, in order

```bash
# from the root of an HBFSim checkout built as in the top-level README
export HBFSIM_BUILD_DIR=$PWD/build HBFSIM_BPFTIME_BUILD_DIR=$PWD/build-bpftime-hbfsim
export HBFSIM_ENABLE_SASS_LIFTER=1    # OLMoE: all 147 storages need recovered SASS
QWEN=/models/Qwen3-30B-A3B; OLMOE=/models/OLMoE-1B-7B-0924; R=/data/hbf-arch

# 0. profiles must match the parameter file
python3 scripts/eval/arch/gen_profiles.py --check || python3 scripts/eval/arch/gen_profiles.py

# 1. smoke (about 1 GPU-hour, estimate)
python3 tests/gpu/run_arch_smoke.py --out $R/smoke --olmoe $OLMOE
#    on a build without the device-side HBM-cache model, add: --cache-model static_hot_fallback
#    Qwen3-30B, three passes (native, zero-injected control, nominal A3), 2+2 tokens,
#    expert weights of layers 0-3 registered, GPU lock taken per pass:
python3 tests/gpu/run_arch_smoke.py --out $R/smoke-qwen --model qwen3-30b --model-path $QWEN \
    --archs a3 --input-len 2 --output-len 2 \
    --include-pattern 'layers\.[0-3]\.mlp\.experts\.w(13|2)_weight$' \
    --instrumentation-policy partial --gpu-lock /path/to/gpu.lock
#    smoke-summary.json: per pass the load, warm-up and generation time, the modeled
#    accesses and ns per modeled access (generation = with access accounting,
#    warm-up = the same request without it)

# 2. EQ1 microbenchmark
bash scripts/eval/arch/run_eq1_micro.sh $R/eq1

# 3. EQ2 cost
bash scripts/eval/arch/run_eq2_cost.sh --execute --out $R/eq2 \
    --model-path qwen3-30b=$QWEN --model-path olmoe-1b-7b=$OLMOE

# 4. EQ3 main comparison, 5. EQ4b budget, 6. EQ4c prefetch
for p in eq3 eq4_budget eq4_prefetch; do
  python3 scripts/eval/arch/run_matrix.py --preset $p --execute --out $R/$p \
      --model-path qwen3-30b=$QWEN --model-path olmoe-1b-7b=$OLMOE
done

# 7. EQ5 sensitivity; locking SM clocks needs root and an otherwise idle GPU
MAX=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | head -1)
python3 scripts/eval/arch/run_matrix.py --preset eq5 --execute --out $R/eq5 \
    --max-sm-clock-mhz $MAX --allow-clock-lock --model-path qwen3-30b=$QWEN

# 8. collect into figure-data overrides
RUN=gpu-$(date +%Y%m%d)
python3 scripts/eval/arch/collect.py --run $RUN --eq1 $R/eq1/raw \
    --results $R/eq2 --results $R/eq3 --results $R/eq4_budget \
    --results $R/eq4_prefetch --results $R/eq5 --out-dir $R/overrides
```

All `run_matrix.py` commands accept the following options:

- `--dry-run` prints every command and writes nothing.
- `--write-plan` writes the cell inputs without running anything.
- `--repeats N` sets the number of repeats (default 5: median and range of five runs).
- `--tpot-method total` drops the prefill companions, which halves the cost.
- `--only SUBSTR` restricts the run to matching cell ids.

Re-running a command resumes: cells whose `status.json` says DONE are skipped.

## GPU-hours (estimate, not measured)

The cell counts come from `run_matrix.build_cells` with the defaults (3
repeats, prefill companions). The minutes per cell are assumptions:

- native cell: 3 min;
- timed OLMoE decode cell: 15 min;
- timed Qwen3-30B decode cell: 30 min at batch 1, 35 min at batch 16;
- prefill companion: 8 min (OLMoE) or 13 min (Qwen3-30B);
- routing profile cell: 45 min.

The OLMoE minutes are scaled from two measured anchors for the 147-storage
OLMoE runs: about 363 s initialization (docs/releases/v0.1.2.md) and about
32 s of instrumentation overhead per generated token (64.17 s for 2 tokens in
a zero-injection run whose record is not in this repository). The Qwen3-30B minutes are a
guess based on its 4.4 times larger weight footprint.

| Preset | Cells | GPU-hours (estimate) |
|---|---:|---:|
| smoke | 5 | 1.1 |
| eq1 (`run_eq1_micro.sh`, 409 short runs at about 10-20 s each) | - | 1-2.5 |
| eq2 | 18 | 4.8 |
| eq3 | 218 | 65 |
| eq4_budget | 217 | 76 |
| eq4_prefetch | 78 | 26 |
| eq5 | 445 | 152 |
| all (deduplicated) | 866 | 292 |

For a first full pass, use `--repeats 1 --tpot-method total`. That cuts the
total to roughly one sixth.

## Tests

```bash
python3 -m pytest -q scripts/eval/arch/tests/
```

On the development host the system pytest (an editable pytest 5.4 checkout)
fails on Python 3.12. The tests were run with a scratch venv:
`python3 -m venv V && V/bin/pip install pytest && V/bin/python -m pytest -q scripts/eval/arch/tests/`.

`test_checked_in_profiles_match_the_generator` fails whenever someone edits
`params/architectures.json` or `fallback_architectures.json`. This is
intended. Regenerate with `gen_profiles.py`.

`gen_profiles.py` stops with exit status 2, and writes nothing, when the
parameter file it is given (`--params`, `HBFSIM_ARCH_PARAMS`, or the default
`params/architectures.json`) does not exist. To build profiles from the
assumed fallback values alone, ask for it with `--fallback-only`.

## Status

- **CPU-tested.** The profile generator (both parameter schemas), the matrix
  and its dry runs, the collector on synthetic raw outputs, the
  `arch_placement.py` placement and prefetch logic, and the loader hook lines.
- **Compiled on a host without a GPU (2026-12-11, CUDA 13.0.88, sm_120).**
  The whole tree builds with `HBFSIM_ENABLE_CUDA=ON` and
  `HBFSIM_ENABLE_TIMING_FUTURES=ON` (recipe below), including the device helper
  with the architecture pools. `ctest` fails the same 22 tests on this branch
  and on `origin/main` 696cc84 (all need a GPU, a daemon or the patched bpftime
  build); the new `arch_pool` test passes. `eq1_stall.cu` compiles; the PTX
  pass accepts `eq1_target` in both the synchronous and the
  `timing_load_future_v1` mode and ptxas assembles both outputs for sm_120
  (`tests/test_eq1_ptx_admission.py`).
- **Run on a GPU (RTX PRO 6000 Blackwell, sm_120).** The device-side pool
  model, through `scripts/run_microbench.py` with `nominal.json`,
  `arch/a3.json` and `arch/a1.json`; the request counts and modeled times
  match the formulas in
  [docs/reference/arch-pools.md](../../../docs/reference/arch-pools.md#what-has-run-on-a-gpu).
  `tests/gpu/run_arch_smoke.py` on Qwen3-30B passes with
  `--instrumentation-policy partial` (command above: A3, 2+2 tokens, the
  expert weights of layers 0-3 registered): native, zero-injected and nominal
  passes give the same token ids; the four `fused_moe_kernel` variants are
  instrumented (the 16-byte `cp.async` is charged), the timed passes count
  modeled accesses and carry `wait_stats`, and the zero-injected pass
  realizes no wait. Under the default strict policy the timed cells fail:
  with timing ranges registered, the launch gate refuses every kernel without
  a module identity (RMSNorm, rotary embedding, MoE routing and alignment
  kernels from vLLM's own libraries); vLLM does not check those launch
  errors, so the next instrumented `fused_moe_kernel` stops with "an
  illegal memory access was encountered".
- **Cost with access accounting.** The smoke's measured request runs with
  request accounting on, which splits every lane access into its own request
  and costs about 6 us per modeled access (the warm-up request, same tokens,
  without accounting: about 0.1 us). It also inflates the modeled wait: in
  the run above the critical wait of the accounted request was 48 times
  that of the warm-up request. Until accounting stops splitting requests,
  treat the TPOT that `collect.py` reports from an accounted request as an
  upper bound; `result.json` `warmup_wait_stats` holds the counters of the
  same request without accounting.
- **Never run.** `run_eq1_micro.sh` outside `--dry-run` and every
  `--execute` preset other than `smoke`.

Build recipe used on a host without a GPU (conda CUDA, GCC 11):

```bash
conda create -y -p $CUDA -c nvidia/label/cuda-13.0.2 cuda-nvcc cuda-cudart-dev cuda-cccl cuda-driver-dev
PATH=$CUDA/bin:$PATH CUDAToolkit_ROOT=$CUDA cmake -S . -B build -G Ninja \
  -DHBFSIM_ENABLE_CUDA=ON -DHBFSIM_ENABLE_MQSIM=OFF -DHBFSIM_ENABLE_TIMING_FUTURES=ON \
  -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DHBFSIM_GATE_CUDART_VERSION_MAP=$PWD/cmake/cudart-versions.map \
  "-DCMAKE_CXX_FLAGS=-fconstexpr-loop-limit=16777216 -fconstexpr-ops-limit=4294967296"
ninja -C build -j2
```

GCC 11 needs the two constexpr limits for `src/ptxpass_hbf/transform.cpp`
(the embedded helper PTX exceeds the default loop limit); without the version
map, linking `libhbfsim_launch_gate.so` fails with "version node not found for
symbol __cudaLaunchKernel@libcudart.so.12". Both apply to `origin/main` too.
- **Not produced by `collect.py`.** eq1_bytes (needs Nsight Compute DRAM
  byte counts); eq4_breakdown (needs per-component runtime counters for media
  wait, link transfer and HBM fill); the reference-mode columns of eq2; the
  roofline and trace-replay series (the plotting pipeline derives those).
- **Futures arm of EQ1.** The `hbf_future` arm depends on a build with
  `HBFSIM_ENABLE_TIMING_FUTURES=ON` and on the launch gate accepting a module
  it has not reviewed. The C6 harness (`c6_future_delay_overlap.cu`) binds a
  reviewed cubin before it launches. If the gate rejects the eq1 module, port
  that binding step.
