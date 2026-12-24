# vLLM timing adapter

This adapter lets HBFSim observe a real vLLM model without replacing its CUDA
allocations. vLLM loads the model normally, then the adapter registers every
final CUDA parameter storage as an explicit, physically backed HBF timing
range. The launch gate can therefore distinguish ordinary HBM launches,
instrumented HBF accesses, and opaque kernels whose machine code could not be
rewritten.

The distinction matters: range registration and workload completion prove the
adapter path, while an HBF delay claim additionally requires at least one PTX
pass manifest and one coverage decision with `modeled: true`. Cubin-only
FlashInfer or Triton kernels may run in timing mode, but are reported as
`opaque_unmodeled_timing` and do not count as delay injection.

For [Hybrid timing](../../docs/reference/hybrid.md), build with
`HBFSIM_ENABLE_MQSIM=ON adapters/vllm/build.sh`. Replace the example
`--profile` argument with
`--placement h --hbf-timing-model hybrid --comprehensive-ratio 0.1` in the
timing runner. The ratio takes effect immediately. Use `--hybrid-seed`
to vary the initial sampling phase.

## Build

The validated stack is recorded in [compatibility.json](compatibility.json).
Build HBFSim and install the loader plugin into a temporary site directory:

```bash
adapters/vllm/build.sh
export PYTHONPATH=/dev/shm/hbfsim-vllm-plugin${PYTHONPATH:+:$PYTHONPATH}
export HBFSIM_VLLM_EXTENSION=/dev/shm/hbfsim-vllm-gpu13/libhbfsim_vllm_extension.so
export HBFSIM_BUILD_DIR=/dev/shm/hbfsim-vllm-gpu13
export HBFSIM_DAEMON_PATH=/dev/shm/hbfsim-vllm-gpu13/hbfsimd
export HBFSIM_BPFTIME_BUILD_DIR=/dev/shm/hbfsim-bpftime-vllm-gcc14
```

`build.sh` defaults to CUDA 13 and GCC/G++ 15 for the HBFSim native targets.
The vLLM process uses GCC/G++ 13 for FlashInfer JIT compatibility. Cache and
temporary files default to `/dev/shm`.

## Reproduce the comparison

Use the same seed, prompt token IDs, model, and single-process vLLM engine for
both runs:

```bash
python3 adapters/vllm/run.py \
  --mode baseline \
  --model ${MODEL_ROOT}/Qwen3-30B-A3B \
  --report-dir /dev/shm/hbfsim-vllm-baseline \
  --num-prompts 4 --input-len 32 --output-len 32 \
  --max-model-len 256 --seed 0

mkdir -p /dev/shm/hbfsim-vllm-timing
HBFSIM_COVERAGE_PATH=/dev/shm/hbfsim-vllm-timing/coverage.jsonl \
HBFSIM_PASS_MANIFEST_PATH=/dev/shm/hbfsim-vllm-timing/pass-manifests.jsonl \
adapters/vllm/run_timing.sh \
    --model ${MODEL_ROOT}/Qwen3-30B-A3B \
    --profile configs/profiles/nominal.json \
    --report-dir /dev/shm/hbfsim-vllm-timing \
    --num-prompts 1 --input-len 32 --output-len 8 \
    --max-model-len 64 --max-num-batched-tokens 64 \
    --hbf-parameter-regex \
      '^model\.layers\.0\.mlp\.experts\.w13_weight$' \
    --hbf-range-bytes 16384 --seed 0
```

The baseline is also the Triton compilation warmup. `run_timing.sh` recursively
stages every unique cached PTX variant by SHA256, exports the flat late-PTX
directory expected by bpftime, and installs Triton's load hook before the vLLM
engine is created. Four same-name `fused_moe_kernel` specializations therefore
remain distinct and are bound by `(original CUfunction, PTX SHA256, name)`.
The timing wrapper uses a dedicated one-program fused-MoE BPF object so the
late bootstrap sees its complete attach set before traversing PTX variants.

### Decode with CUDA graphs

The launcher defaults to eager execution. Add `--cuda-graphs` to
`run.py --mode baseline` and to `run_timing.sh --placement hbf-only
--hbf-timing-model fast` with the same request options. For example, use
`--num-prompts 1 --input-len 32 --output-len 8` in both runs. vLLM captures
decode for that concurrency only, with torch compilation disabled. Prefill
stays eager. Request at least two output tokens and keep the prompt count
within `--max-num-batched-tokens`. The per-module `--eval-delay-ns` control
requires eager execution.

`result.json` records the requested mode in `cuda_graphs`. With
`--warmup-native`, the launcher recaptures decode after binding the rewritten
kernels and records the count in `recaptured_decode_graphs` (vLLM 0.15.1).
Check the [coverage file](../../docs/reference/cuda-graphs.md#coverage-records)
for actual replays with `graph=launch` and positive `graph_modeled`. Compare
output token IDs and page counts with the same eager run. When comparing
session totals, use native warmup in both timing runs to exclude profiling
and warmup reads.

For both eager and graph runs, FAST settle requires a fresh
`fast-settle-report.json` from the timing session. The launcher moves any
previous report and `result.json` into a `previous-*` subdirectory. A
missing or invalid report or a nonzero timeout count sets
`scientific_status` to `INCOMPLETE` and exits with code 70. The FAST
per-access helper does not require a settle report.

With `--warmup-native` (partial instrumentation policy only; the default of
`scripts/eval/arch/run_matrix.py` under `--instrumentation-policy partial`) the
loader registers the HBF ranges only after the warm-up requests. Until then no
launch reads a registered range, so the launch gate dispatches the original
kernels: vLLM's profiling run and the warm-up run uninstrumented. After the
warm-up, `run.py` registers the ranges and binds the Triton kernels loaded so
far to their rewritten variants (the gate refuses that binding while no timing
session exists); a kernel still refused stops the run. The first instrumented
launches then happen in the measured request, which on Qwen3-30B (2 + 2 tokens,
all expert layers) made its generation about 50 ms (1.6 %) longer than after an
instrumented warm-up.

After the last registration the loader fills the free GPU memory between registered
weights (at most 256 MB, released when the session closes). Tensors of a request that
PyTorch puts there make the rewritten kernels slower
([why](../../docs/perf/fast-timing-modes.md)). `HBFSIM_OCCUPY_GAPS=0` leaves the
gaps free.

With partial instrumentation and HBF only, the launch filter checks pointer
arguments against the registered ranges. If a kernel receives the start of
a tensor and indexes into a registered slice, the launch can run natively.
Pass the slice address directly or use strict instrumentation. Check page
counts as well as outputs when registering part of a tensor.

The wrapper exits `70` if the workload completes but produces no modeled
instrumented access. This is an evidence gate, not a workload failure. The
result, storage-registration manifest, and coverage log remain available in
the report directory for diagnosis.

## Comparing short FAST requests

For a deployed build and a local placement, run

```bash
scripts/deploy.sh --smoke-only --placement daisy-chain --qwen "$MODEL" --qwen-wait-blocks 3
```

The smoke test keeps the two original first-request timings and adds three
blocks of four requests to the nominal run. It alternates ZNNZ and NZZN,
where Z skips injection and N applies the modeled wait. Each request runs
on the same warmed vLLM engine with a new FAST context and the original
registered ranges. Context creation, registration and teardown are outside
the measured interval. Each timed generation ends with GPU synchronization.
The runner checks output tokens, cold pages, launches and wait counters.
See `paired-*/sample.json` and `paired_wait` in `result.json` for raw
samples and the median of the per-block mean nominal minus mean zero times.
A negative difference is retained. Host work can overlap device waits.

For direct adapter use, pass `--paired-wait-blocks N` to `run_timing.sh`
with FAST settle, native warmup and one local placement. The separate
`--coverage-tmpfs` flag records coverage in a private directory under
`/dev/shm` and publishes it after activation checks. The smoke option
uses this for both instrumented runs. Size tmpfs for the entire coverage
log. A crash before publication can leave only the volatile copy.

## Current real-GPU result

On an NVIDIA RTX PRO 6000 Blackwell Server Edition, Qwen3-30B-A3B completed in
both modes with identical output token IDs. The bounded run selected one 16 KiB
prefix of a layer-0 MoE weight from 435 discovered storages. It produced 10,339
launch decisions, 2,304 fused-MoE launches, and 24 exact modeled launches.
Generation took 0.270 s in the matched baseline and 44.469 s with the nominal
reference path. This 164.70x end-to-end slowdown includes the current
per-warp GPU/host emulator overhead; it is not a prediction of HBF hardware.

See the [exact live-delay proof](../../docs/proofs/2026-08-11-vllm-exact-live-delay.md)
for the benchmark, CD8P comparison, durable artifacts, and claim boundary.

## Prefetch the down projection after routing

On the daisy chain, Fast can start fetching W2 while the GPU computes W13.
Save the following configuration as `routed.json` and set
`HBFSIM_ARCH_CONFIG=$PWD/routed.json` before running `run_timing.sh`. Replace the example `--profile` argument with
`--placement daisy-chain --hbf-timing-model fast`. Register the complete
W2 tensors so each layer's expert rows lie in a single timing range.

```json
{
  "schema_version": 1,
  "arch": "a1",
  "placement": {"policy": "all"},
  "routing_hook": "select_experts",
  "prefetch": {"policy": "routed_w2", "min_routes": 32}
}
```

The GPU reads contiguous CUDA int32 expert IDs on the routing stream and
fetches each selected row once. `min_routes` counts IDs before deduplication.
With eight IDs per token, 32 skips single-token decoding. Use 1 to prefetch
at every step, or set the policy to `none` for demand reads. Check
`prefetch_calls` in `arch-runtime.json` and page counts in
`arch-pool-report.json`.

## Prefetch both matrices before routing

`"prefetch": {"policy": "early"}` starts one attention earlier. The hidden
state that enters a layer is multiplied by the layer's router weight, the
experts with the best scores are prefetched (W13 and W2 in one kernel), and the
real router then fetches the W2 rows that were missed; W13 rows that were
missed are demand reads. The model computes with the real router's experts, so
its output does not change.

| option | default | meaning |
|---|---|---|
| `lookahead` | 0 | 0 predicts a layer from its own input, 1 from the input of the layer before |
| `routed_w2` | true | fetch the missed W2 rows after routing |
| `measure_recall` | false | count predicted routes per layer, for prefill and decode, under `prefetch.recall` in `arch-runtime.json`; adds GPU work, so leave it off for timing |
