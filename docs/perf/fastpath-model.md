# Fast-path model runs: Qwen3-30B with the grouped device helper

This page records the first whole-model runs of the fast path after the device
helper fix (see [access-cost.md](access-cost.md)): HBF latency is inserted only
into the Triton MoE kernel that reads registered expert weights, with the FAST
timing model on the device. MQSim, UCIe, thermal, SASS recovery, TMA and
capacity mode are not built or not used. Raw files are in
[fastpath-model-runs/](fastpath-model-runs/).

## Configuration

    cmake -S . -B <scratch>/build-fast -G Ninja -DHBFSIM_ENABLE_CUDA=ON \
      -DHBFSIM_ENABLE_MQSIM=OFF -DHBFSIM_ENABLE_TIMING_FUTURES=OFF \
      -DHBFSIM_ENABLE_THERMAL=OFF -DHBFSIM_ENABLE_SASS_LIFTER=OFF -DHBFSIM_ENABLE_UCIE=OFF \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120
    ninja -C <scratch>/build-fast

The CPU test suite of this configuration (`CUDA_VISIBLE_DEVICES="" ctest`) registers 97 tests
and all pass. The vLLM path runs with MQSim off: the timed passes use `--hbf-timing-model fast`,
which never reaches the MQSim engine. Each model run is

    python3 tests/gpu/run_arch_smoke.py --out <scratch>/runs/<name> --model qwen3-30b \
      --model-path <models>/Qwen3-30B-A3B --archs a3 --input-len <in> --output-len <out> \
      --include-pattern '<pattern>' --instrumentation-policy partial \
      --gpu-lock <lock> --cell-timeout 3000

with `HBFSIM_BUILD_DIR` = the build above and the patched bpftime agent of
`scripts/build_patched_bpftime.sh`. Three passes per run, each its own process:
native (no agent), zero_injected (instrumented, the device skips the wait) and
nominal (architecture A3: every selected weight in HBF, FAST timing). The harness
turns request accounting on for the measured request; the warm-up request before it
runs without accounting. Registration sets:

- L0-3: `layers\.[0-3]\.mlp\.experts\.w(13|2)_weight$`, 8 storages, 4,831,838,208 bytes
  (the set of the earlier pre-fix smoke run);
- all: `layers\.[0-9]+\.mlp\.experts\.w(13|2)_weight$`, the expert weights of all
  48 layers. Non-expert weights (attention, norms, embedding, router) are not
  registered; the kernels that read them are not rewritten on this path.

Environment: RTX PRO 6000 Blackwell Server Edition (97,887 MiB), driver 595.112.07,
HBFSim built with CUDA 13.0, vLLM 0.15.1, PyTorch 2.9.1+cu128, Triton 3.5.1,
FlashInfer 0.6.1, `enforce_eager` (no CUDA graphs), batch 1, commit 915614f. The GPU
is shared; every pass held the lock for its own run only.

## Results

Process wall = from taking the GPU lock to the end of the pass. Start-up = process
wall minus warm-up and measured generation (model load, agent start and PTX
rewrite, vLLM engine start including its profile run, teardown). ns per access =
measured generation / modeled accesses.

| run | pass | process wall s | start-up s | of which load_seconds | warm-up s | generation s | modeled accesses | ns / access | tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2+2, L0-3 | native | 55.62 | 55.02 | 48.53 (cold page cache) | 0.507 | 0.090 | - | - | [106112, 99675] |
| 2+2, L0-3 | zero | 36.29 | 34.98 | 20.98 | 0.679 | 0.630 | 50,724,864 | 12.43 | same |
| 2+2, L0-3 | nominal | 36.28 | 34.98 | 20.98 | 0.672 | 0.630 | 50,724,864 | 12.42 | same |
| 2+2, all | native | 25.82 | 25.61 | 19.33 | 0.124 | 0.090 | - | - | [106112, 99675] |
| 2+2, all | zero | 42.21 | 36.33 | 22.16 | 2.941 | 2.944 | 654,704,640 | 4.50 | same |
| 2+2, all | nominal | 41.86 | 35.97 | 21.91 | 2.940 | 2.944 | 654,704,640 | 4.50 | same |
| 32+8, L0-3 | native | 26.22 | 25.50 | 19.23 | 0.383 | 0.345 | - | - | [271, 32313, 11, 1077, 594, 1430, 311, 7071] |
| 32+8, L0-3 | zero | 41.19 | 35.72 | 21.31 | 2.754 | 2.719 | 314,966,016 | 8.63 | same |
| 32+8, L0-3 | nominal | 40.84 | 35.38 | 21.05 | 2.755 | 2.712 | 314,966,016 | 8.61 | same |
| 32+8, all | native | 26.28 | 25.56 | 19.24 | 0.378 | 0.339 | - | - | [271, 32313, 11, 1077, 594, 1430, 311, 7071] |
| 32+8, all | zero | 56.71 | 36.64 | 22.52 | 9.979 | 10.087 | 3,261,726,720 | 3.09 | same |
| 32+8, all | nominal | 56.70 | 36.61 | 22.33 | 10.013 | 10.081 | 3,261,726,720 | 3.09 | same |

Token ids of the warm-up request equal those of the measured request in every pass.

Wait counters of the measured request (ns) and the per-token time collect.py
reports (native per-token time + critical wait / output tokens):

| run | pass | wait events | charged | critical | realized | TPOT reported | nominal - zero (wall) |
|---|---|---:|---:|---:|---:|---|---:|
| 2+2, L0-3 | zero | 217,228 | 1,093,049,687,153 | 205,082,937 | 0 | | |
| 2+2, L0-3 | nominal | 217,161 | 1,092,291,078,653 | 204,619,651 | 62,378,240 | 147.233 ms = 44.924 + 102.310 | -0.150 ms |
| 2+2, all | nominal | 2,802,298 | 15,874,979,393,225 | 2,732,831,351 | 881,397,504 | 1411.196 ms = 44.780 + 1366.416 | -0.175 ms |
| 32+8, L0-3 | nominal | 1,344,821 | 4,789,718,267,851 | 933,291,445 | 1,808,671,840 | 159.734 ms = 43.072 + 116.661 | -0.885 ms |
| 32+8, all | nominal | 13,762,445 | 47,637,830,046,201 | 9,257,916,526 | 18,455,367,808 | 1199.619 ms = 42.380 + 1157.240 | -0.743 ms |

The zero passes realized 0 ns of wait in every run. The warm-up request (no
accounting) gives the same critical wait within 1-2 % (for example 206,288,708 ns
against 204,619,651 ns on 2+2 L0-3), so request accounting no longer inflates the
wait.

### Against the numbers before the helper fix

| | before | now |
|---|---|---|
| 2+2, L0-3, nominal generation (accounting on) | 313.05 s, 6,172 ns per access | 0.630 s, 12.42 ns per access |
| 2+2, L0-3, warm-up request (accounting off) | 4.938 s, 97.3 ns per access | 0.672 s, 13.2 ns per access |
| 2+2, L0-3, reported TPOT | 884.976 ms = 44.475 + 840.501 (critical 1,681,001,940 ns) | 147.233 ms = 44.924 + 102.310 (critical 204,619,651 ns) |
| 2+2 full model | full coverage on the old research stack: 21,898 s nominal for 1,913,879,552 accesses, native 0.1367 s | expert weights of all layers: 2.944 s for 654,704,640 accesses, native 0.090 s; 41.9 s per process |

The "before" rows are the recorded pre-fix smoke run of the same harness (helper
of 98fa924) and the October full-coverage run; neither was re-run here. The last
row compares different coverage: the old run also timed non-expert kernels through
recovered SASS, which the fast path does not rewrite, so it shows the order of
magnitude only. The TPOT change comes from the accounting fix described in
access-cost.md: the old helper made one request per lane when accounting was on.

## Where the remaining time goes

Profiled with Nsight Systems on the nominal pass of 32+8 / all
(`nsys profile --trace=cuda --sample=none --cpuctxsw=none`, the cell's own command;
generation 10.63 s under the profiler) and on the native pass for reference;
summary in [fastpath-model-runs/nsys-q32x8-all.json](fastpath-model-runs/nsys-q32x8-all.json).
Generation window (the last generation-seconds of GPU activity):

| | nominal | native |
|---|---:|---:|
| fused_moe_kernel (instrumented in nominal), 768 launches | 10.524 s GPU | 0.035 s GPU |
| all other kernels, 6,331 launches | 0.0289 s | 0.0285 s |
| GPU idle between kernels | 0.080 s | 0.371 s |
| cudaLaunchKernel (host, incl. the launch gate) | 5,792 calls, 0.067 s | 5,794 calls, 0.045 s |
| cuFuncGetParamInfo (gate argument inspection) | 83,522 calls, 0.028 s | - |

Over the whole nominal process, fused_moe_kernel ran 1,920 times for 24.51 s of GPU
time (vLLM's profile run, the warm-up request and the measured request), and
cudaGetFuncBySymbol took 5.23 s, of which one call at the first PyTorch kernel took
4.35 s and one more 0.56 s; in the native process these calls do not appear in the
top ten.

Top costs of the nominal 32+8 / all pass (56.70 s; differences against the native
pass of the same run, 26.28 s):

1. Measured generation, instrumented MoE kernel: 10.08 s against 0.34 s native
   (+9.74 s). Under the profiler 10.52 s of 10.63 s is fused_moe_kernel GPU time,
   about 3.2 ns per modeled access (10.49 s extra / 3,261,726,720). Host gate and
   launch path in the same window: about 0.05 s.
2. Warm-up request: 10.01 s against 0.38 s (+9.63 s), the same work as the measured
   request, run by the harness (`--warmup-requests 1`).
3. Start-up before vLLM reads its configuration: 13.0 s from taking the lock against
   5.0 s native (+8.0 s): PTX staging 0.6 s, agent start until its PTX compiler
   wrappers are loaded 1.9 s, and the first function lookups through the agent
   (4.35 s + 0.56 s under the profiler; assigning them to this phase is an inference
   from their position before the first PyTorch kernel).
4. vLLM engine start (profile run, KV cache, warm-up of attention): 6.33 s against
   2.08 s (+4.25 s); the profile run pushes 256 tokens through the instrumented
   kernel.
5. Weight loading from the page cache: 12.0 s against 11.2 s (+0.8 s); it is the
   largest single phase but mostly not HBFSim's cost.

Two observations for the next step:

- The nominal pass is not slower than the zero pass (-0.15 to -0.89 ms) although its
  realized wait is non-zero. realized_wait_ns is summed over warps (include/hbfsim/api.h);
  on the per-launch critical path the instrumented kernel is already slower than the
  modeled waits (10.5 s of kernel time against 9.26 s of critical wait in 32+8 / all),
  so the waits have mostly expired when a warp reaches them (an inference from the
  counters, not traced per warp). The reported TPOT
  therefore comes from the critical-wait counter, not from the wall clock; with that
  method the zero pass only confirms realized wait 0 and doubles the instrumented
  cost of a run.
- The per-access cost in the model (3.1-12.4 ns per access; lower for larger
  registration sets, a trend not analysed further) is close to the K2 case of the
  access-cost benchmark (3.47 ns, one page per lane), not K1 (0.55 ns): on average
  a FAST request groups 9.6 lane accesses here (339,763,200 requests for
  3,261,726,720 accesses).
