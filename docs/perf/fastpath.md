# Fast-path measurements

This file is the single table of fast-path speed and correctness records.
Each row links a JSON record under [fastpath/](fastpath/) (schema
`hbfsim.fastpath.v1`), written by `scripts/perf/fastpath/run_tiers.py`.

## Test tiers

| tier | what runs | CPU tests (ctest label) |
|---|---|---|
| native | the workload without HBFSim (no agent, kernels not rewritten); measured inside every comparison | `tier-native` (harness records of the native baseline) |
| fast | real GPU execution, only the modeled HBF delay inserted (PTX pass + device helper + launch gate, FAST timing model) | `tier-fast` |
| complex | MQSim reference/hybrid timing, timing futures, SASS-to-PTX, thermal, UCIe, TMA, capacity mode (range mode 2), prefetch, eval-delay | `tier-complex` |

Every ctest test carries exactly one of `tier-fast` / `tier-complex`
(`cmake/packages/zz_test_tiers.cmake`; the test `tier_labels` checks it).
`wait_mode_context` is `tier-complex`: it also asserts the capacity-media
capability, which only an MQSim build publishes.

## Commands

    # FAST-path build (MQSim, futures, thermal, SASS lifter, UCIe off) and its CPU tests
    scripts/perf/fastpath/build_fast.sh --ctest <build>
    # complex build: the full configuration; then
    CUDA_VISIBLE_DEVICES="" ctest --test-dir <complex build> -L tier-complex

    # micro tier (access_cost_bench K1-K6, native + zero_injected + nominal), one GPU-lock hold per process
    python3 scripts/perf/fastpath/run_tiers.py micro --build-dir <build> \
        --bpftime-build-dir <bpftime build> --gpu-lock <lock> --raw-dir <scratch>/bench \
        [--profile configs/profiles/arch/a3.json] --round <round> --package <pkg> \
        --scrub <scratch>=<scratch>
    # model tier (tests/gpu/run_arch_smoke.py: native, zero_injected and nominal cells, a3, partial policy)
    python3 scripts/perf/fastpath/run_tiers.py model --build-dir <build> --model-path <Qwen3-30B-A3B> \
        --registration-label all --include-pattern 'layers\.[0-9]+\.mlp\.experts\.w(13|2)_weight$' \
        --repeats 3 --gpu-lock <lock> --raw-dir <scratch>/bench --round <round> --package <pkg>
    # wrap results that already exist instead of running
    ... micro --from-runner-json <run_access_cost.py output>
    ... model --from-smoke-dir <smoke out> [--from-smoke-dir ...]

The model tier needs the environment of a vLLM run (`HBFSIM_BUILD_DIR`,
`HBFSIM_BPFTIME_BUILD_DIR`, `HBFSIM_VLLM_CACHE` with a Triton cache,
`HBFSIM_TRITON_PTX_STAGE`, offline Hugging Face variables). In FAST-path
smoke runs `run_arch_smoke.py` fails a timed cell that shows a TMA site or a
capacity-mode range (`--tier complex` turns that off).

## Metrics

- native_ms / median_ms: median per launch (micro) or per request
  generation time (model, in ms; the record also has min/max over repeats).
- dilation = instrumented / native, per mode (zero_injected: instrumentation
  cost with the wait skipped; nominal: with the modeled wait).
- ns / in-range lane (out-of-range lane): (instrumented - native) per lane
  access to a registered (unregistered) buffer. At the model tier the
  in-range count comes from request accounting and the out-of-range share
  is not separated.
- added ns measured / expected (nominal rows): measured = nominal - zero_injected;
  expected = the delay the profile prescribes. Micro, `charge_filter
  per_launch_page` (a3): max(longest per-warp chain of first-touched pages x
  read latency, distinct pages x page transfer time); other profiles (flash):
  between max(iterations x latency, requests x transfer) and their sum; within
  tolerance when off by at most max(10 %, the case's zero-wait cost). Model:
  expected = the nominal cell's on-device critical wait; the record keeps the
  ratio (`model_check_ratio`), required within +-20 % once zero-wait
  dilation is below 3x.
- outputs equal: checksums (micro) or output token ids (model) equal native.
- contended: nvidia-smi showed another GPU process after the lock was taken.
- phases (model records): process start, imports, weight load, HBFSim
  registration, rest of engine init, warm-up, request, teardown (from
  `adapters/vllm/run.py` result.json).

Records replace private path prefixes with tokens (`<scratch>`,
`<models-root>`, `<shm>`) and the host name with `<host>`; raw runner
and smoke output stays outside the repository.


## Run structure and build type (rounds i1 and i2)

Qwen3-30B, 2 input + 2 output tokens, a3, experts of all 48 layers, RTX PRO 6000,
3 repeats each (records b0-i0-7967faf, i1-i12-8b376a7, i2-i12-69338f6, model-a3-all).
Cell wall = process time after the GPU lock, median of the zero_injected cells.

| round | change | zero cell wall s | process start s | engine init s | warm-up s | generation s (min-max) |
|---|---|---:|---:|---:|---:|---:|
| b0 | - | 43.7 | 5.29 | 11.29 | 2.94 | 2.946 (2.945-2.946) |
| i1 | compiled-module cache; warm-up with the original kernels, ranges registered afterwards | 37.0 | 2.34 | 9.50 | 0.63 | 2.999 (2.998-3.398) |
| i2 | i1 + Release HBFSim and Release bpftime agent | 32.0 | 0.79 | 7.30 | 0.47 | 2.993 (2.822-2.994) |

The native cell is 25.9-27.4 s in all three rounds (generation 0.088-0.091 s).

- Compiled-module cache (`run_timing.sh`): process start 5.1-5.5 s to 2.28-2.31 s
  once the cache holds the four rewritten fused_moe_kernel modules.
- `--warmup-native`: warm-up 2.94 s to 0.63 s and engine init about 1.5 s less,
  because the profiling run and the warm-up dispatch the original kernels. The
  first instrumented launches move into the measured request: generation is
  about 50 ms (1.6 %) longer and the critical wait about 29 ms (1.0 %) larger;
  nominal minus zero_injected does not change. A 3 s pause after an
  instrumented warm-up did not lengthen the request, so the cause is not the
  GPU clock state; it is not identified further.
- Release builds: bpftime agent Release took process start from 2.3 s to
  0.8 s and engine init about 1.4 s down; HBFSim Release took the
  native-dispatch warm-up from 0.63 s to 0.48 s. Kernel times do not change:
  micro a3 zero_injected K1-K6 are within -2 % to +4 % of the empty-build
  control run in the same session (i2-i12-69338f6-micro-a3 against
  i1-i12-69338f6-micro-a3) and -6 % to -1 % of b0.
- Host cost per launch that the gate decides without instrumenting: a 2+2
  request makes 1,460 gate decisions (coverage lines with and without the
  warm-up request); the native-dispatch warm-up costs (0.63 - 0.12) s, about
  350 us per launch, with the empty build type, and (0.47 - 0.12) s, about
  240 us per launch, with both builds Release.
- Request accounting off in the timing cells (not adopted): generation 2.91-2.92 s
  against 2.94-2.95 s with it, about 1 %; a separate validation cell would
  cost a whole instrumented process (about 32-37 s).
- Generation is bimodal across processes, about 2.82 s or 2.99 s with the
  same in-range accesses (654,704,640) and service requests (68,198,400); the
  fast mode also has a lower critical wait (2.60 s against 2.76 s). It occurred
  with and without these changes and is not explained; compare medians over
  several processes.

## Selection of the FAST-path replacement (round sel)

Three replacements of the per-access device helper were built on the same
base (integration/main e36f199) and measured in one session with identical
fast builds (CMake flags of `build_fast.sh`, empty build type, same bpftime
agent): R-A, inline first-touch check with in-kernel waits
(`HBFSIM_FAST_IMPL=inline`); R-B, settle mode, the kernel only logs first
touches and one thread waits the launch's delay at its end
(`HBFSIM_FAST_IMPL=settle`); R-C, the existing helper behind an inline
pre-filter (`HBFSIM_FAST_PREFILTER=1`). Records `sel-*`.

Kernel tier, fused_moe_kernel with Qwen3-30B expert shapes, a3, request
accounting off, 3 + 20 launches, zero_injected median / native median
(outputs bitwise equal to native and charged pages equal to the analytic
distinct 4 KiB pages in every inline, settle and pre-filter case):

| shape | helper (main) | R-C pre-filter | R-A inline | R-B settle |
|---|---:|---:|---:|---:|
| M2-w13 | 559.3x | 581.8x | 1.57x | 1.07x |
| M2-w2 | 338.5x | 301.1x | 2.00x | 1.50x |
| M32-w13 | 226.2x | 223.9x | 1.26x | 1.06x |
| M32-w2 | 201.9x | 194.2x | 1.22x | 1.09x |
| M256-w13 | 182.1x | 160.3x | 1.18x | 1.03x |
| M256-w2 | 155.0x | 149.8x | 1.22x | 1.15x |

Micro tier, a3, zero_injected median ms (native 0.016 / 0.047): helper K1
10.579, K2 40.080, K6 1.492; R-C 9.448, 24.279, 0.260; R-A 0.185, 0.203,
0.159; R-B 0.168, 0.184, 0.156. About 0.14 ms of every R-A / R-B micro
launch is host work of the gated launch inside the benchmark's event window.

Delay delivered, nominal minus zero_injected in ms per launch (M2-w13,
M2-w2, M32-w13, M32-w2, M256-w13, M256-w2):

| profile | prescribed | R-A in-kernel waits | settle before the shared-memory fix | settle after it |
|---|---|---|---|---|
| a3 with a 4.096 GB/s pool (pages x 1 us) | 24.576, 12.288, 173.568, 86.784, 196.608, 98.304 | 24.516, 12.247, 173.003, 86.518, 195.724, 97.879 | equal to the rule | 24.577, 12.289, 173.569, 86.784, 196.611, 98.305 |
| a3 with a 2 ms read latency | chain x waves x 2 ms | 3.977, 3.992, 19.826, 23.876, 15.885, 19.957 | 4, 4, 12, 16, 8, 12 | 4.000, 4.001, 20.002, 28.000, 20.002, 24.000 |
| a3 (20 us) | settle rule: 0.074, 0.040, 0.521, 0.280, 0.590, 0.295 | 0.027, 0.031, 0.002, 0.121, 0.022, 0.118 | - | 0.074, 0.041, 0.522, 0.279, 0.590, 0.295 |

- Bandwidth-bound, both R-A and settle deliver pages x transfer time
  (R-A -0.2 % to -0.5 %, settle within +0.01 %).
- Latency-bound, multi-wave launches: settle counted waves from the SM
  thread and block limits only and gave 0.50-0.67 of R-A's waits; with the
  shared-memory limit (fused_moe_kernel's pipeline buffers are dynamic
  shared memory) it gives 1.00-1.01x of R-A on M2 and M32-w13, 1.17x on
  M32-w2, 1.26x on M256-w13 and 1.20x on M256-w2. The rule takes the longest
  warp sequence times the waves, an upper bound when blocks differ in
  length; the register limit is still not counted.
- At a3's 20 us the in-kernel waits of R-A are mostly hidden behind the
  kernel's remaining work (0.002-0.121 ms added against 0.040-0.590 ms of
  modeled delay); settle adds the modeled delay after the work, so its error
  is bounded by the launch's native time.
- Model tier (Qwen3-30B 2+2, experts of all 48 layers, two processes each,
  instrumented warm-up, empty build type): zero_injected generation R-A
  0.641 / 0.814 s, R-B 0.664 / 0.690 s, native 0.093 / 0.090 s; tokens equal
  native in every cell. Both are bound by per-launch host work.

Selected: settle mode (R-B), lowest kernel dilation, delay equal to its rule
on every shape, critical_wait_ns equal to the settled delay. It stays opt-in
(`HBFSIM_FAST_IMPL=settle`): it refuses profiles without an architecture
pool (the default flash profile), with an HBM cache (the prefetch_hit smoke
step fails under it) or with the filter off, and it does not fill per-lane
request accounting, so the smoke verify reports "no modeled accesses" for
its cells. R-A and R-C stay on their branches.

### Round-end model tier on the merged tree (settle, Release build, native warm-up)

Qwen3-30B, a3, experts of all 48 layers, 3 repeats, tokens equal native in
every cell (records `sel-sel-e28628d-model-a3-settle-all*.json`). B0 =
integration/main 915614f (2+2: the b0 record; 32+8: one repeat, the same
helper path).

| scale | cell | B0 generation s | sel generation s (min-max) | B0 dilation | sel dilation | B0 cell wall after lock s | sel cell wall after lock s |
|---|---|---:|---:|---:|---:|---:|---:|
| 2+2 | native | 0.0905 | 0.0914 (0.0889-0.0976) | 1.0 | 1.0 | 27.4 | 27.3 |
| 2+2 | zero_injected | 2.9459 | 0.4560 (0.4516-0.4613) | 32.6 | 5.0 | 43.7 | 31.5 |
| 2+2 | nominal | 2.9483 | 0.4626 (0.4601-0.5735) | 32.6 | 5.1 | 42.8 | 31.1 |
| 32+8 | native | 0.3390 | 0.3410 (0.3404-0.3435) | 1.0 | 1.0 | 26.3 | 26.6 |
| 32+8 | zero_injected | 10.0873 | 1.7857 (1.7826-1.7895) | 29.8 | 5.2 | 56.7 | 32.7 |
| 32+8 | nominal | 10.0814 | 1.7903 (1.7892-1.7926) | 29.7 | 5.2 | 56.7 | 32.3 |

- Modeled HBF delay per request (critical_wait_ns, the settled delay):
  9.105 ms (2+2) and 52.830 ms (32+8); realized in the nominal cells 9.109
  and 52.842 ms. Modeled request time = native + critical wait.
- Nominal minus zero_injected generation is 6.6 ms (2+2) and 4.6 ms (32+8):
  the request is bound by per-launch host work and the settled waits overlap
  the host gaps between launches, so the wall-clock difference does not show
  the delay (model_check_ratio 0.73 and 0.09; the check is enforced only
  below 3x dilation).
- Against the eGPU-class targets: kernel dilation <= 2.6x met (1.03-1.50x);
  micro K1 <= 0.287 ms, K2 <= 0.214 ms and K3 / K6 <= 0.193 ms met
  (0.168, 0.184, 0.157 / 0.156 ms); model generation <= 2.6x native not met
  (5.0x and 5.2x); instrumented minus native cell wall <= 5 s met for 2+2
  (4.2 s), not for 32+8 (6.1 s).

## Per-launch host path (round fr2, package host)

Base integration/main cbce320 (settle mode opt-in, HBFSIM_FAST_IMPL=settle). On that base the
model tier was host-bound: in a Qwen3-30B 2+2 request the GPU was busy about 20 ms of a
0.46-0.49 s generation, and the CPU thread that launches kernels spent the rest in the agent
and the launch gate.

Where the time went (zero-wait settle cell, 2+2, before the fixes):

- nsys CUDA API trace of the request: 1,750 kernels; between `cudaStreamIsCapturing` and
  `cudaGetFuncBySymbol` of each runtime launch the thread spent a median 130.6 us (1,170
  launches, 260.5 ms in total), inside the gate's `cudaLaunchKernel` wrapper.
- perf (dwarf call graphs) of the same window: about 78 % of the launching thread's samples were
  in `dladdr`, called once per launch by the agent (`resolve_host_function_symbol`, 30 %) and
  once by the gate's M1 align proof before its geometry check (the rest). `dladdr` searches the
  whole symbol table of the object holding the host stub (libtorch_cuda.so).
- after removing that: per-launch coverage records (an nlohmann::json object built and dumped
  per launch; flusher fdatasync holding the writer's mutex) and the driver parameter queries
  (`cuFuncGetParamInfo`, 20,880 calls per request).

Commits (each test first): gate object lookup without `dladdr` (`_dl_find_object`) and the
proof's diagnostic string built only when printed; bpftime patch 0007 keeps host-stub symbol
names per address (validated by link map and load address); coverage records written
directly (byte-identical to nlohmann's dump, tested on 2,000 random decisions); the coverage
flusher syncs a dup'd descriptor without holding the writer's mutex; the gate keeps each
kernel's parameter layout per CUfunction (validated by module handle and name pointer).
New tool `benchmarks/cuda/host_launch_bench`.

Model tier after the fixes (code of 4bfdf59, records fr2-host-1993d8b-*, 3 repeats,
run_arch_smoke, settle, Release HBFSim and agent, native warm-up, tokens equal native in every
cell):

| scale | native s | zero s | nominal s | added s (zero - native) | added at cbce320 | added at e36f199 |
|---|---:|---:|---:|---:|---:|---:|
| 2+2 | 0.0883 | 0.1471 | 0.1466 | 0.0588 | 0.365 | 2.854 |
| 32+8 | 0.3401 | 0.5507 | 0.5497 | 0.2106 | 1.445 | 9.742 |

Generation slowdown 1.67x (2+2) and 1.62x (32+8). The added time is 6.2x / 6.9x lower than at
cbce320 and 48.5x / 46.3x lower than at e36f199.

Micro tier (access-cost bench, a3, settle, 5+30 launches, record fr2-host-1993d8b-micro-a3-settle):
zero K1 0.0666 ms, K2 0.0842, K3 0.0599, K4 0.0667, K5 0.0845, K6 0.0605 (round sel settle:
0.168 / 0.184 / 0.157 / 0.165 / 0.184 / 0.156); checksum mismatches 0; nominal - zero K1 +0.081 ms
for 0.080 ms modeled. The M1 note "no service_requests" is the known settle limitation (no
per-lane request accounting).

Delay delivery: with the a3 profile at 20 us the nominal cell equals the zero cell
(nominal - zero -0.5 ms for a 9.105 ms settled delay per request; realized_wait 9.108 ms), so
the record's model check (ratio within +-20 %, enforced now that dilation is below 3x) fails.
The waits are applied on the GPU (realized = critical) but the request is host-bound (GPU idle
about 90 % of the window), so they overlap host work. With a 2 ms read latency (latency-bound
profile, 2 pairs) nominal - zero is +0.651 / +0.647 s for 0.768 s settled (ratio 0.85 / 0.84;
round rb measured +0.179 s at the same latency).

Remaining host cost (32+8, single cells with a diagnostic build that switches parts off):
coverage records about 79 ms of the 202 ms added (four syscalls per launch: stat of the path,
flock, write, unlock; about 20 ms of it is the root-disk file system, measured by putting the
coverage file on tmpfs), the rest of the gate's runtime-launch path about 19 ms, the agent's
hooks, the driver-path launches and settle about 100 ms. A 1,048,576-record flush threshold
changed 32+8 generation by 5 ms only. With a native warm-up the first instrumented launches fall
into the measured request: 2+2 zero 0.1547 s with native warm-up against 0.1442 / 0.1450 s with
an instrumented warm-up.

## Synthetic truth cases (tests/gpu/wait_stats_live_test.cu)

| package | commit | tier | profile | result | record |
|---|---|---|---|---|---|
| s0 | e57f608 | synthetic (WAITACC 8.1 cases) | single channel + one a3-parameter pool | 19 cases: 16 with a verdict, 8 green (legacy, T1r, T2, T2b, T5a, T6, T8, T9) and 8 red (T1, T2-a3, T2b-a3, T3, T3b, T3c, T4, T5b); T7 (3 cases) recorded only | [r0-s0-e57f608-synth.json](fastpath/r0-s0-e57f608-synth.json) |

Run: `flock <lock> <build>/tests/gpu/wait_stats_live_test --cases all --json <file>`
(or `ctest -R wait_stats_synthetic` with `-DHBFSIM_GPU_LOCK=<lock>`; exit 77 and
ctest "skipped" without a visible GPU). `--list` prints the cases. All cases
together take under 1 s of GPU time once the PTX is in the driver's JIT cache
(the first run on a machine spends about 18 s compiling it).

"Exposed" is the device's estimate of how much longer the launch is because of
modeled waits; until the v2 wait counters exist it is `critical_wait_ns`.
Checks on counters the device does not report yet are listed under
`unavailable` in the JSON and do not decide a case. Times: median of three
native launches, one nominal launch (three for T5b, five for T7), one
zero-injected launch; RTX PRO 6000, fast build (MQSim, timing futures,
thermal, SASS lifter, UCIe off), integration/main e36f199 + this commit.

| case | kernel | truth ns | exposed ns | native / nominal / zero-injected ms | verdict | failing check |
|---|---|---:|---:|---|---|---|
| T1 | 64 warps resident, k 16, d 500 us | 8,000,000 | 8,000,000 | 0.012 / 8.166 / 0.154 | red | realized 511,431,424 below charged 512,000,000 (bracket [charged, 1.01 x charged]) |
| T1r | T1 twice | 16,000,000 | 16,000,000 | - / 8.165 / - | green | |
| T2 | 1,504 warps, k 16, d 20 us | 320,000 | 320,000 | 0.011 / 0.497 / 0.270 | green | nominal kernel 0.497 ms against the 0.5 ms bound (margin 0.6 %) |
| T2b | 4,096 warps, k 16, d 20 us | 320,000 | 320,000 | 0.019 / 0.810 / 0.708 | green | |
| T2-a3 | T2 on one pool (20 us, 1.536 TB/s, 1 stack, page filter) | 320,000 | 9,258,433 | 0.010 / 9.433 / 9.495 | red | charged 8,420,219,939 = 17.5x the latency-bound 481,280,000 (17.5-17.7x over three runs); exposed outside [320,000, 392,192] |
| T2b-a3 | T2b on the same pool | 320,000 | 61,854,054 | 0.018 / 62.039 / 61.431 | red | charged 185,829,519,956 = 141.8x 1,310,720,000 (140-144x over three runs); exposed outside [320,000, 516,608] |
| T3 | 3,008 one-warp blocks, 48 KiB shared, 8 groups, k 16, d 500 us | 64,000,000 | 8,000,000 | 0.049 / 65.205 / 1.148 | red | exposed is one group's value |
| T3b | 48,000 one-warp blocks, 11 groups, k 4, d 20 us | 880,000 | 80,000 | 0.049 / 2.282 / 2.117 | red | exposed is one group's value |
| T3c | 6,016 one-warp blocks, 2 groups, k 16, d 20 us | 640,000 | 320,000 | 0.025 / 1.318 / 1.085 | red | exposed is one group's value |
| T4 | 64 warps, k 16, d 100 us, 4,096 ns per request | 4,194,304 | 4,053,280 | 0.010 / 4.214 / 0.164 | red | exposed -3.36 % (bracket [0.98, 1.00]); charged 251,279,776 below 0.97 x 260,177,920 |
| T5a | 64 warps, even k 16, odd k 4, d 500 us | 8,000,000 | 8,000,000 | 0.010 / 8.161 / 0.156 | green | |
| T5b | 32 warps 4 reads; 32 warps read, 16 ms spin, read | 1,000,000 | 2,000,000 | 16.000 / 17.019 / 16.019 | red | exposed is the largest per-warp wait; wall(nominal) - wall(native) = 1.019 ms passes |
| T6 | two streams, each 376 one-warp blocks, k 16, d 500 us | 8,000,000 per launch | 8,000,000 + 8,000,000 | - / 8.181 (pair) / - | green | overlap not detected (counter unavailable) |
| T7n1/n8/n32 | 188 x 1,024 threads, n warps per block read 200 us, all spin ~2 ms | none | 200,000 each | see record | recorded | physical (nominal - native) in the record: 15.4 us, -28.9 us, 244.0 us; over four runs 8.8-19.5 us, -126.0 to -2.5 us, 122.1-244.0 us |
| T8 | 70 launches, k 2 | 70,000,000 | 70,000,000 | - / 1.024 / - | green | |
| T9 | T2 under zero-injected wait | - | 320,000 | - / - / 0.258 | green (counters); V1 rejection is a harness test | |
| legacy | the original four checks | 8,000,000 | 8,000,000 | - / 8.185 / 0.153 | green | |

Observations (from these runs; causes marked as inferred are not yet tested):

- The single-channel latency-bound cases (T2, T2b, T5a) charge exactly the
  latency on this tree; the loop-free channel reservation of pkg/perfdev is
  in it. The pool path (T2-a3, T2b-a3) still over-charges and is slow even
  with zero-injected wait (9.5 ms and 61-62 ms per launch against 0.27 and
  0.71 ms on the single channel). Inferred cause: arch_pool.hpp reserve_tail
  is still a compare-and-swap retry loop on one stack tail, and the request
  time is sampled before arch_access (WAITACC 3, R2-01, and 5.2).
- T3, T3b, T3c report the exposed wait of one group of resident blocks: the
  per-launch maximum over warps cannot see blocks that run in succession
  (WAITACC R2-02). T5b reports the largest per-warp wait (2 ms) where the
  kernel is 1.019 ms longer than native.
- T4: the kernel itself is 4.214 ms (truth 4.194 ms) but the per-warp sum is
  low by about 8.8 us per step, the size of the helper's own time per step at
  64 warps (zero-injected T1: 0.154 ms / 16 steps = 9.6 us).
- T7: native launches of this kernel alone vary between about 1.86 and
  1.99 ms (bimodal), so the physical difference has noise of the size of the
  200 us signal at n = 8; the V5 margin in the record uses the spread.

## Wait delivery (package h0)

Rows of package h0 (wait delivery; see [H0-wait-delivery.md](H0-wait-delivery.md)).
When this file is merged with the harness version, keep every row.

| package | commit | tier | profile | case | zero ms (median) | nominal ms (median) | nominal - zero ms | modeled delay ms | tokens / outputs | record |
|---|---|---|---|---|---:|---:|---:|---:|---|---|
| h0 | 20b383c (before poll fix) | micro | a3, 200 us | K1 | 10.590 | 19.018 | 8.428 | 0.80 | checksums equal | [json](fastpath/r0-h0-20b383c-micro-a3L200us.json) |
| h0 | 20b383c (before poll fix) | micro | a3, 2 ms | K1 | 10.787 | 32.986 | 22.199 | 8.0 | checksums equal | [json](fastpath/r0-h0-20b383c-micro-a3L2ms.json) |
| h0 | b357310 | micro | a3, 20 us | K1 | 10.029 | 10.703 | 0.674 | 0.08 | checksums equal | [json](fastpath/r0-h0-b357310-micro-a3L20us.json) |
| h0 | b357310 | micro | a3, 200 us | K1 | 10.638 | 10.317 | -0.321 | 0.80 | checksums equal | [json](fastpath/r0-h0-b357310-micro-a3L200us.json) |
| h0 | b357310 | micro | a3, 2 ms | K1 | 10.792 | 23.632 | 12.840 | 8.0 | checksums equal | [json](fastpath/r0-h0-b357310-micro-a3L2ms.json) |
| h0 | b357310 | model 2+2 all | a3, 20 us | request | 2948.3 | 2948.0 | -0.4 | about 8 (ESTIMATED) | equal | [json](fastpath/r0-h0-model-a3-latency-sweep.json) |
| h0 | b357310 | model 2+2 all | a3, 2 ms | request | 2948.3 | 3232.6 | 284.3 | about 790 (2.06 x 2 ms x 192, ESTIMATED) | equal | [json](fastpath/r0-h0-model-a3-latency-sweep.json) |
| h0 | b357310 | model 2+2 all | a3, 20 ms | request | 2948.3 | 10874.4 | 7926.1 | 8823 (critical wait reported) | equal | [json](fastpath/r0-h0-model-a3-latency-sweep.json) |

## fused_moe on the helper path: loop-free pool tail and pre-filter (package kx)

Package kx targets the per-launch overhead of the device helper (the
default FAST path, and the only one for configurations that settle mode
refuses: no architecture pool, an HBM cache, the filter off, request
accounting on). Attribution of the 155x-643x zero-wait dilation on
fused_moe_kernel (package kp): 67-85 % of the added time was warps spinning
on one 64-bit word, the stack tail of the a3 pool, in the compare-and-swap
retry loop of `arch_pool.hpp` `reserve_tail` (a3 has one stack, so every
first touch of a page in a launch reserved the same word); the rest was the
per-call validation chain and request accounting.

Changes, in order (records `r1-kx-*`):

1. `09e4ed4`: pkg/s0 (synthetic truth cases) and pkg/rc (inline pre-filter,
   `HBFSIM_FAST_PREFILTER=1|2`) merged; the pre-filter and the settle area
   share the last word of the snapshot head (`fast_area_address`), settle
   mode owns it when it is selected.
2. `3b64f1c`: the device-helper PTX commands take nvcc's dependency file.
   Before, editing `arch_pool.hpp` (or any header other than the two
   listed) left the old helper PTX in an incremental build.
3. `b78953a`: `reserve_tail` without a retry loop: fetch_max of the earliest
   start when the tail is behind, then one fetch_add (the rule of
   `reserve_channel` on the single channel).
4. `915b51d`: pkg/h0 merged (host liveness flags polled once per 10 ms of
   waiting instead of 100 us).

Kernel tier, fused_moe_kernel with Qwen3-30B expert shapes, a3, request
accounting off, 3 + 20 launches, zero_injected median / native median.
Outputs bitwise equal to native in every row; charged pages equal to the
analytic distinct 4 KiB pages at M=2 in every row and at every M with the
pre-filter (the helper alone over-charges by up to 0.4 % at M >= 32
through filter-set overflow, as before). eGPU columns: bpftime memcapture
with its site regex widened to the same accesses, empty probe / per-thread
counter (package ko, same GPU, same bench).

| shape | helper before | helper, loop-free tail | pre-filter 1 before | pre-filter 1, loop-free | pre-filter 2, loop-free | settle | eGPU empty / counter |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2-w13 | 641.9x | 33.4x | 627.1x | 4.8x | 4.3x | 1.2x | 4.5x / 5.7x |
| M2-w2 | 301.3x | 27.9x | 308.2x | 5.2x | 4.9x | 1.5x | 4.4x / 5.3x |
| M32-w13 | 215.9x | 26.5x | 234.1x | 2.8x | 2.8x | 1.1x | 3.2x / 3.7x |
| M32-w2 | 183.2x | 22.3x | 205.3x | 3.8x | 3.8x | 1.1x | 3.7x / 4.5x |
| M256-w13 | 191.1x | 27.0x | 168.0x | 2.1x | 2.2x | 1.0x | 2.8x / 3.3x |
| M256-w2 | 163.2x | 19.5x | 157.9x | 2.5x | 2.4x | 1.2x | 3.4x / 4.0x |

- The loop-free tail alone takes the helper from 155x-642x to 20x-33x.
  The pre-filter without it changes little (the first touch of each page
  still reached the spinning tail); with it, the helper path is at or below
  eGPU's empty probe on five shapes and below its per-thread counter on all
  six (pre-filter 2: M2-w2 4.9x against 4.4x empty).
- Request accounting on (validation cells): helper 603x-153x before, 76x-46x
  after; the pre-filter does not skip calls while accounting is on, so
  pre-filter 2 with accounting is 85x-46x. Accounting counters are still
  context-wide system-scope atomics (see package ko for the per-SM form).
- Synthetic truth cases (`wait_stats_live_test`): T2-a3 and T2b-a3, the
  pool-path cases, were red (charged 17.7x and 141x the latency-bound value,
  zero-injected launch 9.5 ms and 61 ms); after the loop-free tail both are
  green: charged exactly 481,280,000 and 1,310,720,000 ns, exposed 320,000 ns
  (the truth), zero-injected launch 0.240 ms and 0.588 ms. Red cases left:
  T1, T3, T3b, T3c, T4, T5b (wait-counter definitions, plan item I3).

Delay delivered, nominal minus zero_injected in ms per launch (M2-w13,
M2-w2, M32-w13, M32-w2, M256-w13, M256-w2), pre-filter 2 at `915b51d`:

| profile | prescribed | pre-filter 2 | pre-filter 2 with .maxnreg (diagnostic) | settle |
|---|---|---|---|---|
| a3 with a 4.096 GB/s pool | 24.576, 12.288, 173.568, 86.784, 196.608, 98.304 | 24.387, 12.160, 172.304, 85.918, 194.957, 97.436 | - | 24.577, 12.289, 173.569, 86.784, 196.611, 98.305 (sel) |
| a3 with a 2 ms read latency | in-kernel waits of R-A: 3.977, 3.992, 19.826, 23.876, 15.885, 19.957 | 7.902, 7.947, 31.099, 39.465, 22.982, 31.480 | 3.920, 3.939, 18.549, 23.160, 14.684, 19.351 | 4.000, 4.001, 20.002, 28.000, 20.002, 24.000 (sel) |
| a3 (20 us) | settle rule: 0.074, 0.040, 0.521, 0.280, 0.590, 0.295 | 0.020, 0.032, 0.059, 0.073, 0.073, 0.053 | 0.012, 0.010, 0.106, 0.075, 0.133, 0.059 | 0.074, 0.041, 0.522, 0.281, 0.588, 0.295 |

- Bandwidth-bound: -0.8 % to -1.0 % of pages x transfer time. Before the
  loop-free tail the same check was not measurable (the zero-wait launch
  alone was 10-150 ms).
- Latency-bound at 2 ms: 1.15x-2.0x the in-kernel waits R-A delivers at
  native occupancy. Cause: the helper call raises fused_moe_kernel from 40
  to 96 registers (86/94 to 128 at M=256), fewer CTAs are resident, and the
  launch waits once per extra wave (M2-w13 and M2-w2 would run in 2 waves
  instead of 1, 2 x 4 ms; inferred from the register counts, not measured
  per wave). Diagnostic: the same staged PTX with `.maxnreg` set to
  the native count rounded up to 8 (added by hand, not in the pass)
  delivers 3.92-23.16 ms, within 2-8 % of R-A, but spills 700-1,116 bytes
  and raises the zero-wait dilation to 4.1x-7.4x. Settle mode computes the
  waves from native limits instead.
- At 20 us the in-kernel waits are mostly hidden behind the kernel's own
  work, as with R-A.

Micro tier (access-cost benchmark, a3, zero_injected median ms; ~0.13 ms of
every instrumented launch is host work inside the event window): helper
before K1 10.530, K2 39.969, K3 4.398, K4 7.411, K5 40.443, K6 1.343; helper
loop-free 9.883, 15.389, 4.401, 2.553, 15.452, 1.342; pre-filter 2
loop-free 9.835, 15.005, 4.415, 0.307, 0.357, 0.140. K1-K3 have request
accounting on (the pre-filter does not skip then).

Model tier (Qwen3-30B, 2 + 2 tokens, experts of all 48 layers, a3, partial
policy, request accounting off, 2 repeats, tokens equal to native in every
cell; record `r1-kx-915b51d-model-a3-all.json`): generation native 0.0886 /
0.0893 s; helper path zero_injected 0.4542 / 0.4563 s (B0 2.9459 s);
pre-filter 2 zero_injected 0.4482 / 0.4602 s, nominal 0.4567 / 0.4618 s.
Like settle mode (0.4560 s in the sel round), the request is now bound by
per-launch host work, so the pre-filter no longer changes the model tier.

## Settle as the default FAST implementation (round setdef)

Tree e3a41e9 (base cbce320; later commits tests and docs only), Release build,
RTX PRO 6000. Settle is now chosen by the PTX pass whenever the run names a
profile it models (`HBFSIM_FAST_PROFILE`, exported by run_matrix.py,
run_access_cost.py and prefetch_hit_check.py; `docs/perf/fast-settle.md`).
Changes measured here: waves counted with the native kernel's register limit
and over busy blocks only; request accounting filled in settle mode.

Kernel tier, delay delivered at a 2 ms read latency (nominal - zero, ms)
against the in-kernel physical waits of the inline first-touch prototype R-A
(round sel; SEL's settle was 1.006 / 1.002 / 1.009 / 1.173 / 1.259 / 1.203 of R-A):

| shape | native ms | zero ms | dilation | settle added | R-A added | settle / R-A |
|---|---:|---:|---:|---:|---:|---:|
| M2-w13 | 0.0532 | 0.0635 | 1.19 | 3.999 | 3.977 | 1.005 |
| M2-w2 | 0.0327 | 0.0512 | 1.56 | 4.000 | 3.992 | 1.002 |
| M32-w13 | 0.4731 | 0.5028 | 1.06 | 20.000 | 19.826 | 1.009 |
| M32-w2 | 0.2396 | 0.2662 | 1.11 | 24.001 | 23.876 | 1.005 |
| M256-w13 | 0.7915 | 0.8141 | 1.03 | 15.999 | 15.885 | 1.007 |
| M256-w2 | 0.3768 | 0.4342 | 1.15 | 20.000 | 19.957 | 1.002 |

Outputs bitwise equal native in every case and mode; pages exactly the
analytic count; nominal - zero equals the recorded delay within 0.01 ms at
20 us (a3) and within 0.003 % at 1 us per page (a3-bw4g). The register limit
does not bind on these shapes; the change that closed the gap is counting
waves over busy blocks (fused_moe_kernel's padding blocks return before any
load).

Micro tier (a3, zero wait, ms per launch, 5 + 30 launches): K1 0.087, K2
0.096, K3 0.069, K4 0.081, K5 0.094, K6 0.069 (native 0.016-0.048); M1
violations none (service_requests / in_range_accesses = 1/1,024 on K1, now
that settle fills request accounting). Control: the round-sel merged tree
(also Release) gives K1 0.080, K3 0.073 in the same session, so the drop from
the 0.166 of the earlier settle rows comes from the Release builds of round
i12, not from this round; K1 here is about 0.008 ms above that control
(request accounting on in K1).

Model tier (Qwen3-30B, experts of all 48 layers, a3, partial policy, 3
repeats, run_arch_smoke.py exit 0 in all six runs: verify PASS with settle
cells, prefetch_hit PASS with the helper chosen for a1):

| request | native gen s | zero gen s | dilation | modeled accesses | critical wait / request |
|---|---:|---:|---:|---:|---:|
| 2+2 | 0.0913 | 0.4563 | 5.0 | 654,704,640 | 9.105 ms |
| 32+8 | 0.3426 | 1.7990 | 5.3 | 3,261,726,720 | 45.822 ms |

The in-range access count of the 2+2 request equals the helper path's count
at B0 (654,704,640). The 32+8 modeled delay fell from 52.830 ms (round sel)
to 45.822 ms with the busy-block waves. Generation time is unchanged against
round sel (0.4560 / 1.7857 s): it is host-bound, and nominal - zero (1.9 ms
and -11.5 ms) does not measure the delay (fast-settle.md, "Overlap").

## Round 2 merge: host path, settle default, helper tail and pre-filter (round r2, merge2)

Tree 08ece53 = integration/main cbce320 + merges of pkg/host, pkg/kx (which
brings pkg/s0, pkg/rc and pkg/h0) and pkg/setdef, plus one fix found while
merging: the snapshot word shared by settle mode and the pre-filter
(`ControlSnapshotHead::fast_area_address`) is now given to whichever
implementation the PTX pass chose (`fast_impl::prefilter_owns_fast_area`).
Before the fix, a run that named a settle profile and also set
`HBFSIM_FAST_PREFILTER` got settle kernels from the pass and the pre-filter
descriptor from the runtime; the K0 bench then failed with "CUDA error:
unspecified launch failure" on the merge commit and runs with the exact
delay after the fix (record `a3-lat2ms-auto-pf2`).

Release build, FAST flags (MQSim, futures, thermal, SASS lifter, UCIe off),
RTX PRO 6000, agent with patch 0007 for the micro and model tiers. Settle is
chosen by the pass from the named profile (`HBFSIM_FAST_IMPL` unset) in the
micro and model runs; the K0 bench sets `HBFSIM_FAST_IMPL=settle`.

Model tier (Qwen3-30B, experts of all 48 layers, a3, partial policy,
run_arch_smoke.py, 3 repeats, exit 0 in all six runs, tokens equal native in
all 18 cells; median generation s, min-max in brackets):

| request | native | zero_injected | nominal | added (zero - native) | added at e36f199 | reduction | target |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2+2 | 0.0893 (0.0881-0.0902) | 0.1493 (0.1478-0.1495) | 0.1491 (0.1473-0.1528) | 0.0600 | 2.854 | 47.6x | <= 0.143 met |
| 32+8 | 0.3413 (0.3391-0.3417) | 0.5477 (0.5465-0.5483) | 0.5494 (0.5492-0.5563) | 0.2064 | 9.742 | 47.2x | <= 0.487 met |

Generation slowdown 1.67x (2+2) and 1.60x (32+8). Cell wall after the lock:
native 25.8-26.5 s, zero 28.1-28.8 s (2+2); native 26.1-26.9 s, zero
28.5-29.4 s (32+8). Settled delay per request 9.105 ms (2+2) and 45.822 ms
(32+8); realized in the nominal cells 9.108-9.109 ms and 45.834-45.835 ms;
realized 0 in the zero cells. Nominal - zero generation is -0.2 ms and
+1.7 ms: the request is bound by host work and the settled waits overlap it,
so the wall-clock difference does not show the delay (model check of the
records false, as in round fr2).

Kernel tier (K0 bench, fused_moe, a3, accounting off, 3 + 20 launches,
outputs bitwise equal native and pages exactly the analytic count in every
row):

| shape | native ms | settle zero dilation | eGPU empty probe | helper + pre-filter 2 zero dilation | B0 helper dilation | settle nominal - zero at a3, ms (settled) | at 2 ms latency | at 4.096 GB/s (pages x 1 us) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M2-w13 | 0.0532 | 1.15 | 4.5 | 4.31 | 643 | 0.0737 (0.0737) | 4.0008 | 24.577 (24.576) |
| M2-w2 | 0.0327 | 1.56 | 4.4 | 4.88 | 364 | 0.0400 (0.0400) | 4.0008 | 12.289 (12.288) |
| M32-w13 | 0.4731 | 1.07 | 3.2 | 2.77 | 226 | 0.5202 (0.5207) | 19.9997 | 173.569 (173.568) |
| M32-w2 | 0.2396 | 1.12 | 3.7 | 3.76 | 198 | 0.2601 (0.2604) | 23.9995 | 86.783 (86.784) |
| M256-w13 | 0.7890 | 1.03 | 2.8 | 2.18 | 184 | 0.5908 (0.5898) | 16.0010 | 196.608 (196.608) |
| M256-w2 | 0.3768 | 1.15 | 3.4 | 2.42 | 155 | 0.2949 (0.2949) | 19.9997 | 98.304 (98.304) |

The 2 ms column equals the settled delay (4 / 4 / 20 / 24 / 16 / 20 ms)
within 0.002 ms. The helper with pre-filter 2 delivers pages x 1 us at
4.096 GB/s within -0.8 % to -1.1 % (record `a3-bw4g-helper-pf2`).

Micro tier (access-cost bench, a3, 5 + 30 launches, zero_injected median ms):
K1 0.079, K2 0.085, K3 0.061, K4 0.071, K5 0.085, K6 0.061 (native
0.015-0.048); eGPU-class targets K1 <= 0.287, K2 <= 0.214, K3 / K6 <= 0.193
met (B0: 9.89, 58.2, 4.21, 1.71). Nominal - zero against the settled delay:
K1 0.080 / 0.080, K2 0.050 / 0.049, K4 0.080 / 0.080, K5 0.049 / 0.049 ms;
checksum mismatches 0; M1 violations none.

Truth kernels: settle_live_test PASS (failures 0, including the delay,
wave, accounting and overlap cases); access_accounting_live_test PASS;
wait_stats_live_test --cases all FAIL with the same red set as round kx
(T1, T3, T3b, T3c, T4, T5b; single-channel helper cases whose counter
definitions belong to the wait-accounting work), green legacy, T1r, T2,
T2b, T2-a3, T2b-a3, T5a, T6, T8, T9 (record `r2-merge2-08ece53-synth.json`).

## Records

| round | package | commit | tier | profile | case | mode | native ms | median ms (range) | dilation | ns / in-range lane | ns / out-of-range lane | outputs equal | added ns measured / expected | contended | record |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---|---|
| b0 | i0 | 7967faf | micro | flash | K1 | zero_injected | 0.0163 | 9.927 (9.902-9.950) | 607.7 | 0.591 | - | yes | - | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | flash | K3 | zero_injected | 0.0161 | 4.499 (4.479-4.521) | 278.9 | - | 0.267 | yes | - | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | flash | K2 | zero_injected | 0.0474 | 54.410 (54.351-54.509) | 1147.7 | 3.240 | - | yes | - | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | flash | K4 | zero_injected | 0.0158 | 5.398 (5.345-5.599) | 340.8 | 0.321 | - | yes | - | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | flash | K6 | zero_injected | 0.0165 | 1.495 (1.490-1.507) | 90.6 | - | 0.088 | yes | - | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | flash | K5 | zero_injected | 0.0467 | 54.400 (54.342-54.436) | 1165.2 | 3.240 | - | yes | - | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | flash | K1 | nominal | 0.0163 | 16.928 (16.916-17.003) | 1036.2 | 1.008 | - | yes | 7001168 / 16777216 | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | flash | K3 | nominal | 0.0161 | 4.204 (4.191-4.213) | 260.7 | - | 0.250 | yes | -294592 / 0 | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | flash | K2 | nominal | 0.0474 | 550.319 (547.844-551.724) | 11608.2 | 32.799 | - | yes | 495909306 / 536870912 | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | flash | K4 | nominal | 0.0158 | 16.953 (16.920-17.009) | 1070.3 | 1.010 | - | yes | 11554928 / 16777216 | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | flash | K6 | nominal | 0.0165 | 1.495 (1.488-1.509) | 90.7 | - | 0.088 | yes | 704 / 0 | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | flash | K5 | nominal | 0.0467 | 550.431 (548.271-553.800) | 11789.6 | 32.805 | - | yes | 496030737 / 536870912 | no | [b0-i0-7967faf-micro-flash.json](fastpath/b0-i0-7967faf-micro-flash.json) |
| b0 | i0 | 7967faf | micro | a3 | K1 | zero_injected | 0.0167 | 9.984 (9.860-10.116) | 597.7 | 0.594 | - | yes | - | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | micro | a3 | K3 | zero_injected | 0.0164 | 4.207 (4.196-4.225) | 255.8 | - | 0.250 | yes | - | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | micro | a3 | K2 | zero_injected | 0.0481 | 40.844 (39.106-44.813) | 848.6 | 2.432 | - | yes | - | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | micro | a3 | K4 | zero_injected | 0.0165 | 7.862 (7.741-7.963) | 476.1 | 0.468 | - | yes | - | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | micro | a3 | K6 | zero_injected | 0.0164 | 1.495 (1.490-1.503) | 91.2 | - | 0.088 | yes | - | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | micro | a3 | K5 | zero_injected | 0.0481 | 40.418 (38.749-42.011) | 840.4 | 2.406 | - | yes | - | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | micro | a3 | K1 | nominal | 0.0167 | 10.664 (10.566-10.788) | 638.4 | 0.635 | - | yes | 680720 / 80000 | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | micro | a3 | K3 | nominal | 0.0164 | 4.496 (4.483-4.505) | 273.3 | - | 0.267 | yes | 288320 / 0 | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | micro | a3 | K2 | nominal | 0.0481 | 39.729 (37.921-41.397) | 825.5 | 2.365 | - | yes | -1114016 / 43691 | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | micro | a3 | K4 | nominal | 0.0165 | 7.741 (7.653-7.888) | 468.8 | 0.460 | - | yes | -121248 / 80000 | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | micro | a3 | K6 | nominal | 0.0164 | 1.493 (1.489-1.499) | 91.1 | - | 0.088 | yes | -2096 / 0 | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | micro | a3 | K5 | nominal | 0.0481 | 40.498 (37.855-43.598) | 842.0 | 2.411 | - | yes | 80864 / 43691 | no | [b0-i0-7967faf-micro-a3.json](fastpath/b0-i0-7967faf-micro-a3.json) |
| b0 | i0 | 7967faf | model | a3 / all | qwen-all | native | 90.4750 | 90.475 (88.7-91.2) | 1.0 | - | - | yes | - | no | [b0-i0-7967faf-model-a3-all.json](fastpath/b0-i0-7967faf-model-a3-all.json) |
| b0 | i0 | 7967faf | model | a3 / all | qwen-all | zero_injected | 90.4750 | 2945.949 (2944.5-2946.0) | 32.6 | 4.361 | - | yes | - | no | [b0-i0-7967faf-model-a3-all.json](fastpath/b0-i0-7967faf-model-a3-all.json) |
| b0 | i0 | 7967faf | model | a3 / all | qwen-all | nominal | 90.4750 | 2948.346 (2947.3-2949.3) | 32.6 | 4.365 | - | yes | 2397293 / 2733759845 | no | [b0-i0-7967faf-model-a3-all.json](fastpath/b0-i0-7967faf-model-a3-all.json) |
| b0 | i0 | 7967faf | model | a3 / L03 | qwen-L03 | native | 88.9595 | 88.960 (88.9-96.8) | 1.0 | - | - | yes | - | no | [b0-i0-7967faf-model-a3-L03.json](fastpath/b0-i0-7967faf-model-a3-L03.json) |
| b0 | i0 | 7967faf | model | a3 / L03 | qwen-L03 | zero_injected | 88.9595 | 647.209 (632.6-652.3) | 7.3 | 11.005 | - | yes | - | no | [b0-i0-7967faf-model-a3-L03.json](fastpath/b0-i0-7967faf-model-a3-L03.json) |
| b0 | i0 | 7967faf | model | a3 / L03 | qwen-L03 | nominal | 88.9595 | 633.756 (628.7-708.5) | 7.1 | 10.740 | - | yes | -13453374 / 204844042 | no | [b0-i0-7967faf-model-a3-L03.json](fastpath/b0-i0-7967faf-model-a3-L03.json) |
| i1 | i12 | 8b376a7 | model | a3 / all | qwen-all | native | 88.1873 | 88.187 (88.0-89.5) | 1.0 | - | - | yes | - | no | [i1-i12-8b376a7-model-a3-all.json](fastpath/i1-i12-8b376a7-model-a3-all.json) |
| i1 | i12 | 8b376a7 | model | a3 / all | qwen-all | zero_injected | 88.1873 | 2998.624 (2998.2-3398.2) | 34.0 | 4.445 | - | yes | - | no | [i1-i12-8b376a7-model-a3-all.json](fastpath/i1-i12-8b376a7-model-a3-all.json) |
| i1 | i12 | 8b376a7 | model | a3 / all | qwen-all | nominal | 88.1873 | 2998.244 (2997.7-3000.3) | 34.0 | 4.445 | - | yes | -380750 / 2762749656 | no | [i1-i12-8b376a7-model-a3-all.json](fastpath/i1-i12-8b376a7-model-a3-all.json) |
| i2 | i12 | 69338f6 | model | a3 / all | qwen-all | native | 88.8046 | 88.805 (88.2-89.0) | 1.0 | - | - | yes | - | no | [i2-i12-69338f6-model-a3-all.json](fastpath/i2-i12-69338f6-model-a3-all.json) |
| i2 | i12 | 69338f6 | model | a3 / all | qwen-all | zero_injected | 88.8046 | 2992.526 (2822.3-2994.3) | 33.7 | 4.435 | - | yes | - | no | [i2-i12-69338f6-model-a3-all.json](fastpath/i2-i12-69338f6-model-a3-all.json) |
| i2 | i12 | 69338f6 | model | a3 / all | qwen-all | nominal | 88.8046 | 2823.324 (2821.7-2993.8) | 31.8 | 4.177 | - | yes | -169202014 / 2597166074 | no | [i2-i12-69338f6-model-a3-all.json](fastpath/i2-i12-69338f6-model-a3-all.json) |
| i2 | i12 | 69338f6 | micro | a3 | K1 | zero_injected | 0.0169 | 9.884 (9.720-9.980) | 585.0 | 0.588 | - | yes | - | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i2 | i12 | 69338f6 | micro | a3 | K3 | zero_injected | 0.0168 | 4.117 (4.102-4.124) | 245.5 | - | 0.244 | yes | - | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i2 | i12 | 69338f6 | micro | a3 | K2 | zero_injected | 0.0474 | 40.582 (38.177-65.572) | 856.6 | 2.416 | - | yes | - | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i2 | i12 | 69338f6 | micro | a3 | K4 | zero_injected | 0.0153 | 7.768 (7.650-7.894) | 506.8 | 0.462 | - | yes | - | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i2 | i12 | 69338f6 | micro | a3 | K6 | zero_injected | 0.0158 | 1.404 (1.401-1.410) | 88.7 | - | 0.083 | yes | - | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i2 | i12 | 69338f6 | micro | a3 | K5 | zero_injected | 0.0477 | 39.879 (38.229-42.689) | 835.6 | 2.374 | - | yes | - | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i2 | i12 | 69338f6 | micro | a3 | K1 | nominal | 0.0169 | 10.496 (10.414-10.595) | 621.2 | 0.625 | - | yes | 611616 / 80000 | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i2 | i12 | 69338f6 | micro | a3 | K3 | nominal | 0.0168 | 4.399 (4.385-4.408) | 262.4 | - | 0.261 | yes | 282368 / 0 | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i2 | i12 | 69338f6 | micro | a3 | K2 | nominal | 0.0474 | 40.010 (37.882-42.154) | 844.5 | 2.382 | - | yes | -571920 / 43691 | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i2 | i12 | 69338f6 | micro | a3 | K4 | nominal | 0.0153 | 7.700 (7.594-7.831) | 502.3 | 0.458 | - | yes | -67696 / 80000 | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i2 | i12 | 69338f6 | micro | a3 | K6 | nominal | 0.0158 | 1.406 (1.396-1.412) | 88.7 | - | 0.083 | yes | 1216 / 0 | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i2 | i12 | 69338f6 | micro | a3 | K5 | nominal | 0.0477 | 40.123 (37.587-87.170) | 840.7 | 2.389 | - | yes | 243807 / 43691 | no | [i2-i12-69338f6-micro-a3.json](fastpath/i2-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K1 | zero_injected | 0.0169 | 9.964 (9.823-10.027) | 589.7 | 0.593 | - | yes | - | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K3 | zero_injected | 0.0165 | 4.201 (4.192-4.223) | 254.4 | - | 0.249 | yes | - | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K2 | zero_injected | 0.0481 | 39.635 (37.413-42.122) | 824.1 | 2.360 | - | yes | - | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K4 | zero_injected | 0.0166 | 7.471 (7.366-7.808) | 449.4 | 0.444 | - | yes | - | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K6 | zero_injected | 0.0164 | 1.428 (1.423-1.433) | 87.3 | - | 0.084 | yes | - | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K5 | zero_injected | 0.0481 | 40.165 (38.212-42.808) | 835.1 | 2.391 | - | yes | - | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K1 | nominal | 0.0169 | 10.602 (10.526-10.742) | 627.5 | 0.631 | - | yes | 638112 / 80000 | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K3 | nominal | 0.0165 | 4.482 (4.472-4.495) | 271.5 | - | 0.266 | yes | 281024 / 0 | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K2 | nominal | 0.0481 | 39.732 (37.702-41.622) | 826.1 | 2.365 | - | yes | 97281 / 43691 | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K4 | nominal | 0.0166 | 7.795 (7.721-7.926) | 468.9 | 0.464 | - | yes | 324512 / 80000 | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K6 | nominal | 0.0164 | 1.492 (1.487-1.495) | 91.2 | - | 0.088 | yes | 63472 / 0 | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| i1 | i12 | 69338f6 | micro | a3 | K5 | nominal | 0.0481 | 40.563 (38.345-43.049) | 843.4 | 2.415 | - | yes | 398848 / 43691 | no | [i1-i12-69338f6-micro-a3.json](fastpath/i1-i12-69338f6-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K1 | zero_injected | 0.0172 | 0.166 (0.163-0.171) | 9.7 | 0.009 | - | yes | - | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K3 | zero_injected | 0.0171 | 0.157 (0.155-0.160) | 9.2 | - | 0.008 | yes | - | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K2 | zero_injected | 0.0482 | 0.183 (0.180-0.191) | 3.8 | 0.008 | - | yes | - | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K4 | zero_injected | 0.0169 | 0.166 (0.164-0.170) | 9.8 | 0.009 | - | yes | - | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K6 | zero_injected | 0.0168 | 0.157 (0.155-0.160) | 9.4 | - | 0.008 | yes | - | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K5 | zero_injected | 0.0482 | 0.183 (0.182-0.187) | 3.8 | 0.008 | - | yes | - | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K1 | nominal | 0.0172 | 0.247 (0.245-0.250) | 14.4 | 0.014 | - | yes | 81152 / 80000 | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K3 | nominal | 0.0171 | 0.157 (0.155-0.161) | 9.2 | - | 0.008 | yes | -176 / 0 | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K2 | nominal | 0.0482 | 0.233 (0.230-0.236) | 4.8 | 0.011 | - | yes | 49408 / 43691 | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K4 | nominal | 0.0169 | 0.248 (0.246-0.253) | 14.7 | 0.014 | - | yes | 81632 / 80000 | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K6 | nominal | 0.0168 | 0.157 (0.156-0.161) | 9.4 | - | 0.008 | yes | 96 / 0 | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3 | K5 | nominal | 0.0482 | 0.232 (0.229-0.237) | 4.8 | 0.011 | - | yes | 48576 / 43691 | no | [r1-rb-6608452-micro-a3.json](fastpath/r1-rb-6608452-micro-a3.json) |
| r1 | rb | 6608452 | micro | a3-accumulate | K1 | nominal | 0.0170 | 0.167 (0.165-0.173) | 9.8 | 0.009 | - | yes | - / 80000 | no | [r1-rb-6608452-micro-a3-accumulate.json](fastpath/r1-rb-6608452-micro-a3-accumulate.json) |
| r1 | rb | 6608452 | micro | a3-accumulate | K3 | nominal | 0.0168 | 0.158 (0.156-0.162) | 9.4 | - | 0.008 | yes | - / 0 | no | [r1-rb-6608452-micro-a3-accumulate.json](fastpath/r1-rb-6608452-micro-a3-accumulate.json) |
| r1 | rb | 6608452 | micro | a3-accumulate | K2 | nominal | 0.0481 | 0.184 (0.181-0.188) | 3.8 | 0.008 | - | yes | - / 43691 | no | [r1-rb-6608452-micro-a3-accumulate.json](fastpath/r1-rb-6608452-micro-a3-accumulate.json) |
| r1 | rb | 6608452 | micro | a3-accumulate | K4 | nominal | 0.0169 | 0.166 (0.164-0.171) | 9.8 | 0.009 | - | yes | - / 80000 | no | [r1-rb-6608452-micro-a3-accumulate.json](fastpath/r1-rb-6608452-micro-a3-accumulate.json) |
| r1 | rb | 6608452 | micro | a3-accumulate | K6 | nominal | 0.0168 | 0.158 (0.156-0.163) | 9.4 | - | 0.008 | yes | - / 0 | no | [r1-rb-6608452-micro-a3-accumulate.json](fastpath/r1-rb-6608452-micro-a3-accumulate.json) |
| r1 | rb | 6608452 | micro | a3-accumulate | K5 | nominal | 0.0480 | 0.183 (0.180-0.188) | 3.8 | 0.008 | - | yes | - / 43691 | no | [r1-rb-6608452-micro-a3-accumulate.json](fastpath/r1-rb-6608452-micro-a3-accumulate.json) |
| r1 | rb | 6608452 | kernel | a3 | M2-w13 | zero_injected | 0.0532 | 0.0614 (0.0614-0.0635) | 1.15 | - | - | yes | - | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3 | M2-w13 | nominal | 0.0532 | 0.1352 (0.1349-0.1372) | 2.54 | - | - | yes | 73728 / 65536 | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3 | M2-w2 | zero_injected | 0.0327 | 0.0492 (0.0492-0.0512) | 1.50 | - | - | yes | - | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3 | M2-w2 | nominal | 0.0327 | 0.0901 (0.0901-0.0901) | 2.75 | - | - | yes | 40959 / 32768 | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3 | M32-w13 | zero_injected | 0.4731 | 0.5018 (0.4997-0.5038) | 1.06 | - | - | yes | - | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3 | M32-w13 | nominal | 0.4731 | 1.0220 (1.0199-1.0260) | 2.16 | - | - | yes | 520192 / 462848 | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3 | M32-w2 | zero_injected | 0.2396 | 0.2632 (0.2621-0.2642) | 1.10 | - | - | yes | - | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3 | M32-w2 | nominal | 0.2396 | 0.5243 (0.5222-0.5245) | 2.19 | - | - | yes | 261135 / 231424 | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3 | M256-w13 | zero_injected | 0.7900 | 0.8131 (0.8067-0.8194) | 1.03 | - | - | yes | - | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3 | M256-w13 | nominal | 0.7900 | 1.4013 (1.3956-1.4072) | 1.77 | - | - | yes | 588288 / 524288 | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3 | M256-w2 | zero_injected | 0.3758 | 0.4321 (0.4321-0.4342) | 1.15 | - | - | yes | - | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3 | M256-w2 | nominal | 0.3758 | 0.7270 (0.7248-0.7291) | 1.93 | - | - | yes | 294911 / 262144 | no | [r1-rb-6608452-kernel-a3.json](fastpath/r1-rb-6608452-kernel-a3.json) |
| r1 | rb | 6608452 | kernel | a3-lat20ms | M2-w13 | zero_injected | 0.0532 | 0.0614 (0.0612-0.0635) | 1.15 | - | - | yes | - | no | [r1-rb-6608452-kernel-a3-lat20ms.json](fastpath/r1-rb-6608452-kernel-a3-lat20ms.json) |
| r1 | rb | 6608452 | kernel | a3-lat20ms | M2-w13 | nominal | 0.0532 | 40.0630 (40.0610-40.0650) | 752.84 | - | - | yes | 40001536 / 20000000 | no | [r1-rb-6608452-kernel-a3-lat20ms.json](fastpath/r1-rb-6608452-kernel-a3-lat20ms.json) |
| r1 | rb | 6608452 | kernel | a3-lat20ms | M2-w2 | zero_injected | 0.0327 | 0.0492 (0.0492-0.0512) | 1.50 | - | - | yes | - | no | [r1-rb-6608452-kernel-a3-lat20ms.json](fastpath/r1-rb-6608452-kernel-a3-lat20ms.json) |
| r1 | rb | 6608452 | kernel | a3-lat20ms | M2-w2 | nominal | 0.0327 | 40.0507 (40.0506-40.0518) | 1223.44 | - | - | yes | 40001537 / 20000000 | no | [r1-rb-6608452-kernel-a3-lat20ms.json](fastpath/r1-rb-6608452-kernel-a3-lat20ms.json) |
| r1 | rb | 6608452 | kernel | a3-lat20ms | M32-w13 | zero_injected | 0.4731 | 0.5018 (0.5016-0.5038) | 1.06 | - | - | yes | - | no | [r1-rb-6608452-kernel-a3-lat20ms.json](fastpath/r1-rb-6608452-kernel-a3-lat20ms.json) |
| r1 | rb | 6608452 | kernel | a3-lat20ms | M32-w13 | nominal | 0.4731 | 120.5033 (120.5012-120.5044) | 254.73 | - | - | yes | 120001535 / 20000000 | no | [r1-rb-6608452-kernel-a3-lat20ms.json](fastpath/r1-rb-6608452-kernel-a3-lat20ms.json) |
| r1 | rb | 6608452 | kernel | a3-lat20ms | M32-w2 | zero_injected | 0.2396 | 0.2621 (0.2621-0.2642) | 1.09 | - | - | yes | - | no | [r1-rb-6608452-kernel-a3-lat20ms.json](fastpath/r1-rb-6608452-kernel-a3-lat20ms.json) |
| r1 | rb | 6608452 | kernel | a3-lat20ms | M32-w2 | nominal | 0.2396 | 160.2652 (160.2641-160.2652) | 668.93 | - | - | yes | 160003069 / 20000000 | no | [r1-rb-6608452-kernel-a3-lat20ms.json](fastpath/r1-rb-6608452-kernel-a3-lat20ms.json) |
| r1 | rb | 6608452 | model | a3 | Qwen3-30B 2+2 all layers | zero_injected | 0.0885 (gen s) | 0.6392 (0.6332-0.6404) | 7.22 | - | - | yes | - | no | [r1-rb-6608452-model-a3.json](fastpath/r1-rb-6608452-model-a3.json) |
| r1 | rb | 6608452 | model | a3 | Qwen3-30B 2+2 all layers | nominal (apply) | 0.0885 (gen s) | 0.6368 (0.6319-0.6420) | 7.19 | - | - | yes | -2456319 / 9105408 | no | [r1-rb-6608452-model-a3.json](fastpath/r1-rb-6608452-model-a3.json) |
| r1 | rb | 6608452 | model | a3 | Qwen3-30B 2+2 all layers | accumulate | 0.0885 (gen s) | 0.6413 (0.6413-0.6413) | 7.24 | - | - | yes | - | no | [r1-rb-6608452-model-a3.json](fastpath/r1-rb-6608452-model-a3.json) |
| r1 | rb | 6608452 | model | a3 L=2ms | Qwen3-30B 2+2 all layers | nominal (apply) | 0.0885 (gen s) | 0.8158 (0.8158-0.8158) | 9.21 | - | - | yes | 178511140 / 768000000 | no | [r1-rb-6608452-model-a3.json](fastpath/r1-rb-6608452-model-a3.json) |
| r1 | rb | 6608452 | model | a3 L=2ms | Qwen3-30B 2+2 all layers | zero_injected | 0.0885 (gen s) | 0.6372 (0.6372-0.6372) | 7.20 | - | - | yes | - | no | [r1-rb-6608452-model-a3.json](fastpath/r1-rb-6608452-model-a3.json) |
| sel | main | e36f199 | micro | a3 | K1 | zero_injected | 0.0167 | 10.579 (10.410-10.728) | 632.1 | 0.630 | - | yes | - | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | main | e36f199 | micro | a3 | K3 | zero_injected | 0.0166 | 4.484 (4.472-4.494) | 270.5 | - | 0.266 | yes | - | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | main | e36f199 | micro | a3 | K2 | zero_injected | 0.0468 | 40.080 (37.555-42.064) | 856.1 | 2.386 | - | yes | - | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | main | e36f199 | micro | a3 | K4 | zero_injected | 0.0165 | 7.831 (7.707-7.934) | 473.3 | 0.466 | - | yes | - | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | main | e36f199 | micro | a3 | K6 | zero_injected | 0.0157 | 1.492 (1.486-1.499) | 95.1 | - | 0.088 | yes | - | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | main | e36f199 | micro | a3 | K5 | zero_injected | 0.0472 | 39.869 (37.479-41.770) | 844.1 | 2.374 | - | yes | - | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | main | e36f199 | micro | a3 | K1 | nominal | 0.0167 | 10.108 (9.877-10.679) | 604.0 | 0.602 | - | yes | -470928 / 80000 | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | main | e36f199 | micro | a3 | K3 | nominal | 0.0166 | 4.204 (4.191-4.217) | 253.6 | - | 0.250 | yes | -279984 / 0 | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | main | e36f199 | micro | a3 | K2 | nominal | 0.0468 | 39.487 (37.607-41.959) | 843.5 | 2.351 | - | yes | -593023 / 43691 | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | main | e36f199 | micro | a3 | K4 | nominal | 0.0165 | 7.777 (7.691-7.918) | 470.1 | 0.463 | - | yes | -53904 / 80000 | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | main | e36f199 | micro | a3 | K6 | nominal | 0.0157 | 1.428 (1.422-1.435) | 91.0 | - | 0.084 | yes | -64096 / 0 | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | main | e36f199 | micro | a3 | K5 | nominal | 0.0472 | 40.231 (38.177-41.669) | 851.8 | 2.395 | - | yes | 362383 / 43691 | no | [sel-main-e36f199-micro-a3.json](fastpath/sel-main-e36f199-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K1 | zero_injected | 0.0164 | 0.185 (0.183-0.190) | 11.3 | 0.010 | - | yes | - | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K3 | zero_injected | 0.0165 | 0.158 (0.156-0.162) | 9.6 | - | 0.008 | yes | - | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K2 | zero_injected | 0.0481 | 0.203 (0.200-0.207) | 4.2 | 0.009 | - | yes | - | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K4 | zero_injected | 0.0165 | 0.186 (0.184-0.190) | 11.3 | 0.010 | - | yes | - | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K6 | zero_injected | 0.0167 | 0.159 (0.158-0.164) | 9.5 | - | 0.009 | yes | - | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K5 | zero_injected | 0.0479 | 0.203 (0.198-0.208) | 4.2 | 0.009 | - | yes | - | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K1 | nominal | 0.0164 | 0.248 (0.246-0.254) | 15.2 | 0.014 | - | yes | 63920 / 80000 | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K3 | nominal | 0.0165 | 0.159 (0.157-0.163) | 9.6 | - | 0.008 | yes | 688 / 0 | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K2 | nominal | 0.0481 | 0.203 (0.201-0.211) | 4.2 | 0.009 | - | yes | 224 / 43691 | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K4 | nominal | 0.0165 | 0.247 (0.244-0.253) | 14.9 | 0.014 | - | yes | 61168 / 80000 | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K6 | nominal | 0.0167 | 0.157 (0.155-0.160) | 9.4 | - | 0.008 | yes | -2080 / 0 | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | ra | 041dcde | micro | a3 | K5 | nominal | 0.0479 | 0.204 (0.202-0.210) | 4.3 | 0.009 | - | yes | 1856 / 43691 | no | [sel-ra-041dcde-micro-a3.json](fastpath/sel-ra-041dcde-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K1 | zero_injected | 0.0166 | 0.168 (0.165-0.172) | 10.1 | 0.009 | - | yes | - | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K3 | zero_injected | 0.0153 | 0.157 (0.155-0.159) | 10.2 | - | 0.008 | yes | - | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K2 | zero_injected | 0.0460 | 0.184 (0.181-0.187) | 4.0 | 0.008 | - | yes | - | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K4 | zero_injected | 0.0168 | 0.165 (0.163-0.170) | 9.8 | 0.009 | - | yes | - | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K6 | zero_injected | 0.0168 | 0.156 (0.153-0.160) | 9.3 | - | 0.008 | yes | - | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K5 | zero_injected | 0.0466 | 0.184 (0.181-0.188) | 3.9 | 0.008 | - | yes | - | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K1 | nominal | 0.0166 | 0.247 (0.244-0.251) | 14.8 | 0.014 | - | yes | 79008 / 80000 | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K3 | nominal | 0.0153 | 0.157 (0.154-0.161) | 10.2 | - | 0.008 | yes | -0 / 0 | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K2 | nominal | 0.0460 | 0.233 (0.230-0.236) | 5.0 | 0.011 | - | yes | 48272 / 43691 | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K4 | nominal | 0.0168 | 0.247 (0.245-0.250) | 14.7 | 0.014 | - | yes | 82144 / 80000 | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K6 | nominal | 0.0168 | 0.157 (0.156-0.159) | 9.3 | - | 0.008 | yes | 1472 / 0 | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rb | 2337862 | micro | a3 | K5 | nominal | 0.0466 | 0.232 (0.229-0.235) | 5.0 | 0.011 | - | yes | 47808 / 43691 | no | [sel-rb-2337862-micro-a3.json](fastpath/sel-rb-2337862-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K1 | zero_injected | 0.0164 | 9.448 (9.390-9.481) | 577.8 | 0.562 | - | yes | - | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K3 | zero_injected | 0.0163 | 4.232 (4.205-4.261) | 259.1 | - | 0.251 | yes | - | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K2 | zero_injected | 0.0475 | 24.279 (22.374-25.982) | 511.3 | 1.444 | - | yes | - | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K4 | zero_injected | 0.0164 | 6.241 (6.189-6.309) | 381.7 | 0.371 | - | yes | - | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K6 | zero_injected | 0.0166 | 0.260 (0.257-0.263) | 15.6 | - | 0.014 | yes | - | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K5 | zero_injected | 0.0473 | 18.327 (16.027-20.666) | 387.6 | 1.090 | - | yes | - | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K1 | nominal | 0.0164 | 10.040 (10.004-10.097) | 614.0 | 0.597 | - | yes | 592176 / 80000 | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K3 | nominal | 0.0163 | 4.517 (4.492-4.562) | 276.5 | - | 0.268 | yes | 285024 / 0 | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K2 | nominal | 0.0475 | 23.836 (22.348-24.855) | 501.9 | 1.418 | - | yes | -442672 / 43691 | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K4 | nominal | 0.0164 | 6.540 (6.483-6.632) | 399.9 | 0.389 | - | yes | 298400 / 80000 | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K6 | nominal | 0.0166 | 0.261 (0.258-0.265) | 15.7 | - | 0.015 | yes | 1568 / 0 | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | rc | 5269be2 | micro | a3 | K5 | nominal | 0.0473 | 18.134 (16.326-20.641) | 383.5 | 1.078 | - | yes | -193089 / 43691 | no | [sel-rc-5269be2-micro-a3.json](fastpath/sel-rc-5269be2-micro-a3.json) |
| sel | main | e36f199 | kernel | a3 | M2-w13 | zero_injected | 0.0573 | 32.0553 (31.9463-32.2310) | 559.31 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3 | M2-w13 | nominal | 0.0573 | 34.0398 (33.7805-34.2858) | 593.94 | - | - | yes | 1984512 / 65536 | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3 | M2-w2 | zero_injected | 0.0327 | 11.0817 (11.0402-11.1929) | 338.52 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3 | M2-w2 | nominal | 0.0327 | 11.8779 (11.7866-12.0069) | 362.84 | - | - | yes | 796160 / 32768 | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3 | M32-w13 | zero_injected | 0.4725 | 106.8795 (105.7788-107.2578) | 226.18 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3 | M32-w13 | nominal | 0.4725 | 106.0367 (105.4325-106.5627) | 224.40 | - | - | yes | -842751 / 462848 | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3 | M32-w2 | zero_injected | 0.2396 | 48.3758 (48.0627-48.8860) | 201.92 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3 | M32-w2 | nominal | 0.2396 | 48.7905 (47.9140-49.2673) | 203.65 | - | - | yes | 414719 / 231424 | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3 | M256-w13 | zero_injected | 0.7890 | 143.7076 (142.7594-144.3832) | 182.14 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3 | M256-w13 | nominal | 0.7890 | 144.4884 (143.5549-144.8751) | 183.13 | - | - | yes | 780800 / 524288 | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3 | M256-w2 | zero_injected | 0.3768 | 58.3926 (57.9078-58.6113) | 154.97 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3 | M256-w2 | nominal | 0.3768 | 58.0465 (57.6567-58.4392) | 154.05 | - | - | yes | -346113 / 262144 | yes | [sel-main-e36f199-kernel-a3.json](fastpath/sel-main-e36f199-kernel-a3.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M2-w13 | zero_injected | 0.0573 | 32.0553 (31.9463-32.2310) | 559.31 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M2-w13 | nominal | 0.0573 | 35.4038 (35.2808-35.5687) | 617.74 | - | - | yes | 3348463 / 24576000 | no | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M2-w2 | zero_injected | 0.0327 | 11.0817 (11.0402-11.1929) | 338.52 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M2-w2 | nominal | 0.0327 | 13.7672 (13.3339-14.1812) | 420.55 | - | - | yes | 2685440 / 12288000 | no | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M32-w13 | zero_injected | 0.4725 | 106.8795 (105.7788-107.2578) | 226.18 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M32-w13 | nominal | 0.4725 | 185.0394 (184.7306-185.4766) | 391.58 | - | - | yes | 78159874 / 173568000 | no | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M32-w2 | zero_injected | 0.2396 | 48.3758 (48.0627-48.8860) | 201.92 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M32-w2 | nominal | 0.2396 | 87.8577 (87.7885-87.9900) | 366.71 | - | - | yes | 39481853 / 86784000 | no | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M256-w13 | zero_injected | 0.7890 | 143.7076 (142.7594-144.3832) | 182.14 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M256-w13 | nominal | 0.7890 | 227.3229 (226.7865-228.3475) | 288.12 | - | - | yes | 83615234 / 196608000 | no | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M256-w2 | zero_injected | 0.3768 | 58.3926 (57.9078-58.6113) | 154.97 | - | - | yes | - | yes | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | main | e36f199 | kernel | a3-bw4g | M256-w2 | nominal | 0.3768 | 101.0319 (100.8966-101.1847) | 268.13 | - | - | yes | 42639360 / 98304000 | no | [sel-main-e36f199-kernel-a3-bw4g.json](fastpath/sel-main-e36f199-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3 | M2-w13 | zero_injected | 0.0573 | 0.0901 (0.0901-0.0922) | 1.57 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3 | M2-w13 | nominal | 0.0573 | 0.1167 (0.1147-0.1167) | 2.04 | - | - | yes | 26624 / 65536 | no | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3 | M2-w2 | zero_injected | 0.0327 | 0.0655 (0.0635-0.0655) | 2.00 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3 | M2-w2 | nominal | 0.0327 | 0.0962 (0.0962-0.0962) | 2.94 | - | - | yes | 30688 / 32768 | no | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3 | M32-w13 | zero_injected | 0.4725 | 0.5939 (0.5855-0.6042) | 1.26 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3 | M32-w13 | nominal | 0.4725 | 0.5959 (0.5939-0.6001) | 1.26 | - | - | yes | 2016 / 462848 | no | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3 | M32-w2 | zero_injected | 0.2396 | 0.2929 (0.2908-0.2969) | 1.22 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3 | M32-w2 | nominal | 0.2396 | 0.4137 (0.4096-0.4157) | 1.73 | - | - | yes | 120800 / 231424 | no | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3 | M256-w13 | zero_injected | 0.7890 | 0.9329 (0.9190-0.9450) | 1.18 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3 | M256-w13 | nominal | 0.7890 | 0.9544 (0.9501-0.9607) | 1.21 | - | - | yes | 21504 / 524288 | no | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3 | M256-w2 | zero_injected | 0.3768 | 0.4598 (0.4545-0.4631) | 1.22 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3 | M256-w2 | nominal | 0.3768 | 0.5775 (0.5714-0.5816) | 1.53 | - | - | yes | 117744 / 262144 | no | [sel-ra-041dcde-kernel-a3.json](fastpath/sel-ra-041dcde-kernel-a3.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M2-w13 | zero_injected | 0.0573 | 0.0901 (0.0901-0.0922) | 1.57 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M2-w13 | nominal | 0.0573 | 4.0668 (4.0662-4.0684) | 70.96 | - | - | yes | 3976704 / 2000000 | no | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M2-w2 | zero_injected | 0.0327 | 0.0655 (0.0635-0.0655) | 2.00 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M2-w2 | nominal | 0.0327 | 4.0571 (4.0560-4.0571) | 123.93 | - | - | yes | 3991520 / 2000000 | no | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M32-w13 | zero_injected | 0.4725 | 0.5939 (0.5855-0.6042) | 1.26 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M32-w13 | nominal | 0.4725 | 20.4201 (20.3553-20.4514) | 43.21 | - | - | yes | 19826176 / 2000000 | no | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M32-w2 | zero_injected | 0.2396 | 0.2929 (0.2908-0.2969) | 1.22 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M32-w2 | nominal | 0.2396 | 24.1690 (24.1662-24.1735) | 100.88 | - | - | yes | 23876080 / 2000000 | no | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M256-w13 | zero_injected | 0.7890 | 0.9329 (0.9190-0.9450) | 1.18 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M256-w13 | nominal | 0.7890 | 16.8177 (16.8090-16.8297) | 21.32 | - | - | yes | 15884800 / 2000000 | no | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M256-w2 | zero_injected | 0.3768 | 0.4598 (0.4545-0.4631) | 1.22 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-lat2ms | M256-w2 | nominal | 0.3768 | 20.4170 (20.4104-20.4198) | 54.19 | - | - | yes | 19957215 / 2000000 | no | [sel-ra-041dcde-kernel-a3-lat2ms.json](fastpath/sel-ra-041dcde-kernel-a3-lat2ms.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M2-w13 | zero_injected | 0.0573 | 0.0901 (0.0901-0.0922) | 1.57 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M2-w13 | nominal | 0.0573 | 24.6057 (24.6047-24.6057) | 429.33 | - | - | yes | 24515584 / 24576000 | no | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M2-w2 | zero_injected | 0.0327 | 0.0655 (0.0635-0.0655) | 2.00 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M2-w2 | nominal | 0.0327 | 12.3126 (12.3125-12.3136) | 376.12 | - | - | yes | 12247040 / 12288000 | no | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M32-w13 | zero_injected | 0.4725 | 0.5939 (0.5855-0.6042) | 1.26 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M32-w13 | nominal | 0.4725 | 173.5972 (173.5967-173.5987) | 367.37 | - | - | yes | 173003263 / 173568000 | no | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M32-w2 | zero_injected | 0.2396 | 0.2929 (0.2908-0.2969) | 1.22 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M32-w2 | nominal | 0.2396 | 86.8106 (86.8086-86.8106) | 362.34 | - | - | yes | 86517743 / 86784000 | no | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M256-w13 | zero_injected | 0.7890 | 0.9329 (0.9190-0.9450) | 1.18 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M256-w13 | nominal | 0.7890 | 196.6566 (196.6561-196.6572) | 249.25 | - | - | yes | 195723760 / 196608000 | no | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M256-w2 | zero_injected | 0.3768 | 0.4598 (0.4545-0.4631) | 1.22 | - | - | yes | - | yes | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | ra | 041dcde | kernel | a3-bw4g | M256-w2 | nominal | 0.3768 | 98.3388 (98.3378-98.3388) | 260.98 | - | - | yes | 97879038 / 98304000 | no | [sel-ra-041dcde-kernel-a3-bw4g.json](fastpath/sel-ra-041dcde-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3 | M2-w13 | zero_injected | 0.0573 | 0.0614 (0.0594-0.0617) | 1.07 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3 | M2-w13 | nominal | 0.0573 | 0.1352 (0.1331-0.1372) | 2.36 | - | - | yes | 73728 / 65536 | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3 | M2-w2 | zero_injected | 0.0327 | 0.0492 (0.0492-0.0512) | 1.50 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3 | M2-w2 | nominal | 0.0327 | 0.0901 (0.0901-0.0901) | 2.75 | - | - | yes | 40960 / 32768 | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3 | M32-w13 | zero_injected | 0.4725 | 0.5018 (0.4997-0.5040) | 1.06 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3 | M32-w13 | nominal | 0.4725 | 1.0220 (1.0217-1.0240) | 2.16 | - | - | yes | 520192 / 462848 | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3 | M32-w2 | zero_injected | 0.2396 | 0.2621 (0.2621-0.2642) | 1.09 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3 | M32-w2 | nominal | 0.2396 | 0.5243 (0.5222-0.5243) | 2.19 | - | - | yes | 262144 / 231424 | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3 | M256-w13 | zero_injected | 0.7890 | 0.8131 (0.8086-0.8172) | 1.03 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3 | M256-w13 | nominal | 0.7890 | 1.4029 (1.3995-1.4081) | 1.78 | - | - | yes | 589824 / 524288 | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3 | M256-w2 | zero_injected | 0.3768 | 0.4321 (0.4301-0.4344) | 1.15 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3 | M256-w2 | nominal | 0.3768 | 0.7270 (0.7250-0.7291) | 1.93 | - | - | yes | 294912 / 262144 | no | [sel-rb-2337862-kernel-a3.json](fastpath/sel-rb-2337862-kernel-a3.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M2-w13 | zero_injected | 0.0573 | 0.0614 (0.0594-0.0617) | 1.07 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M2-w13 | nominal | 0.0573 | 4.0622 (4.0602-4.0643) | 70.88 | - | - | yes | 4000768 / 2000000 | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M2-w2 | zero_injected | 0.0327 | 0.0492 (0.0492-0.0512) | 1.50 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M2-w2 | nominal | 0.0327 | 4.0499 (4.0489-4.0509) | 123.71 | - | - | yes | 4000768 / 2000000 | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M32-w13 | zero_injected | 0.4725 | 0.5018 (0.4997-0.5040) | 1.06 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M32-w13 | nominal | 0.4725 | 12.5020 (12.5000-12.5030) | 26.46 | - | - | yes | 12000224 / 2000000 | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M32-w2 | zero_injected | 0.2396 | 0.2621 (0.2621-0.2642) | 1.09 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M32-w2 | nominal | 0.2396 | 16.2642 (16.2630-16.2643) | 67.89 | - | - | yes | 16002049 / 2000000 | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M256-w13 | zero_injected | 0.7890 | 0.8131 (0.8086-0.8172) | 1.03 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M256-w13 | nominal | 0.7890 | 8.8136 (8.8064-8.8179) | 11.17 | - | - | yes | 8000496 / 2000000 | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M256-w2 | zero_injected | 0.3768 | 0.4321 (0.4301-0.4344) | 1.15 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-lat2ms | M256-w2 | nominal | 0.3768 | 12.4324 (12.4313-12.4344) | 32.99 | - | - | yes | 12000256 / 2000000 | no | [sel-rb-2337862-kernel-a3-lat2ms.json](fastpath/sel-rb-2337862-kernel-a3-lat2ms.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M2-w13 | zero_injected | 0.0573 | 0.0614 (0.0594-0.0617) | 1.07 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M2-w13 | nominal | 0.0573 | 24.6385 (24.6364-24.6396) | 429.90 | - | - | yes | 24577024 / 24576000 | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M2-w2 | zero_injected | 0.0327 | 0.0492 (0.0492-0.0512) | 1.50 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M2-w2 | nominal | 0.0327 | 12.3382 (12.3381-12.3392) | 376.90 | - | - | yes | 12289024 / 12288000 | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M32-w13 | zero_injected | 0.4725 | 0.5018 (0.4997-0.5040) | 1.06 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M32-w13 | nominal | 0.4725 | 174.0708 (174.0687-174.0718) | 368.37 | - | - | yes | 173569026 / 173568000 | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M32-w2 | zero_injected | 0.2396 | 0.2621 (0.2621-0.2642) | 1.09 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M32-w2 | nominal | 0.2396 | 87.0482 (87.0481-87.0492) | 363.33 | - | - | yes | 86786051 / 86784000 | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M256-w13 | zero_injected | 0.7890 | 0.8131 (0.8086-0.8172) | 1.03 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M256-w13 | nominal | 0.7890 | 197.4190 (197.4168-197.4262) | 250.22 | - | - | yes | 196605966 / 196608000 | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M256-w2 | zero_injected | 0.3768 | 0.4321 (0.4301-0.4344) | 1.15 | - | - | yes | - | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rb | 2337862 | kernel | a3-bw4g | M256-w2 | nominal | 0.3768 | 98.7366 (98.7361-98.7392) | 262.04 | - | - | yes | 98304498 / 98304000 | no | [sel-rb-2337862-kernel-a3-bw4g.json](fastpath/sel-rb-2337862-kernel-a3-bw4g.json) |
| sel | rc | 5269be2 | kernel | a3 | M2-w13 | zero_injected | 0.0573 | 33.3420 (33.1923-33.5664) | 581.76 | - | - | yes | - | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | rc | 5269be2 | kernel | a3 | M2-w13 | nominal | 0.0573 | 31.4132 (31.2536-31.6982) | 548.11 | - | - | yes | -1928705 / 65536 | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | rc | 5269be2 | kernel | a3 | M2-w2 | zero_injected | 0.0327 | 9.8580 (9.7997-10.2757) | 301.14 | - | - | yes | - | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | rc | 5269be2 | kernel | a3 | M2-w2 | nominal | 0.0327 | 9.2559 (9.2186-9.6203) | 282.74 | - | - | yes | -602112 / 32768 | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | rc | 5269be2 | kernel | a3 | M32-w13 | zero_injected | 0.4725 | 105.8007 (104.4738-106.7632) | 223.90 | - | - | yes | - | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | rc | 5269be2 | kernel | a3 | M32-w13 | nominal | 0.4725 | 105.0993 (104.4474-106.1969) | 222.41 | - | - | yes | -701435 / 462848 | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | rc | 5269be2 | kernel | a3 | M32-w2 | zero_injected | 0.2396 | 46.5167 (45.9969-47.1645) | 194.16 | - | - | yes | - | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | rc | 5269be2 | kernel | a3 | M32-w2 | nominal | 0.2396 | 46.6877 (46.2064-47.1536) | 194.87 | - | - | yes | 171009 / 231424 | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | rc | 5269be2 | kernel | a3 | M256-w13 | zero_injected | 0.7890 | 126.4440 (125.4525-130.5618) | 160.26 | - | - | yes | - | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | rc | 5269be2 | kernel | a3 | M256-w13 | nominal | 0.7890 | 133.1722 (130.8260-133.8148) | 168.79 | - | - | yes | 6728195 / 524288 | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | rc | 5269be2 | kernel | a3 | M256-w2 | zero_injected | 0.3768 | 56.4316 (55.9341-57.0890) | 149.77 | - | - | yes | - | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | rc | 5269be2 | kernel | a3 | M256-w2 | nominal | 0.3768 | 59.3152 (58.9196-60.2437) | 157.42 | - | - | yes | 2883570 / 262144 | no | [sel-rc-5269be2-kernel-a3.json](fastpath/sel-rc-5269be2-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M2-w13 | zero_injected | 0.0532 | 0.0614 (0.0594-0.0635) | 1.15 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M2-w13 | nominal | 0.0532 | 0.1352 (0.1331-0.1372) | 2.54 | - | - | yes | 73728 / 65536 | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M2-w2 | zero_injected | 0.0327 | 0.0492 (0.0492-0.0492) | 1.50 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M2-w2 | nominal | 0.0327 | 0.0901 (0.0901-0.0901) | 2.75 | - | - | yes | 40960 / 32768 | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M32-w13 | zero_injected | 0.4731 | 0.5018 (0.5018-0.5038) | 1.06 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M32-w13 | nominal | 0.4731 | 1.0240 (1.0220-1.0242) | 2.16 | - | - | yes | 522240 / 462848 | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M32-w2 | zero_injected | 0.2396 | 0.2642 (0.2621-0.2642) | 1.10 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M32-w2 | nominal | 0.2396 | 0.5427 (0.5427-0.5448) | 2.27 | - | - | yes | 278528 / 231424 | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M256-w13 | zero_injected | 0.7895 | 0.8110 (0.8069-0.8172) | 1.03 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M256-w13 | nominal | 0.7895 | 1.4014 (1.3988-1.4069) | 1.78 | - | - | yes | 590352 / 524288 | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M256-w2 | zero_injected | 0.3768 | 0.4321 (0.4301-0.4342) | 1.15 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3 | M256-w2 | nominal | 0.3768 | 0.7270 (0.7270-0.7291) | 1.93 | - | - | yes | 294912 / 262144 | no | [sel-sel-e28628d-kernel-a3.json](fastpath/sel-sel-e28628d-kernel-a3.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M2-w13 | zero_injected | 0.0532 | 0.0614 (0.0594-0.0635) | 1.15 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M2-w13 | nominal | 0.0532 | 4.0612 (4.0601-4.0623) | 76.32 | - | - | yes | 3999744 / 2000000 | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M2-w2 | zero_injected | 0.0327 | 0.0492 (0.0492-0.0492) | 1.50 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M2-w2 | nominal | 0.0327 | 4.0499 (4.0498-4.0509) | 123.71 | - | - | yes | 4000768 / 2000000 | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M32-w13 | zero_injected | 0.4731 | 0.5018 (0.5018-0.5038) | 1.06 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M32-w13 | nominal | 0.4731 | 20.5036 (20.5015-20.5047) | 43.34 | - | - | yes | 20001791 / 2000000 | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M32-w2 | zero_injected | 0.2396 | 0.2642 (0.2621-0.2642) | 1.10 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M32-w2 | nominal | 0.2396 | 28.2639 (28.2624-28.2655) | 117.97 | - | - | yes | 27999744 / 2000000 | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M256-w13 | zero_injected | 0.7895 | 0.8110 (0.8069-0.8172) | 1.03 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M256-w13 | nominal | 0.7895 | 20.8133 (20.8087-20.8180) | 26.36 | - | - | yes | 20002304 / 2000000 | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M256-w2 | zero_injected | 0.3768 | 0.4321 (0.4301-0.4342) | 1.15 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-lat2ms | M256-w2 | nominal | 0.3768 | 24.4321 (24.4316-24.4338) | 64.84 | - | - | yes | 24000000 / 2000000 | no | [sel-sel-e28628d-kernel-a3-lat2ms.json](fastpath/sel-sel-e28628d-kernel-a3-lat2ms.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M2-w13 | zero_injected | 0.0532 | 0.0614 (0.0594-0.0635) | 1.15 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M2-w13 | nominal | 0.0532 | 24.6380 (24.6364-24.6405) | 462.98 | - | - | yes | 24576512 / 24576000 | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M2-w2 | zero_injected | 0.0327 | 0.0492 (0.0492-0.0492) | 1.50 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M2-w2 | nominal | 0.0327 | 12.3382 (12.3380-12.3392) | 376.90 | - | - | yes | 12289024 / 12288000 | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M32-w13 | zero_injected | 0.4731 | 0.5018 (0.5018-0.5038) | 1.06 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M32-w13 | nominal | 0.4731 | 174.0708 (174.0698-174.0728) | 367.97 | - | - | yes | 173569026 / 173568000 | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M32-w2 | zero_injected | 0.2396 | 0.2642 (0.2621-0.2642) | 1.10 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M32-w2 | nominal | 0.2396 | 87.0482 (87.0472-87.0502) | 363.33 | - | - | yes | 86784003 / 86784000 | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M256-w13 | zero_injected | 0.7895 | 0.8110 (0.8069-0.8172) | 1.03 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M256-w13 | nominal | 0.7895 | 197.4221 (197.4157-197.4262) | 250.07 | - | - | yes | 196611065 / 196608000 | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M256-w2 | zero_injected | 0.3768 | 0.4321 (0.4301-0.4342) | 1.15 | - | - | yes | - | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | kernel | a3-bw4g | M256-w2 | nominal | 0.3768 | 98.7366 (98.7361-98.7383) | 262.04 | - | - | yes | 98304513 / 98304000 | no | [sel-sel-e28628d-kernel-a3-bw4g.json](fastpath/sel-sel-e28628d-kernel-a3-bw4g.json) |
| sel | sel | e28628d | model | a3-settle / all | qwen-all | native | 91.3899 | 91.390 (88.9-97.6) | 1.0 | - | - | yes | - | no | [sel-sel-e28628d-model-a3-settle-all.json](fastpath/sel-sel-e28628d-model-a3-settle-all.json) |
| sel | sel | e28628d | model | a3-settle / all | qwen-all | zero_injected | 91.3899 | 456.043 (451.6-461.3) | 5.0 | - | - | yes | - | no | [sel-sel-e28628d-model-a3-settle-all.json](fastpath/sel-sel-e28628d-model-a3-settle-all.json) |
| sel | sel | e28628d | model | a3-settle / all | qwen-all | nominal | 91.3899 | 462.645 (460.1-573.5) | 5.1 | - | - | yes | 6602218 / 9105408 | no | [sel-sel-e28628d-model-a3-settle-all.json](fastpath/sel-sel-e28628d-model-a3-settle-all.json) |
| sel | sel | e28628d | model | a3-settle / all-32x8 | qwen-all-32x8 | native | 341.0361 | 341.036 (340.4-343.5) | 1.0 | - | - | yes | - | no | [sel-sel-e28628d-model-a3-settle-all-32x8.json](fastpath/sel-sel-e28628d-model-a3-settle-all-32x8.json) |
| sel | sel | e28628d | model | a3-settle / all-32x8 | qwen-all-32x8 | zero_injected | 341.0361 | 1785.719 (1782.6-1789.5) | 5.2 | - | - | yes | - | no | [sel-sel-e28628d-model-a3-settle-all-32x8.json](fastpath/sel-sel-e28628d-model-a3-settle-all-32x8.json) |
| sel | sel | e28628d | model | a3-settle / all-32x8 | qwen-all-32x8 | nominal | 341.0361 | 1790.296 (1789.2-1792.6) | 5.2 | - | - | yes | 4577277 / 52829888 | no | [sel-sel-e28628d-model-a3-settle-all-32x8.json](fastpath/sel-sel-e28628d-model-a3-settle-all-32x8.json) |
| fr2 | host | 1993d8b | model | a3-settle / all | qwen-all | native | 88.3121 | 88.312 (88.1-91.3) | 1.0 | - | - | yes | - | no | [fr2-host-1993d8b-model-a3-settle-all.json](fastpath/fr2-host-1993d8b-model-a3-settle-all.json) |
| fr2 | host | 1993d8b | model | a3-settle / all | qwen-all | zero_injected | 88.3121 | 147.129 (145.7-148.3) | 1.7 | - | - | yes | - | no | [fr2-host-1993d8b-model-a3-settle-all.json](fastpath/fr2-host-1993d8b-model-a3-settle-all.json) |
| fr2 | host | 1993d8b | model | a3-settle / all | qwen-all | nominal | 88.3121 | 146.600 (144.9-147.7) | 1.7 | - | - | yes | -528806 / 9105408 | no | [fr2-host-1993d8b-model-a3-settle-all.json](fastpath/fr2-host-1993d8b-model-a3-settle-all.json) |
| fr2 | host | 1993d8b | model | a3-settle / all-32x8 | qwen-all-32x8 | native | 340.0812 | 340.081 (339.8-340.5) | 1.0 | - | - | yes | - | no | [fr2-host-1993d8b-model-a3-settle-all-32x8.json](fastpath/fr2-host-1993d8b-model-a3-settle-all-32x8.json) |
| fr2 | host | 1993d8b | model | a3-settle / all-32x8 | qwen-all-32x8 | zero_injected | 340.0812 | 550.742 (550.1-604.5) | 1.6 | - | - | yes | - | no | [fr2-host-1993d8b-model-a3-settle-all-32x8.json](fastpath/fr2-host-1993d8b-model-a3-settle-all-32x8.json) |
| fr2 | host | 1993d8b | model | a3-settle / all-32x8 | qwen-all-32x8 | nominal | 340.0812 | 549.748 (549.3-551.8) | 1.6 | - | - | yes | -994238 / 52829888 | no | [fr2-host-1993d8b-model-a3-settle-all-32x8.json](fastpath/fr2-host-1993d8b-model-a3-settle-all-32x8.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K1 | zero_injected | 0.0169 | 0.067 (0.065-0.069) | 3.9 | 0.003 | - | yes | - | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K3 | zero_injected | 0.0165 | 0.060 (0.058-0.062) | 3.6 | - | 0.003 | yes | - | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K2 | zero_injected | 0.0488 | 0.084 (0.082-0.088) | 1.7 | 0.002 | - | yes | - | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K4 | zero_injected | 0.0154 | 0.067 (0.065-0.069) | 4.3 | 0.003 | - | yes | - | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K6 | zero_injected | 0.0161 | 0.060 (0.059-0.062) | 3.8 | - | 0.003 | yes | - | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K5 | zero_injected | 0.0486 | 0.085 (0.084-0.088) | 1.7 | 0.002 | - | yes | - | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K1 | nominal | 0.0169 | 0.148 (0.146-0.150) | 8.7 | 0.008 | - | yes | 81008 / 80000 | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K3 | nominal | 0.0165 | 0.060 (0.058-0.062) | 3.6 | - | 0.003 | yes | -64 / 0 | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K2 | nominal | 0.0488 | 0.134 (0.132-0.137) | 2.7 | 0.005 | - | yes | 49440 / 43691 | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K4 | nominal | 0.0154 | 0.146 (0.145-0.150) | 9.5 | 0.008 | - | yes | 79824 / 80000 | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K6 | nominal | 0.0161 | 0.061 (0.059-0.062) | 3.8 | - | 0.003 | yes | 112 / 0 | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| fr2 | host | 1993d8b | micro | a3-settle | K5 | nominal | 0.0486 | 0.134 (0.132-0.136) | 2.8 | 0.005 | - | yes | 49232 / 43691 | no | [fr2-host-1993d8b-micro-a3-settle.json](fastpath/fr2-host-1993d8b-micro-a3-settle.json) |
| r1 | rc | e36f199 | micro | a3 | K1 | zero_injected | 0.0169 | 10.604 (10.432-10.731) | 626.4 | 0.631 | - | yes | - | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | e36f199 | micro | a3 | K3 | zero_injected | 0.0164 | 4.481 (4.475-4.495) | 272.5 | - | 0.266 | yes | - | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | e36f199 | micro | a3 | K2 | zero_injected | 0.0491 | 39.873 (38.482-41.845) | 811.7 | 2.374 | - | yes | - | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | e36f199 | micro | a3 | K4 | zero_injected | 0.0163 | 7.822 (7.724-7.986) | 478.8 | 0.465 | - | yes | - | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | e36f199 | micro | a3 | K6 | zero_injected | 0.0167 | 1.494 (1.488-1.500) | 89.4 | - | 0.088 | yes | - | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | e36f199 | micro | a3 | K5 | zero_injected | 0.0479 | 40.510 (38.054-42.696) | 845.9 | 2.412 | - | yes | - | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | e36f199 | micro | a3 | K1 | nominal | 0.0169 | 10.625 (10.529-10.803) | 627.6 | 0.632 | - | yes | 20991 / 80000 | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | e36f199 | micro | a3 | K3 | nominal | 0.0164 | 4.483 (4.473-4.492) | 272.6 | - | 0.266 | yes | 1888 / 0 | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | e36f199 | micro | a3 | K2 | nominal | 0.0491 | 40.117 (38.622-43.600) | 816.7 | 2.388 | - | yes | 243841 / 43691 | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | e36f199 | micro | a3 | K4 | nominal | 0.0163 | 7.776 (7.695-7.904) | 476.0 | 0.463 | - | yes | -46064 / 80000 | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | e36f199 | micro | a3 | K6 | nominal | 0.0167 | 1.492 (1.487-1.498) | 89.3 | - | 0.088 | yes | -1888 / 0 | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | e36f199 | micro | a3 | K5 | nominal | 0.0479 | 40.816 (38.251-41.696) | 852.3 | 2.430 | - | yes | 305634 / 43691 | no | [r1-rc-e36f199-micro-a3.json](fastpath/r1-rc-e36f199-micro-a3.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K1 | zero_injected | 0.0153 | 10.591 (10.402-10.714) | 691.0 | 0.630 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K3 | zero_injected | 0.0152 | 4.487 (4.475-4.492) | 295.8 | - | 0.267 | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K2 | zero_injected | 0.0475 | 39.737 (38.603-41.920) | 837.1 | 2.366 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K4 | zero_injected | 0.0167 | 7.861 (7.745-7.941) | 470.2 | 0.468 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K6 | zero_injected | 0.0166 | 1.491 (1.488-1.498) | 89.9 | - | 0.088 | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K5 | zero_injected | 0.0461 | 39.901 (37.615-42.077) | 866.2 | 2.376 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K1 | nominal | 0.0153 | 10.598 (10.533-10.754) | 691.4 | 0.631 | - | yes | 7408 / 80000 | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K3 | nominal | 0.0152 | 4.487 (4.475-4.499) | 295.8 | - | 0.267 | yes | 688 / 0 | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K2 | nominal | 0.0475 | 39.564 (38.096-41.618) | 833.4 | 2.355 | - | yes | -173168 / 43691 | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K4 | nominal | 0.0167 | 7.802 (7.710-7.897) | 466.6 | 0.464 | - | yes | -59184 / 80000 | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K6 | nominal | 0.0166 | 1.492 (1.487-1.497) | 90.0 | - | 0.088 | yes | 1328 / 0 | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter0 | K5 | nominal | 0.0461 | 40.609 (38.866-43.264) | 881.6 | 2.418 | - | yes | 708498 / 43691 | no | [r1-rc-f6ed6d0-micro-a3-prefilter0.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter0.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K1 | zero_injected | 0.0167 | 10.122 (10.077-10.209) | 606.0 | 0.602 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K3 | zero_injected | 0.0164 | 4.513 (4.488-4.543) | 276.0 | - | 0.268 | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K2 | zero_injected | 0.0474 | 23.788 (22.292-25.405) | 501.4 | 1.415 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K4 | zero_injected | 0.0168 | 6.563 (6.477-6.630) | 391.0 | 0.390 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K6 | zero_injected | 0.0168 | 0.262 (0.259-0.265) | 15.6 | - | 0.015 | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K5 | zero_injected | 0.0481 | 17.685 (16.286-21.571) | 367.5 | 1.051 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K1 | nominal | 0.0167 | 10.058 (10.014-10.092) | 602.1 | 0.598 | - | yes | -64432 / 80000 | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K3 | nominal | 0.0164 | 4.518 (4.493-4.537) | 276.3 | - | 0.268 | yes | 4912 / 0 | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K2 | nominal | 0.0474 | 23.899 (22.775-25.110) | 503.8 | 1.422 | - | yes | 111393 / 43691 | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K4 | nominal | 0.0168 | 6.530 (6.473-6.599) | 389.1 | 0.388 | - | yes | -32928 / 80000 | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K6 | nominal | 0.0168 | 0.261 (0.258-0.265) | 15.6 | - | 0.015 | yes | -816 / 0 | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | a3-prefilter1 | K5 | nominal | 0.0481 | 18.013 (16.438-19.990) | 374.3 | 1.071 | - | yes | 327327 / 43691 | no | [r1-rc-f6ed6d0-micro-a3-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K1 | zero_injected | 0.0168 | 9.486 (9.440-9.551) | 564.7 | 0.564 | - | yes | - | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K3 | zero_injected | 0.0165 | 4.220 (4.202-4.255) | 255.4 | - | 0.251 | yes | - | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K2 | zero_injected | 0.0477 | 23.998 (22.780-25.816) | 503.3 | 1.428 | - | yes | - | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K4 | zero_injected | 0.0164 | 6.582 (6.531-6.617) | 401.0 | 0.391 | - | yes | - | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K6 | zero_injected | 0.0153 | 0.225 (0.223-0.228) | 14.7 | - | 0.013 | yes | - | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K5 | zero_injected | 0.0471 | 18.341 (16.253-20.924) | 389.5 | 1.090 | - | yes | - | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K1 | nominal | 0.0168 | 10.109 (10.053-10.169) | 601.8 | 0.602 | - | yes | 623168 / 80000 | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K3 | nominal | 0.0165 | 4.505 (4.480-4.530) | 272.6 | - | 0.268 | yes | 284880 / 0 | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K2 | nominal | 0.0477 | 24.105 (22.504-26.688) | 505.6 | 1.434 | - | yes | 106864 / 43691 | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K4 | nominal | 0.0164 | 6.596 (6.529-6.645) | 401.8 | 0.392 | - | yes | 14048 / 80000 | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K6 | nominal | 0.0153 | 0.228 (0.224-0.231) | 14.9 | - | 0.013 | yes | 2464 / 0 | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | 14aebab | micro | a3-prefilter2 | K5 | nominal | 0.0471 | 18.411 (16.183-21.267) | 391.0 | 1.095 | - | yes | 69807 / 43691 | no | [r1-rc-14aebab-micro-a3-prefilter2.json](fastpath/r1-rc-14aebab-micro-a3-prefilter2.json) |
| r1 | rc | e36f199 | micro | flash | K1 | zero_injected | 0.0166 | 9.292 (9.273-9.336) | 560.6 | 0.553 | - | yes | - | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | e36f199 | micro | flash | K3 | zero_injected | 0.0164 | 4.477 (4.192-4.492) | 273.8 | - | 0.266 | yes | - | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | e36f199 | micro | flash | K2 | zero_injected | 0.0483 | 58.155 (58.083-58.369) | 1203.9 | 3.463 | - | yes | - | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | e36f199 | micro | flash | K4 | zero_injected | 0.0163 | 5.098 (5.056-5.241) | 312.7 | 0.303 | - | yes | - | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | e36f199 | micro | flash | K6 | zero_injected | 0.0164 | 1.447 (1.439-1.456) | 88.1 | - | 0.085 | yes | - | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | e36f199 | micro | flash | K5 | zero_injected | 0.0475 | 54.408 (54.332-56.420) | 1145.0 | 3.240 | - | yes | - | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | e36f199 | micro | flash | K1 | nominal | 0.0166 | 16.921 (16.918-16.940) | 1020.8 | 1.008 | - | yes | 7629408 / 16777216 | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | e36f199 | micro | flash | K3 | nominal | 0.0164 | 4.209 (4.201-4.217) | 257.4 | - | 0.250 | yes | -268000 / 0 | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | e36f199 | micro | flash | K2 | nominal | 0.0483 | 550.134 (548.093-552.727) | 11389.0 | 32.788 | - | yes | 491978617 / 536870912 | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | e36f199 | micro | flash | K4 | nominal | 0.0163 | 16.915 (16.912-16.964) | 1037.5 | 1.007 | - | yes | 11816848 / 16777216 | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | e36f199 | micro | flash | K6 | nominal | 0.0164 | 1.493 (1.487-1.502) | 91.0 | - | 0.088 | yes | 46848 / 0 | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | e36f199 | micro | flash | K5 | nominal | 0.0475 | 551.369 (548.147-554.617) | 11602.9 | 32.861 | - | yes | 496960396 / 536870912 | no | [r1-rc-e36f199-micro-flash.json](fastpath/r1-rc-e36f199-micro-flash.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K1 | zero_injected | 0.0161 | 9.134 (9.082-9.188) | 567.5 | 0.543 | - | yes | - | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K3 | zero_injected | 0.0164 | 4.234 (4.213-4.268) | 258.9 | - | 0.251 | yes | - | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K2 | zero_injected | 0.0480 | 58.087 (58.041-58.201) | 1209.3 | 3.459 | - | yes | - | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K4 | zero_injected | 0.0166 | 5.282 (5.246-5.549) | 319.0 | 0.314 | - | yes | - | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K6 | zero_injected | 0.0166 | 0.263 (0.260-0.268) | 15.8 | - | 0.015 | yes | - | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K5 | zero_injected | 0.0471 | 58.014 (57.983-58.127) | 1231.2 | 3.455 | - | yes | - | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K1 | nominal | 0.0161 | 16.932 (16.925-17.003) | 1051.9 | 1.008 | - | yes | 7797968 / 16777216 | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K3 | nominal | 0.0164 | 4.509 (4.489-4.557) | 275.8 | - | 0.268 | yes | 275232 / 0 | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K2 | nominal | 0.0480 | 539.648 (538.775-540.265) | 11235.2 | 32.163 | - | yes | 481560997 / 536870912 | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K4 | nominal | 0.0166 | 16.914 (16.907-16.928) | 1021.4 | 1.007 | - | yes | 11631712 / 16777216 | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K6 | nominal | 0.0166 | 0.257 (0.254-0.260) | 15.4 | - | 0.014 | yes | -5936 / 0 | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0 | micro | flash-prefilter1 | K5 | nominal | 0.0471 | 539.945 (539.148-541.150) | 11458.9 | 32.180 | - | yes | 481930674 / 536870912 | no | [r1-rc-f6ed6d0-micro-flash-prefilter1.json](fastpath/r1-rc-f6ed6d0-micro-flash-prefilter1.json) |
| r1 | rc | f6ed6d0+ | micro | a3-prefilter1-diag-loopfree-tail | K1 | zero_injected | 0.0165 | 9.893 (9.797-10.019) | 598.6 | 0.589 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | micro | a3-prefilter1-diag-loopfree-tail | K2 | zero_injected | 0.0481 | 16.009 (15.032-16.172) | 332.9 | 0.951 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | micro | a3-prefilter1-diag-loopfree-tail | K4 | zero_injected | 0.0166 | 0.441 (0.439-0.444) | 26.5 | 0.025 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | micro | a3-prefilter1-diag-loopfree-tail | K6 | zero_injected | 0.0168 | 0.264 (0.262-0.269) | 15.7 | - | 0.015 | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | micro | a3-prefilter1-diag-loopfree-tail | K5 | zero_injected | 0.0492 | 0.500 (0.469-0.511) | 10.2 | 0.027 | - | yes | - | no | [r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | micro | a3-prefilter1-diag-loopfree-tail | K1 | nominal | 0.0165 | 9.914 (9.840-9.982) | 599.8 | 0.590 | - | yes | 20656 / 80000 | no | [r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | micro | a3-prefilter1-diag-loopfree-tail | K2 | nominal | 0.0481 | 16.193 (16.094-16.282) | 336.7 | 0.962 | - | yes | 183489 / 43691 | no | [r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | micro | a3-prefilter1-diag-loopfree-tail | K4 | nominal | 0.0166 | 0.605 (0.602-0.609) | 36.4 | 0.035 | - | yes | 163616 / 80000 | no | [r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | micro | a3-prefilter1-diag-loopfree-tail | K6 | nominal | 0.0168 | 0.263 (0.260-0.269) | 15.7 | - | 0.015 | yes | -1152 / 0 | no | [r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | micro | a3-prefilter1-diag-loopfree-tail | K5 | nominal | 0.0492 | 0.534 (0.514-0.562) | 10.9 | 0.029 | - | yes | 33872 / 43691 | no | [r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-micro-a3-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | 275c8fd+ | micro | a3-diag-call-not-uni | K1 | zero_injected | 0.0164 | 10.636 (10.442-10.735) | 650.4 | 0.633 | - | yes | - | no | [r1-rc-275c8fd-micro-a3-diag-call-not-uni.json](fastpath/r1-rc-275c8fd-micro-a3-diag-call-not-uni.json) |
| r1 | rc | 275c8fd+ | micro | a3-diag-call-not-uni | K2 | zero_injected | 0.0481 | 40.343 (38.384-42.770) | 838.5 | 2.402 | - | yes | - | no | [r1-rc-275c8fd-micro-a3-diag-call-not-uni.json](fastpath/r1-rc-275c8fd-micro-a3-diag-call-not-uni.json) |
| r1 | rc | 275c8fd+ | micro | a3-diag-call-not-uni | K4 | zero_injected | 0.0169 | 7.482 (7.360-7.625) | 441.6 | 0.445 | - | yes | - | no | [r1-rc-275c8fd-micro-a3-diag-call-not-uni.json](fastpath/r1-rc-275c8fd-micro-a3-diag-call-not-uni.json) |
| r1 | rc | 275c8fd+ | micro | a3-diag-call-not-uni | K5 | zero_injected | 0.0478 | 40.795 (38.144-42.698) | 853.6 | 2.429 | - | yes | - | no | [r1-rc-275c8fd-micro-a3-diag-call-not-uni.json](fastpath/r1-rc-275c8fd-micro-a3-diag-call-not-uni.json) |
| r1 | rc | 275c8fd+ | micro | a3-diag-call-not-uni | K1 | nominal | 0.0164 | 10.027 (9.888-10.156) | 613.2 | 0.597 | - | yes | -609087 / 80000 | no | [r1-rc-275c8fd-micro-a3-diag-call-not-uni.json](fastpath/r1-rc-275c8fd-micro-a3-diag-call-not-uni.json) |
| r1 | rc | 275c8fd+ | micro | a3-diag-call-not-uni | K2 | nominal | 0.0481 | 39.978 (37.812-41.651) | 830.9 | 2.380 | - | yes | -365154 / 43691 | no | [r1-rc-275c8fd-micro-a3-diag-call-not-uni.json](fastpath/r1-rc-275c8fd-micro-a3-diag-call-not-uni.json) |
| r1 | rc | 275c8fd+ | micro | a3-diag-call-not-uni | K4 | nominal | 0.0169 | 7.463 (7.351-7.561) | 440.5 | 0.444 | - | yes | -18400 / 80000 | no | [r1-rc-275c8fd-micro-a3-diag-call-not-uni.json](fastpath/r1-rc-275c8fd-micro-a3-diag-call-not-uni.json) |
| r1 | rc | 275c8fd+ | micro | a3-diag-call-not-uni | K5 | nominal | 0.0478 | 43.069 (40.996-44.442) | 901.2 | 2.564 | - | yes | 2273441 / 43691 | no | [r1-rc-275c8fd-micro-a3-diag-call-not-uni.json](fastpath/r1-rc-275c8fd-micro-a3-diag-call-not-uni.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M2-w13 | zero_injected | 0.0532 | 32.088 (31.942-32.303) | 603.0 | - | - | yes | - | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M2-w13 | nominal | 0.0532 | 34.100 (33.931-34.346) | 640.8 | - | - | yes | 2012159 / 65536 | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M2-w2 | zero_injected | 0.0327 | 11.204 (11.133-11.308) | 342.3 | - | - | yes | - | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M2-w2 | nominal | 0.0327 | 11.938 (11.868-12.085) | 364.7 | - | - | yes | 733696 / 32768 | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M32-w13 | zero_injected | 0.4731 | 106.365 (105.771-106.824) | 224.8 | - | - | yes | - | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M32-w13 | nominal | 0.4731 | 106.074 (105.387-111.730) | 224.2 | - | - | yes | -291325 / 462848 | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M32-w2 | zero_injected | 0.2396 | 48.652 (48.212-48.880) | 203.1 | - | - | yes | - | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M32-w2 | nominal | 0.2396 | 48.847 (48.442-50.650) | 203.9 | - | - | yes | 194559 / 231424 | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M256-w13 | zero_injected | 0.7915 | 143.664 (142.454-144.327) | 181.5 | - | - | yes | - | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M256-w13 | nominal | 0.7915 | 143.899 (142.978-145.310) | 181.8 | - | - | yes | 234489 / 524288 | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M256-w2 | zero_injected | 0.3778 | 58.372 (57.847-58.672) | 154.5 | - | - | yes | - | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | e36f199 | kernel | a3-noacc | M256-w2 | nominal | 0.3778 | 58.309 (57.863-58.951) | 154.3 | - | - | yes | -62977 / 262144 | no | [r1-rc-e36f199-kernel-a3-noacc.json](fastpath/r1-rc-e36f199-kernel-a3-noacc.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M2-w13 | zero_injected | 0.0532 | 33.380 (33.210-33.464) | 627.3 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M2-w13 | nominal | 0.0532 | 31.386 (31.077-31.530) | 589.8 | - | - | yes | -1994737 / 65536 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M2-w2 | zero_injected | 0.0327 | 9.839 (9.749-10.001) | 300.5 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M2-w2 | nominal | 0.0327 | 9.339 (9.171-9.619) | 285.3 | - | - | yes | -499712 / 32768 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M32-w13 | zero_injected | 0.4731 | 111.148 (110.407-111.983) | 235.0 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M32-w13 | nominal | 0.4731 | 105.382 (104.511-106.729) | 222.8 | - | - | yes | -5766148 / 462848 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M32-w2 | zero_injected | 0.2396 | 49.257 (48.984-49.622) | 205.6 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M32-w2 | nominal | 0.2396 | 46.482 (46.038-46.997) | 194.0 | - | - | yes | -2775040 / 231424 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M256-w13 | zero_injected | 0.7910 | 132.666 (131.831-133.819) | 167.7 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M256-w13 | nominal | 0.7910 | 127.015 (126.114-128.354) | 160.6 | - | - | yes | -5651455 / 524288 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M256-w2 | zero_injected | 0.3768 | 59.785 (58.876-60.488) | 158.7 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter1 | M256-w2 | nominal | 0.3768 | 56.121 (55.775-56.825) | 148.9 | - | - | yes | -3664383 / 262144 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M2-w13 | zero_injected | 0.0532 | 33.405 (33.208-33.654) | 627.7 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M2-w13 | nominal | 0.0532 | 31.423 (31.215-31.704) | 590.5 | - | - | yes | -1981422 / 65536 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M2-w2 | zero_injected | 0.0327 | 10.025 (9.915-10.257) | 306.2 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M2-w2 | nominal | 0.0327 | 9.415 (9.296-9.651) | 287.6 | - | - | yes | -610304 / 32768 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M32-w13 | zero_injected | 0.4731 | 110.416 (109.585-111.272) | 233.4 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M32-w13 | nominal | 0.4731 | 105.229 (104.714-106.090) | 222.4 | - | - | yes | -5187057 / 462848 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M32-w2 | zero_injected | 0.2396 | 49.991 (49.325-50.742) | 208.7 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M32-w2 | nominal | 0.2396 | 47.322 (46.807-47.933) | 197.5 | - | - | yes | -2669056 / 231424 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M256-w13 | zero_injected | 0.7931 | 133.710 (132.556-134.745) | 168.6 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M256-w13 | nominal | 0.7931 | 127.970 (126.784-128.694) | 161.4 | - | - | yes | -5739506 / 524288 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M256-w2 | zero_injected | 0.3768 | 60.378 (59.659-60.907) | 160.2 | - | - | yes | - | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-noacc-prefilter2 | M256-w2 | nominal | 0.3768 | 57.110 (56.271-57.487) | 151.6 | - | - | yes | -3268080 / 262144 | no | [r1-rc-14aebab-kernel-a3-noacc-prefilter2.json](fastpath/r1-rc-14aebab-kernel-a3-noacc-prefilter2.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M2-w13 | zero_injected | 0.0532 | 32.124 (31.892-32.325) | 603.7 | 5.097 | - | yes | - | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M2-w13 | nominal | 0.0532 | 34.110 (34.011-34.346) | 641.0 | 5.413 | - | yes | 1986046 / 65536 | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M2-w2 | zero_injected | 0.0327 | 9.269 (9.215-9.325) | 283.1 | 2.936 | - | yes | - | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M2-w2 | nominal | 0.0327 | 9.843 (9.755-9.914) | 300.7 | 3.118 | - | yes | 573952 / 32768 | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M32-w13 | zero_injected | 0.4731 | 96.836 (96.373-97.279) | 204.7 | 2.169 | - | yes | - | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M32-w13 | nominal | 0.4731 | 96.706 (95.947-97.591) | 204.4 | 2.166 | - | yes | -129536 / 462848 | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M32-w2 | zero_injected | 0.2396 | 40.848 (40.603-41.115) | 170.5 | 1.828 | - | yes | - | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M32-w2 | nominal | 0.2396 | 40.911 (40.623-41.231) | 170.8 | 1.831 | - | yes | 63486 / 231424 | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M256-w13 | zero_injected | 0.7946 | 126.204 (125.475-127.003) | 158.8 | 2.492 | - | yes | - | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M256-w13 | nominal | 0.7946 | 125.971 (125.393-126.638) | 158.5 | 2.487 | - | yes | -232449 / 524288 | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M256-w2 | zero_injected | 0.3758 | 49.506 (49.146-49.792) | 131.7 | 1.952 | - | yes | - | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | 14aebab | kernel | a3-prefilter1 | M256-w2 | nominal | 0.3758 | 49.295 (49.087-49.616) | 131.2 | 1.944 | - | yes | -210943 / 262144 | no | [r1-rc-14aebab-kernel-a3-prefilter1.json](fastpath/r1-rc-14aebab-kernel-a3-prefilter1.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M2-w13 | zero_injected | 0.0532 | 2.047 (2.027-2.069) | 38.5 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M2-w13 | nominal | 0.0532 | 2.076 (2.062-2.113) | 39.0 | - | - | yes | 29184 / 65536 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M2-w2 | zero_injected | 0.0327 | 0.796 (0.788-0.813) | 24.3 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M2-w2 | nominal | 0.0327 | 0.827 (0.823-0.834) | 25.3 | - | - | yes | 31744 / 32768 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M32-w13 | zero_injected | 0.4731 | 12.497 (12.477-12.529) | 26.4 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M32-w13 | nominal | 0.4731 | 11.854 (11.835-11.981) | 25.1 | - | - | yes | -643584 / 462848 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M32-w2 | zero_injected | 0.2396 | 5.265 (5.250-5.295) | 22.0 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M32-w2 | nominal | 0.2396 | 5.053 (5.044-5.102) | 21.1 | - | - | yes | -211968 / 231424 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M256-w13 | zero_injected | 0.7905 | 21.027 (20.993-21.117) | 26.6 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M256-w13 | nominal | 0.7905 | 19.751 (19.717-19.925) | 25.0 | - | - | yes | -1276416 / 524288 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M256-w2 | zero_injected | 0.3768 | 7.329 (7.307-7.361) | 19.5 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-diag-loopfree-tail | M256-w2 | nominal | 0.3768 | 6.958 (6.942-6.980) | 18.5 | - | - | yes | -370688 / 262144 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M2-w13 | zero_injected | 0.0532 | 0.256 (0.252-0.260) | 4.8 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M2-w13 | nominal | 0.0532 | 0.274 (0.266-0.281) | 5.2 | - | - | yes | 18400 / 65536 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M2-w2 | zero_injected | 0.0327 | 0.172 (0.170-0.176) | 5.3 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M2-w2 | nominal | 0.0327 | 0.190 (0.190-0.195) | 5.8 | - | - | yes | 18416 / 32768 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M32-w13 | zero_injected | 0.4731 | 1.305 (1.284-1.325) | 2.8 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M32-w13 | nominal | 0.4731 | 1.373 (1.359-1.387) | 2.9 | - | - | yes | 68608 / 462848 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M32-w2 | zero_injected | 0.2396 | 0.905 (0.901-0.926) | 3.8 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M32-w2 | nominal | 0.2396 | 0.965 (0.958-0.981) | 4.0 | - | - | yes | 59376 / 231424 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M256-w13 | zero_injected | 0.7936 | 1.711 (1.659-1.731) | 2.2 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M256-w13 | nominal | 0.7936 | 1.786 (1.755-1.803) | 2.3 | - | - | yes | 74736 / 524288 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M256-w2 | zero_injected | 0.3768 | 0.932 (0.921-0.955) | 2.5 | - | - | yes | - | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | rc | f6ed6d0+ | kernel | a3-noacc-prefilter1-diag-loopfree-tail | M256-w2 | nominal | 0.3768 | 0.993 (0.985-1.010) | 2.6 | - | - | yes | 61440 / 262144 | no | [r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json](fastpath/r1-rc-f6ed6d0-kernel-a3-noacc-prefilter1-diag-loopfree-tail.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-before | M2-w13 | zero_injected | 0.0532 | 34.1586 (33.9489-34.3648) | 641.89 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-before | M2-w2 | zero_injected | 0.0327 | 9.8642 (9.8038-9.9101) | 301.33 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-before | M32-w13 | zero_injected | 0.4731 | 102.1486 (101.5437-102.9014) | 215.93 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-before | M32-w2 | zero_injected | 0.2396 | 43.9014 (43.6962-44.2354) | 183.24 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-before | M256-w13 | zero_injected | 0.7915 | 151.2719 (150.4651-152.6780) | 191.12 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-before | M256-w2 | zero_injected | 0.3778 | 61.6550 (61.4065-62.1038) | 163.18 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-prefilter1-before | M2-w13 | zero_injected | 0.0532 | 33.3727 (33.0239-33.5222) | 627.12 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-prefilter1-before | M2-w2 | zero_injected | 0.0327 | 10.0905 (9.8418-10.2438) | 308.24 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-prefilter1-before | M32-w13 | zero_injected | 0.4731 | 110.7446 (110.2432-111.2465) | 234.10 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-prefilter1-before | M32-w2 | zero_injected | 0.2396 | 49.1817 (48.8059-49.7969) | 205.28 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-prefilter1-before | M256-w13 | zero_injected | 0.7915 | 132.9935 (132.1043-134.6532) | 168.02 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-prefilter1-before | M256-w2 | zero_injected | 0.3778 | 59.6695 (58.9592-60.5644) | 157.93 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-prefilter1-before.json) |
| r1 | kx | b78953a | kernel | a3-helper | M2-w13 | zero_injected | 0.0532 | 1.7772 (1.7684-1.7849) | 33.40 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-helper | M2-w13 | nominal | 0.0532 | 1.7940 (1.7877-1.8013) | 33.71 | - | - | yes | 16896 / 65536 | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-helper | M2-w2 | zero_injected | 0.0327 | 0.9124 (0.8989-0.9263) | 27.87 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-helper | M2-w2 | nominal | 0.0327 | 0.9093 (0.9011-0.9323) | 27.78 | - | - | yes | -3056 / 32768 | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-helper | M32-w13 | zero_injected | 0.4731 | 12.5358 (11.8079-12.5892) | 26.50 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-helper | M32-w13 | nominal | 0.4731 | 12.6904 (12.6589-12.7171) | 26.83 | - | - | yes | 154624 / 462848 | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-helper | M32-w2 | zero_injected | 0.2396 | 5.3361 (5.2920-5.3674) | 22.27 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-helper | M32-w2 | nominal | 0.2396 | 5.4477 (5.4342-5.4708) | 22.74 | - | - | yes | 111616 / 231424 | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-helper | M256-w13 | zero_injected | 0.7915 | 21.3770 (21.2898-21.5137) | 27.01 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-helper | M256-w13 | nominal | 0.7915 | 21.5716 (21.4697-21.6328) | 27.25 | - | - | yes | 194545 / 524288 | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-helper | M256-w2 | zero_injected | 0.3778 | 7.3851 (7.3651-7.4056) | 19.55 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-helper | M256-w2 | nominal | 0.3778 | 7.4849 (7.4731-7.5067) | 19.81 | - | - | yes | 99840 / 262144 | no | [r1-kx-b78953a-kernel-a3-helper.json](fastpath/r1-kx-b78953a-kernel-a3-helper.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M2-w13 | zero_injected | 0.0532 | 0.2560 (0.2499-0.2601) | 4.81 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M2-w13 | nominal | 0.0532 | 0.2683 (0.2601-0.2744) | 5.04 | - | - | yes | 12288 / 65536 | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M2-w2 | zero_injected | 0.0327 | 0.1710 (0.1679-0.1741) | 5.22 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M2-w2 | nominal | 0.0327 | 0.1884 (0.1864-0.1925) | 5.76 | - | - | yes | 17392 / 32768 | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M32-w13 | zero_injected | 0.4731 | 1.3036 (1.2878-1.3262) | 2.76 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M32-w13 | nominal | 0.4731 | 1.3204 (1.3087-1.3335) | 2.79 | - | - | yes | 16896 / 462848 | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M32-w2 | zero_injected | 0.2396 | 0.9042 (0.8968-0.9239) | 3.77 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M32-w2 | nominal | 0.2396 | 0.9155 (0.9093-0.9361) | 3.82 | - | - | yes | 11264 / 231424 | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M256-w13 | zero_injected | 0.7915 | 1.6829 (1.6431-1.7273) | 2.13 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M256-w13 | nominal | 0.7915 | 1.7500 (1.7284-1.7738) | 2.21 | - | - | yes | 67072 / 524288 | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M256-w2 | zero_injected | 0.3778 | 0.9277 (0.9110-0.9566) | 2.46 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-prefilter1 | M256-w2 | nominal | 0.3778 | 0.9923 (0.9828-1.0119) | 2.63 | - | - | yes | 64512 / 262144 | no | [r1-kx-b78953a-kernel-a3-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M2-w13 | zero_injected | 0.0532 | 0.2560 (0.2499-0.2601) | 4.81 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M2-w13 | nominal | 0.0532 | 24.6292 (24.6282-24.6304) | 462.82 | - | - | yes | 24373248 / 24576000 | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M2-w2 | zero_injected | 0.0327 | 0.1710 (0.1679-0.1741) | 5.22 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M2-w2 | nominal | 0.0327 | 12.5998 (12.5522-12.7156) | 384.89 | - | - | yes | 12428752 / 12288000 | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M32-w13 | zero_injected | 0.4731 | 1.3036 (1.2878-1.3262) | 2.76 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M32-w13 | nominal | 0.4731 | 173.6274 (173.6222-173.6294) | 367.03 | - | - | yes | 172323828 / 173568000 | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M32-w2 | zero_injected | 0.2396 | 0.9042 (0.8968-0.9239) | 3.77 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M32-w2 | nominal | 0.2396 | 87.2996 (87.1713-87.4140) | 364.38 | - | - | yes | 86395376 / 86784000 | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M256-w13 | zero_injected | 0.7915 | 1.6829 (1.6431-1.7273) | 2.13 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M256-w13 | nominal | 0.7915 | 196.6935 (196.6930-196.6951) | 248.50 | - | - | yes | 195010560 / 196608000 | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M256-w2 | zero_injected | 0.3778 | 0.9277 (0.9110-0.9566) | 2.46 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-prefilter1 | M256-w2 | nominal | 0.3778 | 98.3593 (98.3581-98.4040) | 260.33 | - | - | yes | 97431536 / 98304000 | no | [r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M2-w13 | zero_injected | 0.0532 | 1.7772 (1.7684-1.7849) | 33.40 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M2-w13 | nominal | 0.0532 | 25.4572 (25.4273-25.4792) | 478.37 | - | - | yes | 23680000 / 24576000 | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M2-w2 | zero_injected | 0.0327 | 0.9124 (0.8989-0.9263) | 27.87 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M2-w2 | nominal | 0.0327 | 13.2413 (13.1023-13.4013) | 404.49 | - | - | yes | 12328976 / 12288000 | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M32-w13 | zero_injected | 0.4731 | 12.5358 (11.8079-12.5892) | 26.50 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M32-w13 | nominal | 0.4731 | 174.4917 (174.4670-174.5599) | 368.86 | - | - | yes | 161955845 / 173568000 | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M32-w2 | zero_injected | 0.2396 | 5.3361 (5.2920-5.3674) | 22.27 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M32-w2 | nominal | 0.2396 | 87.5689 (87.5004-87.6624) | 365.50 | - | - | yes | 82232818 / 86784000 | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M256-w13 | zero_injected | 0.7915 | 21.3770 (21.2898-21.5137) | 27.01 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M256-w13 | nominal | 0.7915 | 199.2791 (199.1925-199.3907) | 251.77 | - | - | yes | 177902067 / 196608000 | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M256-w2 | zero_injected | 0.3778 | 7.3851 (7.3651-7.4056) | 19.55 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-bw4g-helper | M256-w2 | nominal | 0.3778 | 99.0198 (98.9904-99.0545) | 262.08 | - | - | yes | 91634687 / 98304000 | no | [r1-kx-b78953a-kernel-a3-bw4g-helper.json](fastpath/r1-kx-b78953a-kernel-a3-bw4g-helper.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M2-w13 | zero_injected | 0.0532 | 0.2560 (0.2499-0.2601) | 4.81 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M2-w13 | nominal | 0.0532 | 12.6966 (11.8066-12.8351) | 238.59 | - | - | yes | 12440576 / 2000000 | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M2-w2 | zero_injected | 0.0327 | 0.1710 (0.1679-0.1741) | 5.22 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M2-w2 | nominal | 0.0327 | 14.6785 (14.5020-14.8014) | 448.39 | - | - | yes | 14507504 / 2000000 | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M32-w13 | zero_injected | 0.4731 | 1.3036 (1.2878-1.3262) | 2.76 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M32-w13 | nominal | 0.4731 | 64.7158 (64.3407-66.0203) | 136.80 | - | - | yes | 63412226 / 2000000 | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M32-w2 | zero_injected | 0.2396 | 0.9042 (0.8968-0.9239) | 3.77 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M32-w2 | nominal | 0.2396 | 82.9875 (82.5750-84.0454) | 346.38 | - | - | yes | 82083326 / 2000000 | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M256-w13 | zero_injected | 0.7915 | 1.6829 (1.6431-1.7273) | 2.13 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M256-w13 | nominal | 0.7915 | 42.7914 (42.4766-43.1410) | 54.06 | - | - | yes | 41108480 / 2000000 | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M256-w2 | zero_injected | 0.3778 | 0.9277 (0.9110-0.9566) | 2.46 | - | - | yes | - | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-lat2ms-prefilter1 | M256-w2 | nominal | 0.3778 | 56.3190 (55.9276-56.8841) | 149.06 | - | - | yes | 55391231 / 2000000 | no | [r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json](fastpath/r1-kx-b78953a-kernel-a3-lat2ms-prefilter1.json) |
| r1 | kx | b78953a | kernel | a3-helper-accounting | M2-w13 | zero_injected | 0.0532 | 4.0596 (4.0496-4.0708) | 76.29 | 0.637 | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper-accounting.json](fastpath/r1-kx-b78953a-kernel-a3-helper-accounting.json) |
| r1 | kx | b78953a | kernel | a3-helper-accounting | M2-w2 | zero_injected | 0.0327 | 2.2574 (2.2467-2.2661) | 68.96 | 0.707 | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper-accounting.json](fastpath/r1-kx-b78953a-kernel-a3-helper-accounting.json) |
| r1 | kx | b78953a | kernel | a3-helper-accounting | M32-w13 | zero_injected | 0.4731 | 26.8728 (26.8449-26.9064) | 56.81 | 0.594 | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper-accounting.json](fastpath/r1-kx-b78953a-kernel-a3-helper-accounting.json) |
| r1 | kx | b78953a | kernel | a3-helper-accounting | M32-w2 | zero_injected | 0.2396 | 17.8555 (17.8420-17.8875) | 74.53 | 0.793 | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper-accounting.json](fastpath/r1-kx-b78953a-kernel-a3-helper-accounting.json) |
| r1 | kx | b78953a | kernel | a3-helper-accounting | M256-w13 | zero_injected | 0.7915 | 36.1211 (36.0333-36.4067) | 45.64 | 0.702 | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper-accounting.json](fastpath/r1-kx-b78953a-kernel-a3-helper-accounting.json) |
| r1 | kx | b78953a | kernel | a3-helper-accounting | M256-w2 | zero_injected | 0.3778 | 17.7582 (17.7263-17.7977) | 47.00 | 0.691 | - | yes | - | no | [r1-kx-b78953a-kernel-a3-helper-accounting.json](fastpath/r1-kx-b78953a-kernel-a3-helper-accounting.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-accounting-before | M2-w13 | zero_injected | 0.0532 | 32.1044 (31.9703-32.2987) | 603.29 | 5.094 | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-accounting-before | M2-w2 | zero_injected | 0.0327 | 9.2477 (9.1882-9.3153) | 282.49 | 2.929 | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-accounting-before | M32-w13 | zero_injected | 0.4731 | 97.1320 (96.4022-97.5870) | 205.33 | 2.175 | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-accounting-before | M32-w2 | zero_injected | 0.2396 | 41.1535 (40.7198-41.5449) | 171.77 | 1.842 | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-accounting-before | M256-w13 | zero_injected | 0.7915 | 146.0347 (144.9880-147.0416) | 184.50 | 2.886 | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-helper-accounting-before | M256-w2 | zero_injected | 0.3778 | 57.7772 (57.4958-58.0258) | 152.92 | 2.281 | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-helper-accounting-before.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M2-w13 | zero_injected | 0.0532 | 0.2314 (0.2269-0.2335) | 4.35 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M2-w13 | nominal | 0.0532 | 0.2519 (0.2478-0.2562) | 4.73 | - | - | yes | 20480 / 65536 | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M2-w2 | zero_injected | 0.0327 | 0.1618 (0.1597-0.1638) | 4.94 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M2-w2 | nominal | 0.0327 | 0.1935 (0.1903-0.1966) | 5.91 | - | - | yes | 31744 / 32768 | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M32-w13 | zero_injected | 0.4731 | 1.3087 (1.2964-1.3364) | 2.77 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M32-w13 | nominal | 0.4731 | 1.3681 (1.3608-1.3928) | 2.89 | - | - | yes | 59392 / 462848 | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M32-w2 | zero_injected | 0.2396 | 0.9032 (0.8988-0.9239) | 3.77 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M32-w2 | nominal | 0.2396 | 0.9759 (0.9685-0.9957) | 4.07 | - | - | yes | 72704 / 231424 | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M256-w13 | zero_injected | 0.7920 | 1.7152 (1.6903-1.7462) | 2.17 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M256-w13 | nominal | 0.7920 | 1.7884 (1.7628-1.8186) | 2.26 | - | - | yes | 73184 / 524288 | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M256-w2 | zero_injected | 0.3768 | 0.9114 (0.9032-0.9257) | 2.42 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2 | M256-w2 | nominal | 0.3768 | 0.9646 (0.9521-0.9814) | 2.56 | - | - | yes | 53232 / 262144 | no | [r1-kx-915b51d-kernel-a3-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M2-w13 | zero_injected | 0.0532 | 0.2314 (0.2269-0.2335) | 4.35 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M2-w13 | nominal | 0.0532 | 24.6185 (24.6180-24.6200) | 462.61 | - | - | yes | 24387087 / 24576000 | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M2-w2 | zero_injected | 0.0327 | 0.1618 (0.1597-0.1638) | 4.94 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M2-w2 | nominal | 0.0327 | 12.3218 (12.3217-12.3240) | 376.40 | - | - | yes | 12160000 / 12288000 | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M32-w13 | zero_injected | 0.4731 | 1.3087 (1.2964-1.3364) | 2.77 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M32-w13 | nominal | 0.4731 | 173.6131 (173.6130-173.6132) | 367.00 | - | - | yes | 172304380 / 173568000 | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M32-w2 | zero_injected | 0.2396 | 0.9032 (0.8988-0.9239) | 3.77 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M32-w2 | nominal | 0.2396 | 86.8209 (86.8208-86.8219) | 362.38 | - | - | yes | 85917694 / 86784000 | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M256-w13 | zero_injected | 0.7920 | 1.7152 (1.6903-1.7462) | 2.17 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M256-w13 | nominal | 0.7920 | 196.6725 (196.6725-196.6725) | 248.31 | - | - | yes | 194957300 / 196608000 | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M256-w2 | zero_injected | 0.3768 | 0.9114 (0.9032-0.9257) | 2.42 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-bw4g-prefilter2 | M256-w2 | nominal | 0.3768 | 98.3470 (98.3470-98.3480) | 261.01 | - | - | yes | 97435632 / 98304000 | no | [r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-bw4g-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M2-w13 | zero_injected | 0.0532 | 0.2314 (0.2269-0.2335) | 4.35 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M2-w13 | nominal | 0.0532 | 8.1336 (8.1275-8.1358) | 152.84 | - | - | yes | 7902208 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M2-w2 | zero_injected | 0.0327 | 0.1618 (0.1597-0.1638) | 4.94 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M2-w2 | nominal | 0.0327 | 8.1091 (8.1070-8.1132) | 247.71 | - | - | yes | 7947264 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M32-w13 | zero_injected | 0.4731 | 1.3087 (1.2964-1.3364) | 2.77 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M32-w13 | nominal | 0.4731 | 32.4076 (32.4035-32.4212) | 68.51 | - | - | yes | 31098879 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M32-w2 | zero_injected | 0.2396 | 0.9032 (0.8988-0.9239) | 3.77 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M32-w2 | nominal | 0.2396 | 40.3681 (40.3640-40.3724) | 168.49 | - | - | yes | 39464962 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M256-w13 | zero_injected | 0.7920 | 1.7152 (1.6903-1.7462) | 2.17 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M256-w13 | nominal | 0.7920 | 24.6968 (24.6854-24.7126) | 31.18 | - | - | yes | 22981617 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M256-w2 | zero_injected | 0.3768 | 0.9114 (0.9032-0.9257) | 2.42 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2 | M256-w2 | nominal | 0.3768 | 32.3911 (32.3849-32.3976) | 85.96 | - | - | yes | 31479760 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M2-w13 | zero_injected | 0.0532 | 33.3727 (33.0239-33.5222) | 627.12 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M2-w13 | nominal | 0.0532 | 34.7781 (34.5276-34.8937) | 653.53 | - | - | yes | 1405439 / 2000000 | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M2-w2 | zero_injected | 0.0327 | 10.0905 (9.8418-10.2438) | 308.24 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M2-w2 | nominal | 0.0327 | 13.5434 (13.1829-14.9768) | 413.72 | - | - | yes | 3452928 / 2000000 | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M32-w13 | zero_injected | 0.4731 | 110.7446 (110.2432-111.2465) | 234.10 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M32-w13 | nominal | 0.4731 | 89.3332 (88.1990-93.3854) | 188.84 | - | - | yes | -21411327 / 2000000 | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M32-w2 | zero_injected | 0.2396 | 49.1817 (48.8059-49.7969) | 205.28 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M32-w2 | nominal | 0.2396 | 82.8416 (82.1340-83.6094) | 345.77 | - | - | yes | 33659901 / 2000000 | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M256-w13 | zero_injected | 0.7920 | 132.9935 (132.1043-134.6532) | 167.91 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M256-w13 | nominal | 0.7920 | 135.4173 (130.0947-138.0686) | 170.97 | - | - | yes | 2423805 / 2000000 | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M256-w2 | zero_injected | 0.3768 | 59.6695 (58.9592-60.5644) | 158.36 | - | - | yes | - | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 09e4ed4 | kernel | a3-lat2ms-prefilter1-before | M256-w2 | nominal | 0.3768 | 61.8271 (61.4087-62.3283) | 164.08 | - | - | yes | 2157568 / 2000000 | no | [r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json](fastpath/r1-kx-09e4ed4-kernel-a3-lat2ms-prefilter1-before.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-accounting | M2-w13 | zero_injected | 0.0532 | 4.5332 (4.5056-4.5557) | 85.19 | 0.712 | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-accounting.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-accounting.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-accounting | M2-w2 | zero_injected | 0.0327 | 2.0721 (2.0582-2.0830) | 63.30 | 0.648 | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-accounting.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-accounting.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-accounting | M32-w13 | zero_injected | 0.4731 | 27.2415 (27.2241-27.2693) | 57.59 | 0.602 | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-accounting.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-accounting.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-accounting | M32-w2 | zero_injected | 0.2396 | 17.7731 (17.7428-17.7992) | 74.18 | 0.789 | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-accounting.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-accounting.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-accounting | M256-w13 | zero_injected | 0.7920 | 36.3530 (36.3103-36.4192) | 45.90 | 0.707 | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-accounting.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-accounting.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-accounting | M256-w2 | zero_injected | 0.3768 | 18.1222 (18.1103-18.1475) | 48.10 | 0.705 | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-accounting.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-accounting.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M2-w13 | zero_injected | 0.0532 | 0.0614 (0.0594-0.0614) | 1.15 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M2-w13 | nominal | 0.0532 | 0.1352 (0.1331-0.1352) | 2.54 | - | - | yes | 73728 / 65536 | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M2-w2 | zero_injected | 0.0327 | 0.0492 (0.0492-0.0512) | 1.50 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M2-w2 | nominal | 0.0327 | 0.0901 (0.0901-0.0901) | 2.75 | - | - | yes | 40960 / 32768 | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M32-w13 | zero_injected | 0.4731 | 0.5018 (0.5018-0.5038) | 1.06 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M32-w13 | nominal | 0.4731 | 1.0240 (1.0220-1.0240) | 2.16 | - | - | yes | 522240 / 462848 | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M32-w2 | zero_injected | 0.2396 | 0.2621 (0.2621-0.2642) | 1.09 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M32-w2 | nominal | 0.2396 | 0.5427 (0.5427-0.5448) | 2.27 | - | - | yes | 280576 / 231424 | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M256-w13 | zero_injected | 0.7920 | 0.8110 (0.8069-0.8172) | 1.02 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M256-w13 | nominal | 0.7920 | 1.3988 (1.3947-1.4042) | 1.77 | - | - | yes | 587776 / 524288 | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M256-w2 | zero_injected | 0.3768 | 0.4321 (0.4319-0.4342) | 1.15 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-settle | M256-w2 | nominal | 0.3768 | 0.7270 (0.7268-0.7291) | 1.93 | - | - | yes | 294912 / 262144 | no | [r1-kx-915b51d-kernel-a3-settle.json](fastpath/r1-kx-915b51d-kernel-a3-settle.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M2-w13 | zero_injected | 0.0532 | 0.3502 (0.3461-0.3525) | 6.58 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M2-w13 | nominal | 0.0532 | 0.3625 (0.3584-0.3666) | 6.81 | - | - | yes | 12304 / 65536 | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M2-w2 | zero_injected | 0.0327 | 0.2417 (0.2396-0.2419) | 7.38 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M2-w2 | nominal | 0.0327 | 0.2519 (0.2499-0.2542) | 7.70 | - | - | yes | 10240 / 32768 | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M32-w13 | zero_injected | 0.4731 | 2.2098 (2.1991-2.2203) | 4.67 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M32-w13 | nominal | 0.4731 | 2.3158 (2.3059-2.3267) | 4.90 | - | - | yes | 105968 / 462848 | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M32-w2 | zero_injected | 0.2396 | 1.4438 (1.4375-1.4545) | 6.03 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M32-w2 | nominal | 0.2396 | 1.5191 (1.5103-1.5299) | 6.34 | - | - | yes | 75248 / 231424 | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M256-w13 | zero_injected | 0.7920 | 3.6751 (3.6606-3.6919) | 4.64 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M256-w13 | nominal | 0.7920 | 3.8083 (3.7972-3.8287) | 4.81 | - | - | yes | 133120 / 524288 | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M256-w2 | zero_injected | 0.3768 | 1.5309 (1.5194-1.5443) | 4.06 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-prefilter2-maxnreg-diag | M256-w2 | nominal | 0.3768 | 1.5897 (1.5831-1.6060) | 4.22 | - | - | yes | 58864 / 262144 | no | [r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M2-w13 | zero_injected | 0.0532 | 0.3502 (0.3461-0.3525) | 6.58 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M2-w13 | nominal | 0.0532 | 4.2706 (4.2670-4.2753) | 80.25 | - | - | yes | 3920384 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M2-w2 | zero_injected | 0.0327 | 0.2417 (0.2396-0.2419) | 7.38 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M2-w2 | nominal | 0.0327 | 4.1810 (4.1789-4.1830) | 127.72 | - | - | yes | 3939328 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M32-w13 | zero_injected | 0.4731 | 2.2098 (2.1991-2.2203) | 4.67 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M32-w13 | nominal | 0.4731 | 20.7585 (20.7360-20.7739) | 43.88 | - | - | yes | 18548703 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M32-w2 | zero_injected | 0.2396 | 1.4438 (1.4375-1.4545) | 6.03 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M32-w2 | nominal | 0.2396 | 24.6036 (24.5893-24.6118) | 102.69 | - | - | yes | 23159792 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M256-w13 | zero_injected | 0.7920 | 3.6751 (3.6606-3.6919) | 4.64 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M256-w13 | nominal | 0.7920 | 18.3588 (18.3297-18.3845) | 23.18 | - | - | yes | 14683631 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M256-w2 | zero_injected | 0.3768 | 1.5309 (1.5194-1.5443) | 4.06 | - | - | yes | - | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 915b51d | kernel | a3-lat2ms-prefilter2-maxnreg-diag | M256-w2 | nominal | 0.3768 | 20.8814 (20.8659-20.8879) | 55.42 | - | - | yes | 19350513 / 2000000 | no | [r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json](fastpath/r1-kx-915b51d-kernel-a3-lat2ms-prefilter2-maxnreg-diag.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K1 | zero_injected | 0.0153 | 10.530 (10.405-10.659) | 687.0 | 0.627 | - | yes | - | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K3 | zero_injected | 0.0153 | 4.398 (4.390-4.413) | 286.9 | - | 0.261 | yes | - | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K2 | zero_injected | 0.0461 | 39.969 (37.449-41.619) | 867.4 | 2.380 | - | yes | - | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K4 | zero_injected | 0.0166 | 7.411 (7.321-7.520) | 447.1 | 0.441 | - | yes | - | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K6 | zero_injected | 0.0158 | 1.343 (1.338-1.348) | 85.0 | - | 0.079 | yes | - | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K5 | zero_injected | 0.0466 | 40.443 (37.959-41.964) | 868.6 | 2.408 | - | yes | - | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K1 | nominal | 0.0153 | 10.521 (10.430-10.672) | 686.4 | 0.626 | - | yes | -8912 / 80000 | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K3 | nominal | 0.0153 | 4.398 (4.390-4.419) | 286.9 | - | 0.261 | yes | 0 / 0 | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K2 | nominal | 0.0461 | 39.852 (37.792-40.784) | 864.8 | 2.373 | - | yes | -117344 / 43691 | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K4 | nominal | 0.0166 | 7.729 (7.614-7.846) | 466.3 | 0.460 | - | yes | 318288 / 80000 | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K6 | nominal | 0.0158 | 1.407 (1.402-1.417) | 89.0 | - | 0.083 | yes | 64096 / 0 | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | 09e4ed4 | micro | a3-helper-before | K5 | nominal | 0.0466 | 39.760 (37.950-41.456) | 854.0 | 2.367 | - | yes | -682352 / 43691 | no | [r1-kx-09e4ed4-micro-a3-helper-before.json](fastpath/r1-kx-09e4ed4-micro-a3-helper-before.json) |
| r1 | kx | b78953a | micro | a3-helper | K1 | zero_injected | 0.0164 | 9.883 (9.860-9.903) | 600.9 | 0.588 | - | yes | - | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-helper | K3 | zero_injected | 0.0165 | 4.401 (4.389-4.410) | 266.5 | - | 0.261 | yes | - | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-helper | K2 | zero_injected | 0.0471 | 15.389 (15.295-15.515) | 327.0 | 0.914 | - | yes | - | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-helper | K4 | zero_injected | 0.0163 | 2.553 (2.539-2.710) | 156.4 | 0.151 | - | yes | - | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-helper | K6 | zero_injected | 0.0167 | 1.342 (1.337-1.346) | 80.3 | - | 0.079 | yes | - | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-helper | K5 | zero_injected | 0.0461 | 15.452 (15.380-15.543) | 335.4 | 0.918 | - | yes | - | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-helper | K1 | nominal | 0.0164 | 9.221 (9.202-9.241) | 560.6 | 0.549 | - | yes | -662272 / 80000 | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-helper | K3 | nominal | 0.0165 | 4.120 (4.112-4.133) | 249.5 | - | 0.245 | yes | -281008 / 0 | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-helper | K2 | nominal | 0.0471 | 15.437 (15.296-16.445) | 328.1 | 0.917 | - | yes | 48080 / 43691 | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-helper | K4 | nominal | 0.0163 | 2.753 (2.738-2.772) | 168.7 | 0.163 | - | yes | 200160 / 80000 | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-helper | K6 | nominal | 0.0167 | 1.405 (1.402-1.414) | 84.1 | - | 0.083 | yes | 63616 / 0 | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-helper | K5 | nominal | 0.0461 | 15.516 (15.393-15.604) | 336.8 | 0.922 | - | yes | 64656 / 43691 | yes | [r1-kx-b78953a-micro-a3-helper.json](fastpath/r1-kx-b78953a-micro-a3-helper.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K1 | zero_injected | 0.0153 | 9.809 (9.716-9.901) | 640.0 | 0.584 | - | yes | - | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K3 | zero_injected | 0.0153 | 4.435 (4.399-4.459) | 289.3 | - | 0.263 | yes | - | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K2 | zero_injected | 0.0460 | 14.987 (14.902-15.135) | 325.5 | 0.891 | - | yes | - | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K4 | zero_injected | 0.0169 | 0.347 (0.344-0.351) | 20.5 | 0.020 | - | yes | - | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K6 | zero_injected | 0.0166 | 0.176 (0.174-0.179) | 10.6 | - | 0.009 | yes | - | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K5 | zero_injected | 0.0475 | 0.405 (0.376-0.421) | 8.5 | 0.021 | - | yes | - | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K1 | nominal | 0.0153 | 9.137 (9.017-9.188) | 596.1 | 0.544 | - | yes | -672240 / 80000 | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K3 | nominal | 0.0153 | 4.143 (4.123-4.176) | 270.3 | - | 0.246 | yes | -291616 / 0 | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K2 | nominal | 0.0460 | 15.011 (14.928-15.127) | 326.0 | 0.892 | - | yes | 24000 / 43691 | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K4 | nominal | 0.0169 | 0.514 (0.513-0.517) | 30.4 | 0.030 | - | yes | 166944 / 80000 | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K6 | nominal | 0.0166 | 0.172 (0.171-0.175) | 10.4 | - | 0.009 | yes | -3472 / 0 | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | b78953a | micro | a3-prefilter1 | K5 | nominal | 0.0475 | 0.443 (0.424-0.462) | 9.3 | 0.024 | - | yes | 37600 / 43691 | yes | [r1-kx-b78953a-micro-a3-prefilter1.json](fastpath/r1-kx-b78953a-micro-a3-prefilter1.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K1 | zero_injected | 0.0167 | 9.835 (9.732-9.908) | 590.5 | 0.585 | - | yes | - | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K3 | zero_injected | 0.0164 | 4.415 (4.402-4.446) | 270.0 | - | 0.262 | yes | - | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K2 | zero_injected | 0.0470 | 15.005 (14.905-15.069) | 319.4 | 0.892 | - | yes | - | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K4 | zero_injected | 0.0165 | 0.307 (0.305-0.310) | 18.6 | 0.017 | - | yes | - | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K6 | zero_injected | 0.0153 | 0.140 (0.138-0.143) | 9.1 | - | 0.007 | yes | - | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K5 | zero_injected | 0.0463 | 0.357 (0.346-0.371) | 7.7 | 0.019 | - | yes | - | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K1 | nominal | 0.0167 | 9.851 (9.757-9.969) | 591.4 | 0.586 | - | yes | 16000 / 80000 | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K3 | nominal | 0.0164 | 4.421 (4.395-4.449) | 270.4 | - | 0.263 | yes | 6448 / 0 | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K2 | nominal | 0.0470 | 15.023 (14.901-16.070) | 319.8 | 0.893 | - | yes | 17440 / 43691 | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K4 | nominal | 0.0165 | 0.475 (0.473-0.479) | 28.8 | 0.027 | - | yes | 168544 / 80000 | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K6 | nominal | 0.0153 | 0.143 (0.140-0.145) | 9.3 | - | 0.008 | yes | 2864 / 0 | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| r1 | kx | 915b51d | micro | a3-prefilter2 | K5 | nominal | 0.0463 | 0.394 (0.380-0.406) | 8.5 | 0.021 | - | yes | 36720 / 43691 | no | [r1-kx-915b51d-micro-a3-prefilter2.json](fastpath/r1-kx-915b51d-micro-a3-prefilter2.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K1 | zero_injected | 0.0163 | 0.087 (0.085-0.090) | 5.4 | 0.004 | - | yes | - | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K3 | zero_injected | 0.0165 | 0.069 (0.068-0.071) | 4.2 | - | 0.003 | yes | - | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K2 | zero_injected | 0.0481 | 0.096 (0.094-0.097) | 2.0 | 0.003 | - | yes | - | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K4 | zero_injected | 0.0171 | 0.081 (0.078-0.084) | 4.7 | 0.004 | - | yes | - | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K6 | zero_injected | 0.0164 | 0.069 (0.068-0.070) | 4.2 | - | 0.003 | yes | - | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K5 | zero_injected | 0.0480 | 0.094 (0.093-0.100) | 2.0 | 0.003 | - | yes | - | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K1 | nominal | 0.0163 | 0.167 (0.165-0.170) | 10.3 | 0.009 | - | yes | 79936 / 80000 | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K3 | nominal | 0.0165 | 0.070 (0.069-0.071) | 4.3 | - | 0.003 | yes | 1376 / 0 | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K2 | nominal | 0.0481 | 0.143 (0.141-0.144) | 3.0 | 0.006 | - | yes | 46784 / 43691 | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K4 | nominal | 0.0171 | 0.161 (0.158-0.163) | 9.5 | 0.009 | - | yes | 80656 / 80000 | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K6 | nominal | 0.0164 | 0.069 (0.068-0.073) | 4.2 | - | 0.003 | yes | 640 / 0 | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | micro | a3 | K5 | nominal | 0.0480 | 0.142 (0.141-0.146) | 3.0 | 0.006 | - | yes | 48592 / 43691 | no | [setdef-setdef-e3a41e9-micro-a3.json](fastpath/setdef-setdef-e3a41e9-micro-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M2-w13 | zero_injected | 0.0532 | 0.0635 (0.0614-0.0637) | 1.19 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M2-w13 | nominal | 0.0532 | 0.1372 (0.1352-0.1372) | 2.58 | - | - | yes | 73712 / 65536 | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M2-w2 | zero_injected | 0.0327 | 0.0512 (0.0512-0.0514) | 1.56 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M2-w2 | nominal | 0.0327 | 0.0922 (0.0901-0.0922) | 2.82 | - | - | yes | 40960 / 32768 | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M32-w13 | zero_injected | 0.4731 | 0.5028 (0.5018-0.5040) | 1.06 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M32-w13 | nominal | 0.4731 | 1.0240 (1.0220-1.0240) | 2.16 | - | - | yes | 521200 / 462848 | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M32-w2 | zero_injected | 0.2396 | 0.2662 (0.2642-0.2683) | 1.11 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M32-w2 | nominal | 0.2396 | 0.5263 (0.5243-0.5286) | 2.20 | - | - | yes | 260096 / 231424 | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M256-w13 | zero_injected | 0.7915 | 0.8141 (0.8108-0.8215) | 1.03 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M256-w13 | nominal | 0.7915 | 1.4039 (1.3988-1.4102) | 1.77 | - | - | yes | 589824 / 524288 | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M256-w2 | zero_injected | 0.3768 | 0.4342 (0.4321-0.4362) | 1.15 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3 | M256-w2 | nominal | 0.3768 | 0.7291 (0.7270-0.7293) | 1.93 | - | - | yes | 294912 / 262144 | no | [setdef-setdef-e3a41e9-kernel-a3.json](fastpath/setdef-setdef-e3a41e9-kernel-a3.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M2-w13 | zero_injected | 0.0532 | 0.0635 (0.0614-0.0637) | 1.19 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M2-w13 | nominal | 0.0532 | 4.0622 (4.0611-4.0643) | 76.33 | - | - | yes | 3998720 / 2000000 | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M2-w2 | zero_injected | 0.0327 | 0.0512 (0.0512-0.0514) | 1.56 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M2-w2 | nominal | 0.0327 | 4.0515 (4.0499-4.0520) | 123.76 | - | - | yes | 4000256 / 2000000 | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M32-w13 | zero_injected | 0.4731 | 0.5028 (0.5018-0.5040) | 1.06 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M32-w13 | nominal | 0.4731 | 20.5025 (20.5014-20.5047) | 43.34 | - | - | yes | 19999759 / 2000000 | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M32-w2 | zero_injected | 0.2396 | 0.2662 (0.2642-0.2683) | 1.11 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M32-w2 | nominal | 0.2396 | 24.2668 (24.2667-24.2708) | 101.29 | - | - | yes | 24000512 / 2000000 | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M256-w13 | zero_injected | 0.7915 | 0.8141 (0.8108-0.8215) | 1.03 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M256-w13 | nominal | 0.7915 | 16.8131 (16.8110-16.8193) | 21.24 | - | - | yes | 15998977 / 2000000 | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M256-w2 | zero_injected | 0.3768 | 0.4342 (0.4321-0.4362) | 1.15 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-lat2ms | M256-w2 | nominal | 0.3768 | 20.4339 (20.4319-20.4360) | 54.23 | - | - | yes | 19999744 / 2000000 | no | [setdef-setdef-e3a41e9-kernel-a3-lat2ms.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-lat2ms.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M2-w13 | zero_injected | 0.0532 | 0.0635 (0.0614-0.0637) | 1.19 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M2-w13 | nominal | 0.0532 | 24.6385 (24.6385-24.6405) | 462.99 | - | - | yes | 24574976 / 24576000 | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M2-w2 | zero_injected | 0.0327 | 0.0512 (0.0512-0.0514) | 1.56 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M2-w2 | nominal | 0.0327 | 12.3402 (12.3382-12.3402) | 376.96 | - | - | yes | 12289024 / 12288000 | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M32-w13 | zero_injected | 0.4731 | 0.5028 (0.5018-0.5040) | 1.06 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M32-w13 | nominal | 0.4731 | 174.0718 (174.0708-174.0739) | 367.97 | - | - | yes | 173569040 / 173568000 | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M32-w2 | zero_injected | 0.2396 | 0.2662 (0.2642-0.2683) | 1.11 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M32-w2 | nominal | 0.2396 | 87.0523 (87.0502-87.0544) | 363.35 | - | - | yes | 86786044 / 86784000 | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M256-w13 | zero_injected | 0.7915 | 0.8141 (0.8108-0.8215) | 1.03 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M256-w13 | nominal | 0.7915 | 197.4241 (197.4221-197.4303) | 249.42 | - | - | yes | 196610053 / 196608000 | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M256-w2 | zero_injected | 0.3768 | 0.4342 (0.4321-0.4362) | 1.15 | - | - | yes | - | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | kernel | a3-bw4g | M256-w2 | nominal | 0.3768 | 98.7397 (98.7381-98.7413) | 262.05 | - | - | yes | 98305536 / 98304000 | no | [setdef-setdef-e3a41e9-kernel-a3-bw4g.json](fastpath/setdef-setdef-e3a41e9-kernel-a3-bw4g.json) |
| setdef | setdef | e3a41e9 | model | a3 / settle-all | qwen-settle-all | native | 91.2518 | 91.252 (88.9-92.0) | 1.0 | - | - | yes | - | no | [setdef-setdef-e3a41e9-model-a3-settle-all.json](fastpath/setdef-setdef-e3a41e9-model-a3-settle-all.json) |
| setdef | setdef | e3a41e9 | model | a3 / settle-all | qwen-settle-all | zero_injected | 91.2518 | 456.303 (455.0-457.3) | 5.0 | 0.558 | - | yes | - | no | [setdef-setdef-e3a41e9-model-a3-settle-all.json](fastpath/setdef-setdef-e3a41e9-model-a3-settle-all.json) |
| setdef | setdef | e3a41e9 | model | a3 / settle-all | qwen-settle-all | nominal | 91.2518 | 458.153 (453.6-459.3) | 5.0 | 0.560 | - | yes | 1850789 / 9105408 | no | [setdef-setdef-e3a41e9-model-a3-settle-all.json](fastpath/setdef-setdef-e3a41e9-model-a3-settle-all.json) |
| setdef | setdef | e3a41e9 | model | a3 / settle-all-32x8 | qwen-settle-all-32x8 | native | 342.5759 | 342.576 (340.6-344.8) | 1.0 | - | - | yes | - | no | [setdef-setdef-e3a41e9-model-a3-settle-all-32x8.json](fastpath/setdef-setdef-e3a41e9-model-a3-settle-all-32x8.json) |
| setdef | setdef | e3a41e9 | model | a3 / settle-all-32x8 | qwen-settle-all-32x8 | zero_injected | 342.5759 | 1799.025 (1796.4-1811.1) | 5.3 | 0.447 | - | yes | - | no | [setdef-setdef-e3a41e9-model-a3-settle-all-32x8.json](fastpath/setdef-setdef-e3a41e9-model-a3-settle-all-32x8.json) |
| setdef | setdef | e3a41e9 | model | a3 / settle-all-32x8 | qwen-settle-all-32x8 | nominal | 342.5759 | 1787.485 (1786.1-1788.6) | 5.2 | 0.443 | - | yes | -11540179 / 45822144 | no | [setdef-setdef-e3a41e9-model-a3-settle-all-32x8.json](fastpath/setdef-setdef-e3a41e9-model-a3-settle-all-32x8.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K1 | zero_injected | 0.0165 | 0.079 (0.077-0.081) | 4.8 | 0.004 | - | yes | - | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K3 | zero_injected | 0.0163 | 0.061 (0.060-0.062) | 3.7 | - | 0.003 | yes | - | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K2 | zero_injected | 0.0481 | 0.085 (0.084-0.089) | 1.8 | 0.002 | - | yes | - | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K4 | zero_injected | 0.0163 | 0.071 (0.068-0.074) | 4.4 | 0.003 | - | yes | - | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K6 | zero_injected | 0.0153 | 0.061 (0.059-0.062) | 4.0 | - | 0.003 | yes | - | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K5 | zero_injected | 0.0481 | 0.085 (0.083-0.086) | 1.8 | 0.002 | - | yes | - | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K1 | nominal | 0.0165 | 0.159 (0.157-0.160) | 9.6 | 0.008 | - | yes | 79952 / 80000 | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K3 | nominal | 0.0163 | 0.061 (0.060-0.063) | 3.7 | - | 0.003 | yes | -32 / 0 | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K2 | nominal | 0.0481 | 0.135 (0.134-0.139) | 2.8 | 0.005 | - | yes | 49632 / 43691 | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K4 | nominal | 0.0163 | 0.151 (0.149-0.153) | 9.3 | 0.008 | - | yes | 80160 / 80000 | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K6 | nominal | 0.0153 | 0.061 (0.060-0.062) | 4.0 | - | 0.003 | yes | -416 / 0 | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | micro | a3 | K5 | nominal | 0.0481 | 0.134 (0.132-0.136) | 2.8 | 0.005 | - | yes | 49376 / 43691 | no | [r2-merge2-08ece53-micro-a3.json](fastpath/r2-merge2-08ece53-micro-a3.json) |
| r2 | merge2 | 08ece53 | model | a3 / settle-all | qwen-settle-all | native | 89.3276 | 89.328 (88.1-90.2) | 1.0 | - | - | yes | - | no | [r2-merge2-08ece53-model-a3-settle-all.json](fastpath/r2-merge2-08ece53-model-a3-settle-all.json) |
| r2 | merge2 | 08ece53 | model | a3 / settle-all | qwen-settle-all | zero_injected | 89.3276 | 149.338 (147.8-149.5) | 1.7 | 0.092 | - | yes | - | no | [r2-merge2-08ece53-model-a3-settle-all.json](fastpath/r2-merge2-08ece53-model-a3-settle-all.json) |
| r2 | merge2 | 08ece53 | model | a3 / settle-all | qwen-settle-all | nominal | 89.3276 | 149.125 (147.3-152.8) | 1.7 | 0.091 | - | yes | -212811 / 9105408 | no | [r2-merge2-08ece53-model-a3-settle-all.json](fastpath/r2-merge2-08ece53-model-a3-settle-all.json) |
| r2 | merge2 | 08ece53 | model | a3 / settle-all-32x8 | qwen-settle-all-32x8 | native | 341.2666 | 341.267 (339.1-341.7) | 1.0 | - | - | yes | - | no | [r2-merge2-08ece53-model-a3-settle-all-32x8.json](fastpath/r2-merge2-08ece53-model-a3-settle-all-32x8.json) |
| r2 | merge2 | 08ece53 | model | a3 / settle-all-32x8 | qwen-settle-all-32x8 | zero_injected | 341.2666 | 547.750 (546.5-548.3) | 1.6 | 0.063 | - | yes | - | no | [r2-merge2-08ece53-model-a3-settle-all-32x8.json](fastpath/r2-merge2-08ece53-model-a3-settle-all-32x8.json) |
| r2 | merge2 | 08ece53 | model | a3 / settle-all-32x8 | qwen-settle-all-32x8 | nominal | 341.2666 | 549.443 (549.2-556.3) | 1.6 | 0.064 | - | yes | 1692878 / 45822144 | no | [r2-merge2-08ece53-model-a3-settle-all-32x8.json](fastpath/r2-merge2-08ece53-model-a3-settle-all-32x8.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M2-w13 | zero_injected | 0.0532 | 0.0615 (0.0614-0.0637) | 1.15 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M2-w13 | nominal | 0.0532 | 0.1352 (0.1352-0.1372) | 2.54 | - | - | yes | 73712 / 65536 | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M2-w2 | zero_injected | 0.0327 | 0.0512 (0.0512-0.0514) | 1.56 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M2-w2 | nominal | 0.0327 | 0.0912 (0.0901-0.0922) | 2.78 | - | - | yes | 39952 / 32768 | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M32-w13 | zero_injected | 0.4731 | 0.5038 (0.5018-0.5059) | 1.07 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M32-w13 | nominal | 0.4731 | 1.0240 (1.0220-1.0251) | 2.16 | - | - | yes | 520192 / 462848 | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M32-w2 | zero_injected | 0.2396 | 0.2683 (0.2662-0.2685) | 1.12 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M32-w2 | nominal | 0.2396 | 0.5284 (0.5263-0.5286) | 2.21 | - | - | yes | 260096 / 231424 | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M256-w13 | zero_injected | 0.7890 | 0.8151 (0.8110-0.8178) | 1.03 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M256-w13 | nominal | 0.7890 | 1.4059 (1.4008-1.4090) | 1.78 | - | - | yes | 590832 / 524288 | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M256-w2 | zero_injected | 0.3768 | 0.4342 (0.4321-0.4362) | 1.15 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3 | M256-w2 | nominal | 0.3768 | 0.7291 (0.7270-0.7311) | 1.93 | - | - | yes | 294912 / 262144 | no | [r2-merge2-08ece53-kernel-a3.json](fastpath/r2-merge2-08ece53-kernel-a3.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M2-w13 | zero_injected | 0.0532 | 0.0615 (0.0614-0.0637) | 1.15 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M2-w13 | nominal | 0.0532 | 4.0622 (4.0611-4.0643) | 76.33 | - | - | yes | 4000752 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M2-w2 | zero_injected | 0.0327 | 0.0512 (0.0512-0.0514) | 1.56 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M2-w2 | nominal | 0.0327 | 4.0520 (4.0509-4.0520) | 123.78 | - | - | yes | 4000768 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M32-w13 | zero_injected | 0.4731 | 0.5038 (0.5018-0.5059) | 1.07 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M32-w13 | nominal | 0.4731 | 20.5036 (20.5015-20.5056) | 43.34 | - | - | yes | 19999743 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M32-w2 | zero_injected | 0.2396 | 0.2683 (0.2662-0.2685) | 1.12 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M32-w2 | nominal | 0.2396 | 24.2678 (24.2666-24.2700) | 101.29 | - | - | yes | 23999489 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M256-w13 | zero_injected | 0.7890 | 0.8151 (0.8110-0.8178) | 1.03 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M256-w13 | nominal | 0.7890 | 16.8161 (16.8090-16.8214) | 21.31 | - | - | yes | 16001008 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M256-w2 | zero_injected | 0.3768 | 0.4342 (0.4321-0.4362) | 1.15 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms | M256-w2 | nominal | 0.3768 | 20.4339 (20.4338-20.4360) | 54.23 | - | - | yes | 19999744 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M2-w13 | zero_injected | 0.0532 | 0.0615 (0.0614-0.0637) | 1.15 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M2-w13 | nominal | 0.0532 | 24.6385 (24.6373-24.6415) | 462.99 | - | - | yes | 24577008 / 24576000 | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M2-w2 | zero_injected | 0.0327 | 0.0512 (0.0512-0.0514) | 1.56 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M2-w2 | nominal | 0.0327 | 12.3402 (12.3392-12.3412) | 376.96 | - | - | yes | 12289024 / 12288000 | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M32-w13 | zero_injected | 0.4731 | 0.5038 (0.5018-0.5059) | 1.07 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M32-w13 | nominal | 0.4731 | 174.0723 (174.0707-174.0759) | 367.97 | - | - | yes | 173568511 / 173568000 | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M32-w2 | zero_injected | 0.2396 | 0.2683 (0.2662-0.2685) | 1.12 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M32-w2 | nominal | 0.2396 | 87.0513 (87.0513-87.0554) | 363.34 | - | - | yes | 86782974 / 86784000 | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M256-w13 | zero_injected | 0.7890 | 0.8151 (0.8110-0.8178) | 1.03 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M256-w13 | nominal | 0.7890 | 197.4226 (197.4198-197.4273) | 250.22 | - | - | yes | 196607488 / 196608000 | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M256-w2 | zero_injected | 0.3768 | 0.4342 (0.4321-0.4362) | 1.15 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g | M256-w2 | nominal | 0.3768 | 98.7382 (98.7361-98.7402) | 262.04 | - | - | yes | 98303998 / 98304000 | no | [r2-merge2-08ece53-kernel-a3-bw4g.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M2-w13 | zero_injected | 0.0532 | 0.0625 (0.0614-0.0635) | 1.17 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M2-w13 | nominal | 0.0532 | 4.0622 (4.0602-4.0644) | 76.33 | - | - | yes | 3999744 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M2-w2 | zero_injected | 0.0327 | 0.0512 (0.0512-0.0512) | 1.56 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M2-w2 | nominal | 0.0327 | 4.0520 (4.0499-4.0520) | 123.78 | - | - | yes | 4000768 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M32-w13 | zero_injected | 0.4731 | 0.5018 (0.5015-0.5040) | 1.06 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M32-w13 | nominal | 0.4731 | 20.5036 (20.5024-20.5048) | 43.34 | - | - | yes | 20001791 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M32-w2 | zero_injected | 0.2396 | 0.2662 (0.2662-0.2685) | 1.11 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M32-w2 | nominal | 0.2396 | 24.2678 (24.2657-24.2698) | 101.29 | - | - | yes | 24001536 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M256-w13 | zero_injected | 0.7890 | 0.8151 (0.8090-0.8215) | 1.03 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M256-w13 | nominal | 0.7890 | 16.8131 (16.8090-16.8192) | 21.31 | - | - | yes | 15997953 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M256-w2 | zero_injected | 0.3768 | 0.4342 (0.4321-0.4362) | 1.15 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-lat2ms-auto-pf2 | M256-w2 | nominal | 0.3768 | 20.4339 (20.4319-20.4349) | 54.23 | - | - | yes | 19999744 / 2000000 | no | [r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-lat2ms-auto-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M2-w13 | zero_injected | 0.0532 | 0.2294 (0.2292-0.2337) | 4.31 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M2-w13 | nominal | 0.0532 | 24.6190 (24.6180-24.6200) | 462.62 | - | - | yes | 24389631 / 24576000 | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M2-w2 | zero_injected | 0.0327 | 0.1597 (0.1577-0.1638) | 4.88 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M2-w2 | nominal | 0.0327 | 12.3218 (12.3217-12.3238) | 376.40 | - | - | yes | 12162048 / 12288000 | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M32-w13 | zero_injected | 0.4731 | 1.3112 (1.3064-1.3337) | 2.77 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M32-w13 | nominal | 0.4731 | 173.6131 (173.6120-173.6141) | 367.00 | - | - | yes | 172301804 / 173568000 | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M32-w2 | zero_injected | 0.2396 | 0.9011 (0.8970-0.9257) | 3.76 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M32-w2 | nominal | 0.2396 | 86.8209 (86.8209-86.8210) | 362.38 | - | - | yes | 85919758 / 86784000 | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M256-w13 | zero_injected | 0.7890 | 1.7224 (1.6972-1.7477) | 2.18 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M256-w13 | nominal | 0.7890 | 196.6725 (196.6714-196.6735) | 249.27 | - | - | yes | 194950148 / 196608000 | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M256-w2 | zero_injected | 0.3768 | 0.9114 (0.9011-0.9263) | 2.42 | - | - | yes | - | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
| r2 | merge2 | 08ece53 | kernel | a3-bw4g-helper-pf2 | M256-w2 | nominal | 0.3768 | 98.3470 (98.3469-98.3480) | 261.01 | - | - | yes | 97435648 / 98304000 | no | [r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json](fastpath/r2-merge2-08ece53-kernel-a3-bw4g-helper-pf2.json) |
