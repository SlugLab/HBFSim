# Access-cost micro-benchmark

What one rewritten global-memory access costs on the GPU with the current
device helper, measured on a kernel whose native time is known. It is the
"before" measurement and the failing gate of the device-helper fix.

## What runs

`benchmarks/cuda/access_cost_bench` launches one kernel
(`benchmarks/cuda/access_cost_kernels.cu`): 4,096 warps (512 blocks of 256
threads), each lane doing 128 four-byte loads, 64 MiB per launch, every byte
read once, 16,777,216 lane accesses per launch. The page size of the layout is
16 KiB, the page size of the default profile.

| case | layout | buffer | request accounting |
|---|---|---|---|
| K1 | 32 lanes of a warp on one page | registered (timing range) | on |
| K2 | 32 lanes of a warp on 32 pages | registered | on |
| K3 | as K1 | not registered (every access out of range) | on |
| K4 | as K1 | registered | off |
| K5 | as K2 | registered | off |
| K6 | as K3 | not registered | off |

"Request accounting" is the per-module access counters the launch gate
switches on with `hbfsim_access_accounting_begin_v2` (the vLLM adapter's
`--request-accounting`, used by every timed cell of the evaluation harness).

Modes: `native` (no agent, kernel not rewritten); `nominal` (under
`scripts/run_with_bpftime.sh`, FAST timing model,
`configs/profiles/hbf-flash-application16k-2tib.json`, time_scale 1);
`floor` (same profile with read_latency_ns = 1, the smallest value the
profile loader accepts, and aggregate bandwidth 10^18 B/s, so the modeled
wait is at most a few ns per request). The runtime has no zero-wait switch for
the FAST path yet (it is UCIe-only); `floor` stands in for it, so
floor - native is helper cost, not modeled wait.

Each launch is timed with CUDA events; each launch's per-warp sums are
compared with a CPU reference. A case runs 5 warm-ups and 30 timed launches,
but stops after 2 timed launches once it has used 300 s of GPU time
(`--case-seconds`, `--min-launches`).

Derived numbers (`scripts/perf/run_access_cost.py`):
ns per lane access = (median instrumented - median native) / 16,777,216;
ns per warp call = 32 x that; fast requests per lane access from the FAST
request counter (`hbfsim_get_stats`, all launches of the case);
service requests / in-range access from the accounting snapshot.

## Command

    python3 scripts/perf/run_access_cost.py --gpu-lock <gpu lock file> \
        --build-dir <hbfsim build> --bpftime-build-dir <agent build> \
        --out before.json [--compare before.json] [--check]

The build needs `access_cost_bench` and `access_cost_probe`
(`cmake/packages/bench.cmake`). `--gpu-lock` takes the lock around each
benchmark process only; one run of the baseline helper takes about one hour.

## Baseline result (helper before the fix: ba6ad88 + this benchmark, commit 9d5dd1b)

NVIDIA RTX PRO 6000 Blackwell Server Edition 97,887 MiB,
driver 595.112.07; hbfsim built
with CUDA 13.0 (sm_120), bpftime agent from `scripts/build_patched_bpftime.sh`
(patch chain 0001 + 0002-ptx-target, CUDA 12.8). Run 2026-12-18
05:48:22Z-06:50:10Z UTC; nvidia-smi before and after every process: 0 MiB
used, no other compute process. All checksums matched; the pass rewrote 33
instructions of the kernel. Raw record:
`docs/perf/access-cost-baseline.json` (scratch paths replaced by `<scratch>`).

| mode | case | launches | native median ms | median ms (p10-p90) | slowdown | ns / lane access | ns / warp call | fast requests / lane access | service requests / in-range access |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nominal | K1 | 3 | 0.0167 | 164801.766 (163856.188-165747.344) | 9875465.1 | 9822.950 | 314334.39 | 0.9998 | 0.9998 |
| nominal | K2 | 3 | 0.0488 | 167010.812 (165121.281-168900.344) | 3423475.2 | 9954.617 | 318547.75 | 1.0000 | 1.0000 |
| nominal | K3 | 3 | 0.0167 | 139614.062 (138842.797-140385.328) | 8358121.3 | 8321.646 | 266292.66 | 0.0000 | - |
| nominal | K4 | 35 | 0.0164 | 1420.801 (1328.154-1484.455) | 86381.4 | 84.685 | 2709.93 | 0.0312 | - |
| nominal | K5 | 4 | 0.0482 | 99842.457 (99476.562-100208.352) | 2071076.5 | 5951.071 | 190434.28 | 1.0000 | - |
| nominal | K6 | 35 | 0.0159 | 761.370 (738.363-774.375) | 47776.7 | 45.380 | 1452.17 | 0.0000 | - |
| floor | K1 | 3 | 0.0167 | 167888.438 (167038.359-168738.516) | 10060428.7 | 10006.930 | 320221.75 | 0.9998 | 0.9998 |
| floor | K2 | 3 | 0.0488 | 166865.649 (166624.453-167106.844) | 3420499.6 | 9945.965 | 318270.87 | 1.0000 | 1.0000 |
| floor | K3 | 3 | 0.0167 | 137639.546 (137567.609-137711.484) | 8239915.1 | 8203.955 | 262526.57 | 0.0000 | - |
| floor | K4 | 35 | 0.0164 | 1367.134 (1303.597-1492.734) | 83118.5 | 81.487 | 2607.57 | 0.0312 | - |
| floor | K5 | 3 | 0.0482 | 101054.019 (100336.562-101771.477) | 2096208.5 | 6023.286 | 192745.15 | 1.0000 | - |
| floor | K6 | 35 | 0.0159 | 768.647 (737.946-790.630) | 48233.3 | 45.814 | 1466.05 | 0.0000 | - |

Counters (sums over all launches of the case, nominal mode):

| case | launches | in-range accesses | service requests | FAST requests |
|---|---:|---:|---:|---:|
| K1 | 3 | 50,331,648 | 50,320,760 | 50,320,760 |
| K2 | 3 | 50,331,648 | 50,331,648 | 50,331,648 |
| K3 | 3 | 0 (50,343,936 out of range) | 0 | 0 |
| K4 | 35 | (accounting off) | - | 18,350,080 |
| K5 | 4 | (accounting off) | - | 67,108,864 |
| K6 | 35 | (accounting off) | - | 0 |

## Reading

- With request accounting on, the baseline helper issues one service request
  per lane even when all 32 lanes of a warp read the same page: K1 has
  50,320,760 service requests for 50,331,648 in-range accesses (0.9998). With
  accounting off the same kernel issues one request per warp and page: K4 has
  18,350,080 FAST requests in 35 launches = 524,288 per launch = 1/32 of the
  lane accesses. So turning accounting on is what splits the warp (the
  per-lane `account_add` loops run before `__activemask` and
  `__match_any_sync` form the page group).
- Accounting also dominates the time: K1 costs about 9,800 ns per lane
  access, K4 (the same kernel without accounting) 85 ns; out-of-range reads
  cost 8,300 ns with accounting (K3) and 45 ns without (K6).
- The modeled wait is not what costs: nominal and floor agree within a few
  percent in every case (K4: 1,421 ms vs 1,367 ms per launch; K1: 164.8 s vs
  167.9 s).
- Without accounting, cost tracks the number of requests: K4 (524,288
  requests per launch) 1.42 s, K5 (16,777,216 per launch) 99.8 s, i.e. about
  2.7 us and 6.0 us per request.
- K6 shows that a launch with no pointer argument in a registered range still
  runs the rewritten kernel (the gate records `modeled: false`, the kernel
  is 48,000x slower than native).

## Gate for the helper fix

`scripts/perf/test_run_access_cost.py RecordedSampleGate` applies the M1
thresholds to a recorded run: K1 service requests per in-range access
<= 1/16; against a "before" run, ns per lane access <= 0.25x on K1, <= 0.5x
on K2, <= 0.1x on K3. On the baseline sample it fails ("K1: service_requests /
in_range_accesses = 0.9998 > 0.0625"; `BaselineSampleTest` keeps checking
that). Since the fix it runs on the fixed helper's record and passes; see
"Gate" in the section below.

## After the device-helper fix (98fa924 + 9 commits)

Same machine and GPU as the baseline run (RTX PRO 6000 Blackwell Server
Edition, driver 595.112.07);
hbfsim built with CUDA 13.0 for sm_120; bpftime agent of the merged tree
(`scripts/build_patched_bpftime.sh`, patch chain 0002-0005, CUDA 13.0).
Runs 2026-12-18 07:33-10:04 UTC, each benchmark process under the shared
GPU lock (no other compute process inside the lock; the GPU was shared with
other packages between processes).

Cost mode is now `zero_injected` (`HBFSIM_HBF_WAIT_MODE=zero_injected`:
the FAST path computes, counts and charges every request but skips the
wait), replacing the floor-latency stand-in of the baseline run, so
zero_injected - native is the helper's own cost at the real profile. The
"before" row is integration/main 98fa924 measured the same way (one launch
per case: its accounting-on cases take 140-180 s per launch). Per-step rows
used one warm-up and up to 10 timed launches (60 s budget per case); each
row's build is the commit named in it. Command (per row, `--process-per-case`
keeps each GPU-lock hold short; K3/K6 share K1/K4's process):

    python3 -B scripts/perf/run_access_cost.py --gpu-lock $G/.gpu.lock \
        --build-dir <build of the commit> --bpftime-build-dir <agent build> \
        --out <name>.json --process-per-case --modes zero_injected \
        --warmup 1 --launches 10 --min-launches 1 --case-seconds 60

Raw records: `docs/perf/access-cost-runs/` (scratch prefix replaced by
`<scratch>`; the `git.commit` field inside is the worktree head when the
run started, not the build's commit: use the file name).

### ns per lane access by step (zero_injected)

| step (commit) | K1 | K2 | K3 | K4 | K5 | K6 | K1 service requests / in-range access |
|---|---:|---:|---:|---:|---:|---:|---:|
| before: integration/main 98fa924 | 9882.1 | 9950.1 | 8424.4 | 78.2 | 10762.3 | 41.0 | 0.9998 |
| D1 group first (c7ad81e) | 81.2 | 10292.2 | 36.9 | 79.3 | 10680.2 | 37.4 | 0.0312 |
| D2 device range table (ffce4d4) | 48.6 | 10591.4 | 39.4 | 49.5 | 10640.4 | 0.192 | 0.0312 |
| D3 out-of-range path (bcdd29c) | 54.6 | 10512.2 | 36.6 | 53.8 | 10886.4 | 0.108 | 0.0312 |
| D4 wait loop (10fbf3b) | 53.2 | 10515.5 | 37.1 | 53.5 | 10878.6 | 0.108 | 0.0312 |
| channel fetch_max/fetch_add (1925f5e) | 45.2 | 46.3 | 36.6 | 46.2 | 48.7 | 0.108 | 0.0312 |
| cohort fetch_add (b18741f) | 46.4 | 47.4 | 0.266 | 46.3 | 45.0 | 0.109 | 0.0312 |
| header fields from the copy (295047d) | 0.589 | 3.47 | 0.262 | 0.33 | 3.47 | 0.102 | 0.0312 |

What each step did (commit messages carry the detail):

- D1 `c7ad81e` group first, account once: the helper takes the lane mask at
  entry, decides every lane's outcome without returning early, forms page
  groups over that mask, and accounts at the end with one atomic per counter
  and lane class. K1 with accounting on now makes one request per warp and
  page (1/32 of the lane accesses), K3 drops 228x.
- D2 `ffce4d4` range table in device memory: a sequence-locked copy after the
  wait track in the device state allocation, written by the context through
  a RangeTable writer; the module globals are read with plain loads.
  Out-of-range calls without accounting (K6) no longer read host memory.
- D3 `bcdd29c` the device timing state is cached per (alias, generation) in a
  helper-written module global; accesses outside the copy's envelope skip
  the search; calls with nothing to model skip grouping.
- D4 `10fbf3b` FAST waits read only the GPU clock and poll shutdown/fault at
  most once per 100 us (naps capped at 100 us). It changes nothing in
  zero_injected mode, which skips the wait; its effect is on nominal waits
  (a shutdown during a 2 s modeled wait is seen 20.2 ms after launch when
  raised at 20 ms, tests/gpu/access_accounting_live_test).
- `1925f5e` the FAST channel is reserved with fetch_max + fetch_add instead
  of a compare-and-swap loop: K2/K5 (one request per lane) drop from about
  10,500 to 46 ns per lane access. This was the cost of K2 that D1-D4 left
  (see the reading below).
- `b18741f` cohort accounting totals are added with one fetch_add far from
  saturation: K3 (accounting on, all out of range) 36.6 -> 0.27 ns.
- `295047d` the copy also carries the control header; the FAST path reads its
  fixed fields (model, latencies, bandwidth, time scale, flags, pool slots,
  empirical curve) from device memory: K1 46 -> 0.59 ns, K4 46 -> 0.33 ns,
  K2/K5 46 -> 3.5 ns.

Kernel time per launch, before (98fa924) and after (295047d), zero_injected:

| case | median ms per launch, before | median ms per launch, after | native ms | ratio before/after |
|---|---:|---:|---:|---:|
| K1 | 165794.2 | 9.907 | 0.0171 | 16736 |
| K2 | 166935.5 | 58.201 | 0.0482 | 2868 |
| K3 | 141338.2 | 4.415 | 0.0167 | 32015 |
| K4 | 1311.7 | 5.561 | 0.0174 | 236 |
| K5 | 180561.6 | 58.275 | 0.0487 | 3098 |
| K6 | 688.0 | 1.720 | 0.0168 | 400 |


### Accounting semantics: old and new totals

Per-lane counters are unchanged by the fix; request and modeled-time
counters are not, because the old helper split warps when accounting was on.
Nominal mode, per launch (baseline record vs D1 run):

| case | counter | baseline helper | fixed helper |
|---|---|---:|---:|
| K1 | supported / in-range / service-completed accesses | 16,781,312 / 16,777,216 / 16,777,216 | 16,781,312 / 16,777,216 / 16,777,216 |
| K1 | in-range intersection bytes | 67,108,864 | 67,108,864 |
| K1 | FAST requests (= service requests) | 16,773,587 | 524,288 |
| K1 | fast_modeled_ns | 167,735,866,667 | 5,242,880,000 |
| K2 | FAST requests, fast_modeled_ns | 16,777,216, 167,772,160,000 | 16,777,216, 167,772,160,000 |
| K3 | supported / native out-of-range accesses | 16,781,312 / 16,781,312 | 16,781,312 / 16,781,312 |

The fixed value is the defined one: a request is one warp-instruction page
group, "the lanes of one warp instruction that touch the same page of the
same range" (docs/reference/arch-pools.md, Timing model), and the same
kernel with accounting off issued 524,288 requests per launch on the baseline
helper too (K4). So every model result taken with request accounting on
(the evaluation harness's `--request-accounting`) charged up to 32 times
the modeled requests, page groups and wait of a warp whose lanes share a
page, and the wait counters (wait_events, charged, critical) with them.
Without accounting a warp split the same way whenever its lanes diverged
before grouping (some lanes out of range) or one lane was still inside the
previous call's critical-wait record:
tests/gpu/access_accounting_live_test on the 98fa924 helper gives 2,100
requests where 1,024 are defined for a warp with 16 lanes out of range,
accounting off, and 32,747 for the same-page case with accounting on.

### Reading

- H1: after D1 + D2, K2 did not improve
  (10,591 vs 9,950 ns), which by the H1 criterion means host-memory
  reads were not K2's cost. Its cost was the channel-tail compare-and-swap
  loop retried by every waiting warp; with fetch_max + fetch_add,
  tests/gpu/wait_stats_live_test's 8,192-warp zero-injected case went from
  1,320 ms to 11.4 ms and its charged and critical wait became exactly the
  defined k x d x W and k x d (they had absorbed the simulator's own
  contention: 3.95e12 ns charged where 5.24e11 is defined).
- After that, K1/K4 cost was the dozen per-request reads of the host-mapped
  header (1.45 us per warp call in the real runtime against about 0.1 us in
  the GPU test fixture, whose control region is in device memory); reading
  them from the copy removed it.
- Measured and not kept: raising the critical-wait launch maximum with
  fetch_max instead of its CAS loop changed nothing measurable (K1 43.8 vs
  44.8-46.4 ns), so it was reverted.
- What remains on K1 (0.59 ns per lane access, 18.9 ns per warp call, 580x
  native on this tiny kernel) is the per-call work of the helper; K2/K5
  (32 requests per warp call) 111 ns per warp call.

### Gate

`scripts/perf/test_run_access_cost.py RecordedSampleGate` (ctest
`access_cost_m1_gate`, no longer WILL_FAIL) applies the M1 thresholds to
`access-cost-runs/7-header-copy-295047d.json` against
`access-cost-runs/0-before-98fa924.json`, both zero_injected: K1 service
requests / in-range access 0.0312 (<= 1/16), ns per lane access
after/before K1 0.00006 (<= 0.25), K2 0.00035 (<= 0.5), K3 0.00003 (<= 0.1).
`BaselineSampleTest` keeps checking that the baseline record fails.

### Not done here

- No model run (Qwen3-30B, OLMoE) with this helper (plan section 5 M3/M4,
  package P-E2E).
- The timing-future path (`__hbfsim_timing_future_issue_v1`) still groups
  with `__activemask` and per-lane system atomics; the arch-pool path's
  internal locks are unchanged; reference (HYBRID) requests still go to the
  host daemon.
