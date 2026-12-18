# FAST settle mode

FAST settle is the default implementation of the FAST timing path for the
profiles it models. The kernel runs at close to native speed and only logs
which pages of HBF-registered ranges it touches; the modeled HBF delay of the
launch is computed once, when the launch's last warp finishes, and applied
there (or only recorded). The per-access helper (`__hbfsim_resolve` at every
load) remains selectable and is the fallback for everything else.

## Which implementation a run gets

The PTX pass rewrites a module before the run's context exists and sees
neither the profile nor the timing model, so it chooses from the environment
(`include/hbfsim/fast_impl.hpp`):

    HBFSIM_FAST_IMPL=settle      settle, whatever the profile
    HBFSIM_FAST_IMPL=helper      the per-access helper
    unset / empty / auto         settle if HBFSIM_FAST_PROFILE names a profile
                                 settle models; otherwise the helper

A profile settle models has architecture pools (one pool; any number of
stacks, with or without a link), the per-launch page filter
(`charge_filter: per_launch_page`) and no HBM cache: `configs/profiles/arch/a2`
and `a3`. For the others the pass emits the helper and writes the reason into
the pass manifest (`pass-manifests.jsonl`, `"fast_impl": "helper"`,
`"fast_impl_reason"`):

| reason | profiles | why settle does not model it |
|---|---|---|
| `hbm_cache` | a1, a4-nvlink, a4-pcie, nvme-* | hit or miss depends on earlier launches, prefetches and replacement; settle keeps no cache state |
| `no_architecture_pools` | a0, the default flash profile | the legacy single FAST channel charges one request per warp page group, not per page and launch |
| `no_per_launch_page_filter` | pools with `charge_filter: none` | every access group is a request |
| `several_pools` | more than one pool | pages of one launch can have different service times (not implemented) |
| `no_fast_profile` | no `HBFSIM_FAST_PROFILE` | the launcher did not say which profile or timing model it runs (reference and hybrid timing need the helper) |
| `fast_profile_unreadable` | the named file does not load | |

The FAST-path launchers of this repository name their profile:
`scripts/eval/arch/run_matrix.py` (every timed cell, its `profile.json`),
`scripts/perf/run_access_cost.py` (every instrumented process) and
`tests/gpu/prefetch_hit_check.py`. So a3/a2 cells run settle and a1/a4/nvme
cells the helper in the same matrix; `smoke-summary.json` of
`tests/gpu/run_arch_smoke.py` records per pass which one ran.

The choice is per module (all of a process's modules get the same one), not
per launch. A fallback inside a settle kernel (a call to `__hbfsim_resolve`
behind a launch-uniform predicate) was not taken: ptxas sizes the whole kernel
for any call it contains (the helper-rewritten fused_moe_kernel had 96-128
registers and a 240-byte stack against 40-94 natively), which would undo
settle's speed. A per-launch switch between two rewritten variants of a kernel
would have to live in the launch gate.

Runtime switches:

    export HBFSIM_FAST_SETTLE_MODE=apply         # default: the launch waits the delay
    export HBFSIM_FAST_SETTLE_MODE=accumulate    # record the delay, do not wait
    export HBFSIM_PTXAS=off                      # do not read native register counts

`HBFSIM_HBF_WAIT_MODE=zero_injected` also records without waiting.

## What the kernel does

The PTX pass (`src/ptxpass_hbf/transform.cpp`, `TransformRequest::fast_settle`)
changes an entry kernel that has global loads in three places:

- At the top, every thread calls `__hbfsim_settle_enter` once. One lane per
  converged group looks up the page-state view of the launch (first address
  and size of the page-state hull, the page-state array, the launch epoch
  from `%gridid`) and shuffles it to the others.
- Before each `ld.global` and 16-byte `cp.async` it emits about 20 PTX
  instructions and no call: if the address lies in the hull and its page
  differs from the page this thread logged last, it loads the page's state
  word; a state that is neither this launch's epoch nor "outside every range"
  is a first touch in this launch, so the thread counts it in its chain,
  claims the page with `atom.exch` and, if the exchange returned an older
  value, counts the page. Nothing waits. The original instruction is kept
  as it was (FAST ranges are never translated).
- Each load whose page is registered also adds one in-range access and its
  bytes to two per-thread registers (for request accounting and for the
  wave count).
- Before every `ret` / `exit` it calls `__hbfsim_settle_exit` with the
  thread's chain, pages, in-range accesses and bytes, the native kernel's
  register count (an immediate) and the area. One lane per converged group
  adds the group's pages and thread count to the launch's slot with one
  atomic, the number of its threads that read a registered page with a
  second, raises the launch's chain, and, when request accounting is on,
  adds the group's in-range accesses and bytes; the group that completes the
  thread count settles the launch.

Stores are not instrumented in this mode (FAST weights are read-only).
Device functions (`.func`) keep the helper call for their loads.

## Delay rule

For a launch that touched P distinct registered pages whose longest sequence
of first touches is K:

    delay = max(K x page service,
                ceil(P / stacks) x per-stack page transfer,
                linked pool: P x link page transfer + link round trip)

with every time multiplied by the profile's `time_scale`. "page service" is
`arch::pool_service` of one page (max(read latency, per-stack transfer), plus
the link terms), the same per-page service time the helper path charges.

K is counted as follows. A thread's sequence is the number of pages it found
untouched in this launch, in program order. A warp's is the longest of its
threads'. K is the longest warp sequence times the launch's waves,
ceil(busy blocks / (blocks per SM x SMs)): blocks of a later wave touch their
pages after the earlier wave has ended and wait again.

- Busy blocks = ceil(threads that read a registered page / block threads).
  Blocks that return before any such load (the padding blocks vLLM's
  fused_moe_kernel launches for the expert-aligned token blocks) free their
  SM slot at once and form no wave.
- Blocks per SM is the smallest of: the SM thread limit divided by the block
  size; the SM block limit; the SM's shared memory divided by the block's
  shared memory plus the per-block reservation; and the SM's register file
  divided by the block's registers (registers are allocated per warp in units
  of 256). The runtime reads the SM count and limits from the device; the
  settling thread reads its block's shared memory, static plus dynamic, from
  %total_smem_size. The register count is the NATIVE kernel's: the PTX pass
  compiles the unmodified module once with ptxas (`HBFSIM_PTXAS`, else the
  toolkit ptxas found at build time; cached per module) and passes each
  entry's count to the exit call, so the waves are those of the kernel being
  modeled, not of the instrumented one. Without ptxas the register limit is
  left out.

This is the per-launch page filter of the helper path (`charge_filter:
per_launch_page`, one charge per page per launch) evaluated as if every warp
issued its first touches back to back. It differs from the helper path's
in-kernel wait in these ways:

- The delay is added after the kernel's own work. On the device the waits
  would overlap the kernel's compute, so a launch's modeled time can exceed
  the in-kernel-wait model by at most that launch's native kernel time.
- A thread that touches a page another warp claimed a moment earlier is not
  counted as waiting for it.
- K is the longest warp sequence times the waves, an upper bound of what one
  SM's sequence of blocks waits when busy blocks differ in length. On the
  Qwen3-30B fused_moe shapes with a 2 ms read latency the settled delay is
  within +0.2 % to +0.9 % of the in-kernel physical waits of the inline
  first-touch prototype (R-A); before busy blocks were counted it was up to
  +26 % (docs/perf/fastpath.md, rounds sel and setdef). Counting waves from the instrumented
  launch's own schedule was tried and dropped: its blocks finish without
  waiting, the block scheduler spreads them unevenly, and the count varied
  between runs (3, 4 or 5 waves for 512 blocks on 188 SMs where an even split
  gives 3).
- Pages are counted on page-aligned frames of the address space starting at
  the lowest registered range. A range whose base is not page-aligned relative
  to that start (counted in `misaligned_ranges`) can move one page per range
  boundary between ranges.
- Two instrumented launches running at the same time share the page-state
  array; a page both touch can be counted in both (over-count, never under).
- CUDA-graph replay has not been tested (the epoch comes from `%gridid`).

## What the runtime refuses

The runtime builds the settle area whenever the range table changes
(`src/cuda_runtime/context.cpp`, `update_fast_settle`) and publishes it in
`ControlSnapshotHead::fast_area_address`. It refuses, and a settle kernel then traps at
its first launch instead of running unmodeled, when: the timing model is not
FAST; the profile has no architecture pools; the pool table has an HBM cache
or no per-launch page filter; the ranges are not all FAST ranges on one pool;
a range's page size differs from the pool page size; or the hull would need
more than 2^28 page states. The first four are the profile-level reasons the
pass already avoids when the profile is named; the reason is printed once to
stderr whenever settle kernels may meet it (`fast_impl::settle_expected`).

## Overlap: what the settle wait runs alongside

The settling thread waits on the GPU clock at the end of its launch, on the
launch's stream (`settle_live` case `overlap`, 2 ms delay): `cuLaunchKernel`
returns in 0.010 ms, so the host is never blocked by the delay and prepares
the next launches meanwhile (kernel tier: host enqueue 0.16-0.18 ms per gated
fused_moe launch both at 20 us and at 2 ms read latency); a kernel on another
stream ends 0.026 ms after the settled launch began; the next kernel on the
same stream starts after the wait (stream order, which is the data
dependence). Which overlaps the model allows:

- Allowed: the delay with other streams' work and with host work. Both happen
  in the run as they would on hardware.
- Not modeled: the delay with the launch's own compute. The wait follows the
  kernel's work, so the modeled launch time is native + delay, at most the
  launch's native time above an in-kernel-wait model.
- Not a measure of the delay: wall-clock nominal - zero of a host-bound
  process. When the host takes longer between launches than the GPU waits,
  the wait hides in host time (Qwen3-30B 2+2: nominal - zero 6.6 ms for 9.1 ms
  modeled, round sel). The modeled time is native + `critical_wait_ns`.

## Request accounting

With request accounting on (`--request-accounting`), every load that reads a
registered page counts as an in-range, modeled-admitted and service-completed
access of its width, and each first-touched page as one service request, in
the module's access-accounting counters; the settling thread adds the
launch's totals once. Loads outside every range are not counted
(`supported_*`, `native_out_of_range_*` and `unclassified_*` stay 0 in settle
mode).

## Counters and reports

The settling warp adds, per launch: `fast_requests` += P, `fast_modeled_ns` +=
P x unscaled page service, `wait_events` += 1 and `charged_wait_ns` and
`critical_wait_ns` += delay when the delay is not 0, `realized_wait_ns` += the
time it waited. So `critical_wait_ns` is the modeled exposed delay of the
launches, and native time + `critical_wait_ns` is the modeled time. The area
also keeps totals and the last 4,096 launch records (grid, pages, chain,
delay, realized); `fast-settle-report.json` in the report directory holds the
totals when the context is released.

## Tests

- `fast_settle` (CPU): delay rule, epoch, page-state plan, refusals, waves with
  the thread, block, shared-memory and register limits.
- `fast_impl_choice` (CPU): profile refusals and the settle/helper choice.
- `fast_impl_plugin` (CPU, CUDA builds): the choice through the plugin and the
  manifest fields.
- `ptx_settle_transform` (CPU): the emitted sequence, prologue and exits.
- `settle_live` (GPU, labels tier-fast and gpu): plain kernels run natively
  and after the pass against a hand-built control region; per layout it
  checks the output against native, pages, chain and delay against the
  analytic value, the request-accounting counters, that apply adds the delay
  and that zero-injected and accumulate add nothing; waves with the shared
  memory, register and busy-block limits (`waves_smem`, `waves_regs`,
  `waves_idle`) and the overlap case.

## Measured (RTX PRO 6000, a3 profile)

Records: `fastpath/r1-rb-6608452-micro-a3.json`, `-micro-a3-accumulate.json`,
`-kernel-a3.json`, `-kernel-a3-lat20ms.json`, `-model-a3.json`; rows in
`fastpath.md`. Baselines (B0, helper path, same GPU, same day) are the i0
and k0 records.

Kernel tier (one fused_moe launch shape, Qwen3-30B expert weights; the bench
starts each launch behind a GPU sleep, so host launch work is outside the
measured interval):

| case | native ms | settle zero ms | dilation | B0 dilation | nominal - zero ms | modeled delay ms |
|---|---:|---:|---:|---:|---:|---:|
| M2-w13 | 0.0532 | 0.0614 | 1.15 | 643 | 0.0737 | 0.0737 |
| M2-w2 | 0.0327 | 0.0492 | 1.50 | 364 | 0.0410 | 0.0400 |
| M32-w13 | 0.4731 | 0.5018 | 1.06 | 226 | 0.5202 | 0.5207 |
| M32-w2 | 0.2396 | 0.2632 | 1.10 | 198 | 0.2611 | 0.2604 |
| M256-w13 | 0.7900 | 0.8131 | 1.03 | 184 | 0.5883 | 0.5898 |
| M256-w2 | 0.3758 | 0.4321 | 1.15 | 155 | 0.2949 | 0.2949 |

Every launch's output equals native bitwise; pages counted equal the
distinct pages of the routing exactly. Accumulate mode runs as fast as zero
mode (within 0.002 ms). With the read latency raised to 20 ms the nominal run
adds 40.0 ms (M2-w13, M2-w2), 120.0 ms (M32-w13) and 160.0 ms (M32-w2), each
equal to the recorded delay within 0.01 %.

Micro tier (access-cost bench, a3): zero-wait K1 0.166 ms (B0 9.984), K2
0.183 (40.844), K3 0.157 (4.207), K4 0.166 (7.862), K5 0.183 (40.418), K6
0.157 (1.495). This bench's timing interval contains the host launch path
(the start event is recorded before the launch call): K3 and K6 make no
in-range access and still take 0.157 ms against 0.017 ms native, while the
same kernel shape without bpftime and the gate (settle_live case "wide",
4,096 warps, one first touch each) takes 0.024-0.026 ms against
0.004-0.005 ms native. nominal - zero: K1 +0.081 ms for a modeled 0.080 ms
(4 first touches per warp x 20 us), K2 +0.050 ms for 0.049 ms (16,384 pages
x 3 ns).

Model tier (Qwen3-30B, 2 input + 2 output tokens, experts of all 48 layers,
3 repeats): generation 0.6392 s with zero wait against 0.0885 s native
(7.22x; B0 2.9459 s, 32.6x); tokens equal native in every cell. Per request
192 fused_moe launches settle 9,105,408 ns of modeled delay at 20 us read
latency (768,000,000 ns at 2 ms). The instrumented process is host-bound:
an nsys trace of one zero-wait cell shows 19.3 ms of kernel time in the
0.676 s generation window, 1,750 kernels, 0.653 s of GPU idle time between
kernels. So the delay the GPU waits overlaps host time and nominal - zero
does not show it (-2.5 ms at 20 us; +179 ms for a modeled 768 ms at 2 ms,
where the GPU did wait 768.0 ms). The modeled time of a request is native
generation + critical_wait_ns: 0.0976 s at 20 us, 0.8565 s at 2 ms.