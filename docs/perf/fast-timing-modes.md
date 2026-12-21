# FAST path timing modes and options

This page describes how the FAST path charges the modeled HBF read time of a
kernel launch, which modes and options exist, and how to select each. The page-state mechanism they share (the inline
first-touch claim, the settle area, request accounting) is in
[fast-settle.md](fast-settle.md).

## Summary

| what | default | other choices | selected with |
|---|---|---|---|
| where a page read is charged | computed stall, with [automatic detection of serialized reads](#serialized-page-reads) | consume-point wait; settle rule | `HBFSIM_FAST_CONSUME` |
| read latency of a page | fixed: the profile's `read_latency_ns` | model provider (per-page classes, schedule, temperature, API) | `HBFSIM_FAST_LATENCY_PROVIDER`, `HBFSIM_FAST_LATENCY_CONFIG`, pool key `read_latency_provider` |
| pages re-read from DRAM in one launch | not counted (each page charged once per launch) | measured per (kernel, grid) | `HBFSIM_FAST_REFETCH=measure` + `HBFSIM_FAST_REFETCH_TABLE` |
| L2 eviction priority of HBF loads | unchanged (nothing emitted) | `normal`, `first`, `last` | `HBFSIM_HBF_L2_PRIORITY`, profile key `hbf_l2_priority` |
| safety cap of the settle wait | none | a cap in ns | `HBFSIM_FAST_WAIT_CAP_NS` |
| pool bandwidth by request size | the pool's bandwidth at every size | a table of request size to bandwidth | pool key `bandwidth_by_request_bytes` |
| implementation | settle modules (the rows above) | the per-access helper, the comparison baseline | `HBFSIM_FAST_IMPL=per-access` (same as `helper`) |

All of these apply to FAST settle modules (`HBFSIM_FAST_IMPL` unset or
`settle`). The PTX pass reads the switches when it rewrites a module and
records them in the pass manifest (`pass-manifests.jsonl`): `fast_wait`
(`slack` or `consume`), `l2_priority`, `l2_priority_loads`,
`l2_priority_copies`, `l2_priority_copy_note`, `fast_refetch`.

For [file-backed capacity ranges](../reference/capacity-fast.md), set
`HBFSIM_CAPACITY=1` before rewriting PTX and check the mapping restrictions.
[Hybrid](../reference/hybrid.md) uses the per-access helper for its FAST
requests. The settle options below do not control Hybrid.

## Where a page read is charged (`HBFSIM_FAST_CONSUME`)

For ordinary loads and `cp.async` groups, the following rules apply.
Leave both `HBFSIM_FAST_CONSUME` and `HBFSIM_FAST_SERIAL_KERNEL` unset to
allow the [serial rule](#serialized-page-reads) for single-warp chains such
as C1. Explicit `slack` disables that selection.

| value | name | what the kernel does | modeled kernel time |
|---|---|---|---|
| unset, empty, `slack` | computed stall (default) | at each point where loaded data is first needed it computes how long the thread would have waited and adds it to a per-thread stall register; it never waits | max(T_kernel + S, T_transfer), applied after the kernel |
| `1`, `wait` | consume-point wait | waits on `%globaltimer` at the point where the data is first needed (the `cp.async.wait_group` that completes a copy, or the first reader of an ordinary load) | the kernel's own run, which contains the waits |
| `0`, `settle` | settle rule | nothing beyond the claim | max(T_kernel + K, T_transfer), applied after the kernel |

The delay the settle step applies after the kernel is therefore

    delay = max(L, T_transfer - T_elapsed)

where

- L is the launch's latency term: computed stall: the per-wave sum of the
  largest thread stall; settle rule: the per-wave sum of the largest warp
  sum of first-touch latencies (each page the warp claims adds that page's
  service time; with the fixed provider this is K x page service, K the
  longest warp chain of first touches).
- T_transfer is the transfer time of the launch's pages: max(ceil(P /
  stacks) x per-stack page transfer, P x link page transfer + link round
  trip). Per-page transfers are kept in picoseconds and rounded up once per
  launch (a3, 4 KiB at 1.536 TB/s: 2.667 ns per page, not 3 ns).
  For [interleaved stacks](../reference/placements.md), the largest page
  count on any stack replaces `ceil(P / stacks)`. The per-stack rate excludes
  the bandwidth reserved for HBM traffic.
- T_elapsed is the kernel's own run, from the entry of the first warp of
  block 0 to the settle step at the end of the launch.

The transfer is not added on top of the native kernel: the native kernel
already reads the same bytes from GPU memory, so its run time is part of the
transfer time (the additive rule `native + max(K x service, P x transfer)`
counted the transfer twice on bandwidth-bound launches). The latency term is
added because it is time the kernel would have waited.

Waves: blocks run in waves of `resident` blocks (the SM count times the
blocks per SM allowed by the thread, block, shared-memory and register
limits of the native kernel). The latency term sums, per wave, the largest
latency of the warps that claimed a page in that wave. A wave whose warps
find every page already fetched by an earlier wave of the same launch adds
nothing. The entry call computes each block's wave (linear block index /
resident); a grid that fits in one wave takes the largest warp latency
directly. Every wave keeps its own value: the first 32 in the launch slot,
later ones in a run of a 65,536-entry ring in the settle area that the
launch's first late writer reserves and the settle step clears. A launch
with more than 65,568 waves shares the run's last entry among the waves
beyond it (counted in the area's `wave_arena_shared`).

### Issue and consumption (both consume variants)

A GPU load or asynchronous copy is issued and the warp continues; it stops
only when a later instruction needs the data. Both consume variants charge
at the point of use:

- `cp.async` (the 16-byte form Triton emits for pipelined loads): the claim
  folds the page's ready time into the need of the open commit group;
  `cp.async.commit_group` shifts the per-group needs;
  `cp.async.wait_group N` is the point of use for every group it completes,
  `cp.async.wait_all` for all of them.
- Ordinary loads: the first later instruction that names one of the load's
  destination registers, or the next label, branch, barrier, call or return.
- Before a thread returns, everything still outstanding is charged.
- Wait targets and computed stalls are 64-bit nanoseconds: a 5 s page read
  adds 5 s in both variants (GPU test `long`); with 32-bit values it
  stopped at 4.295 s.
- A page's ready time is max(claim time + the page's service time from the
  read-latency table, end of its transfer on the pool queue). The consume-point
  wait keeps the pool queue in picoseconds after a queue origin set by its
  first launch; the computed stall takes the bandwidth term from the
  launch's page count (above).

So a warp that is stalled on its first page issues its later loads later,
and the other warps fill the gap: the consume-point wait reproduces this
chain physically, the computed stall computes it per thread.

The generic consume pass falls back to plain settle for modules with
`mbarrier` completion, bulk copies or predicated commit/wait instructions.
It records `"fast_wait_reason": "async_copy_completion_without_wait_group"`.
A separate [tiled TMA read pass](../reference/tma.md) handles one supported
global-to-shared tile per CTA with fixed latency. It releases the consumer
only after native `mbarrier` completion and the modeled deadline.

Linked pools use computed stall or settle. Consume-point wait traps at
kernel entry on these pools. For a [shared HBF pool](shared-hbf-pool.md),
clients reserve one demand link across processes or hosts. Each keeps its
own HBM cache. Explicit prefetch does not reserve this shared link.

### Ordinary loads and dependent chains

In a pointer chase, each address depends on the preceding load. Work done
before issuing a load can lengthen every step. The pass handles ordinary
loads without L2 priority splitting as follows.

- It issues the load first, allowing page bookkeeping to overlap the load.
- A single `atom.max` compares the launch epoch with the page state. It
  claims an untouched page or an older epoch and leaves the current epoch
  and the out-of-range marker (0xffffffff) unchanged. A later epoch, from
  a concurrent launch or a wrapped counter, takes the exchange path used
  for copies. Loading the latency-table entry before the atomic avoids
  stalling that lookup behind the claim.
- Both consume variants read `%globaltimer` just before the load. Its
  modeled ready time is the issue time plus page service time. The device
  load and overlapping bookkeeping count toward that interval.
- A branch that depends on the loaded registers precedes the computed
  stall's clock read at first use. This makes the clock reflect the time
  when the value actually arrives. The pass also accounts for a
  `cp.async.wait_group` after that instruction completes.
- On sm_80 and later the pass saves the issuing lanes before they
  diverge during page lookup. A predicated load includes only the lanes
  that execute it. They share the latest ready time before the first use.
  A lane that skips the load retains any pending earlier deadline.
- In wait mode, a sole first touch reserves its transfer directly.
  Multiple first touches reserve one contiguous interval and each take
  their own slot. A transfer ending after page service rounds up to the
  next nanosecond. Both paths keep the same shared bandwidth queue.
- When one group contains the entire launch, its leader writes the
  reductions directly after a warp barrier. Partial returns and larger
  grids retain the atomic arrival count.

A step then takes approximately max(L, the instrumented step). The CUDA
event interval also includes launch overhead and instructions between
a use and the next issue stamp. These costs matter most at sub-microsecond
tier latencies.

### Serialized page reads

With both `HBFSIM_FAST_CONSUME` and `HBFSIM_FAST_SERIAL_KERNEL` unset,
the pass checks for a straight-line integer load loop. Each address must
depend on the preceding load, including the loop backedge. For eligible
direct driver launches on the legacy stream, a marker precedes the grid.
The device checks that a single converged warp executed the chain, all
lanes issued the same address at each step, and each step read a fresh
registered page. Other load paths keep their computed stall. Explicit
`slack`, `wait` and `settle` bypass automatic selection.

The pass manifest sets `fast_auto_serial` for a candidate. The runtime
counter `serial_launches` reports how often the checks succeeded. Automatic
selection estimates kernel completion time. Use `wait` to enforce each
consumer deadline or `slack` for workloads with separate compute phases.

An application can declare a memory-bound kernel whose page reads form one
dependent chain. Set the following before starting the application and keep the settings fixed for the process lifetime.

```sh
export HBFSIM_FAST_IMPL=settle
export HBFSIM_FAST_CONSUME=settle
export HBFSIM_FAST_SERIAL_KERNEL=my_pointer_chase
```

Use the exact PTX entry name. Submit the kernel with `cuLaunchKernel` on
the legacy default stream, in one block with at most 32 threads along x.
Use an isolated stream of work, with one first touch per dependent read
and no independent compute phase. A single warp alone does not establish
a dependency chain. The caller is responsible for that property.

A stream marker starts the service interval at submission. Fast charges
the larger of the serialized first-touch latency and the page transfer
time. Dispatch and instrumentation occupy part of this interval. The last
warp waits for the remainder, if any. This models completion time. For a
wait at each consumer, choose `HBFSIM_FAST_CONSUME=wait` instead.

The driver rejects an unsupported stream or launch shape for the selected
entry. The device uses the ordinary settle rule if the marker is not
adjacent or the first-touch count differs from the chain length. The
serial rule excludes re-fetch, cache, interleaved and linked profiles.
Check `serial_launches` in `fast-settle-report.json` to count launches
that actually used the rule. Leave `HBFSIM_FAST_SERIAL_KERNEL` unset for
ordinary workloads.

## Read latency of a page (latency provider)

The thread that claims a page looks the page's service time up in a table
the host keeps in the settle area (`include/hbfsim/fast_latency.hpp`); all
three modes use it (the consume variants for the page's ready time, the
settle rule for the warp sums). `fixed` (default) has one class whose entry
is the pool's page service with the profile's `read_latency_ns`; `model`
has up to 256 classes (page index in the page-state hull >> class_shift,
masked) with sources `static`, `schedule`, `thermal` and `api`
(`hbfsim_fast_latency_publish`). Tables are double-buffered and switched
between launches; a launch uses the table it saw at entry. Details and the
configuration format: [fast-settle.md](fast-settle.md), section
"Read-latency provider".

## Re-fetch option (`HBFSIM_FAST_REFETCH=measure`)

By default each page contributes once per launch. A kernel can read a row
again after eviction from L2. Enable this option to account for those repeated reads.

1. The PTX pass records the block (linear index + 1) that claims each page
   in a page-owner array, and a warp that finds a page already claimed in
   this launch by another block marks the launch.
2. For a marked launch the settle step charges max(P, ceil((DRAM read bytes
   - non-weight bytes) / page bytes)) pages in the transfer term, the bytes
   looked up by (entry name, grid) in a table loaded from
   `HBFSIM_FAST_REFETCH_TABLE`. A launch whose every page was read by one
   block keeps P without a lookup.
3. A marked launch whose signature is not in the table keeps P; the
   signature (FNV-1a hash of the entry name, grid) is listed in
   `fast-settle-report.json` (`refetch_missing`) and printed at exit.

Set the re-fetch option before rewriting PTX and keep it fixed for the run.
A context retains the owner array while rewritten modules can still use it.
Start a fresh context and rebuild the module when changing the option.

The table is measured offline, from an Nsight Compute run of the native
application with the L2 flushed before each launch:

    ncu --cache-control all --print-kernel-base mangled \
        --metrics dram__bytes_op_read.sum --csv --page raw <application> > native.csv
    python3 scripts/refetch_table.py native.csv -o refetch-table.json \
        --non-weight fused_moe_kernel=<bytes of activations and indices>
    export HBFSIM_FAST_REFETCH=measure HBFSIM_FAST_REFETCH_TABLE=$PWD/refetch-table.json

In-process measurement (CUPTI range profiler) is not implemented. Without
`--non-weight` the table's bytes are an upper bound of the weight bytes.

## L2 eviction priority (`HBFSIM_HBF_L2_PRIORITY`)

A page fetched from HBF is costly to fetch again after the L2 evicts it,
far more than an HBM line, so a user can ask the L2 to keep HBF data
longer, shorter, or at the normal priority. Values: `unchanged` (default:
nothing emitted), `normal`, `first`, `last`; the environment variable
overrides the profile key `hbf_l2_priority`; any other value is refused
(`l2_priority_reason` in the manifest) and treated as `unchanged`.

The pass creates one policy per entry kernel
(`createpolicy.fractional.L2::evict_<priority>.b64 policy, 1.0`) and splits
every `ld.global` the settle log covers into two predicated forms: with
`.L2::cache_hint` and the policy when the load's page is registered (an HBF
page), unchanged otherwise. `ld.volatile` has no cache-hint form and is
left as it is.

Limit: `cp.async` with `.L2::cache_hint` is an illegal instruction on
sm_12x GPUs (measured on an RTX PRO 6000 Blackwell, sm_120a: the first
launch of the rewritten fused_moe kernel faults; a minimal kernel
reproduces it with and without the src-size operand). Whether copies are
hinted is decided from the GPU the module will run on, not from the
module's `.target`: a module whose PTX names an older target is
JIT-compiled for the card in the machine. When a priority is requested the
pass asks the CUDA driver for the compute capability of the visible devices
(an sm_12x device among them decides; `HBFSIM_DEVICE_CC=major.minor`
overrides) and records it as `l2_priority_device_cc`. On an sm_12x device,
or when no device is visible, copies are not hinted and the manifest says
why (`"l2_priority_copy_note": "not_emitted_sm_12x_cache_hint_fault"` or
`"not_emitted_device_unknown"`); Triton's pipelined loads are
`cp.async`, so on these GPUs the option affects only ordinary loads.
Copies are hinted on other devices (not tested on hardware). GPU test
`ptx_l2_priority_device` checks the rule on the machine's card.

## Pool bandwidth by request size (pool key `bandwidth_by_request_bytes`)

A pool can specify bandwidth by the number of bytes one warp instruction reads
from a 128-byte line. For example, the following table gives an illustrative 16 GB/s
for a 16-byte request and 64 GB/s for a 128-byte request.

    "bandwidth_by_request_bytes": [
      {"bytes": 16, "bandwidth_bytes_per_s": 16000000000},
      {"bytes": 128, "bandwidth_bytes_per_s": 64000000000}
    ]

Up to 8 points, sizes increasing. When the profile named by
`HBFSIM_FAST_PROFILE` has the key, the PTX pass adds to each claim the
request size. The pass uses `match.any` to group active lanes by 128-byte
line. For fixed-width loads it multiplies the lane count by the width.
For `cp.async` with a register source size, it sums the valid bytes across
the group. A zero-filled tail adds no global bytes. The launch slot keeps
the smallest size among the claims. The manifest records
`"request_bytes": true`. The settle
step then takes the per-page stack transfer of the largest point at or
below that size (the first point below the first) instead of the one from
the pool's `bandwidth_bytes_per_s`; the link term is unchanged. HBF
profiles leave the key unset: their modules emit nothing new and the
bandwidth term is as before.

## Safety cap of the settle wait (`HBFSIM_FAST_WAIT_CAP_NS`)

The settle wait lasts the modeled delay, however long; it ends early only
on shutdown or a fault (polled every 10 ms) or at a cap the run sets. A cap
hit counts in `timeouts` of `fast-settle-report.json`, and the run prints
how many waits ended before their modeled delay (realized_ns < delay_ns).
The request timeout and the optional settle cap are independent.

## The per-access path (`HBFSIM_FAST_IMPL=per-access`)

`HBFSIM_FAST_IMPL=per-access`
(the older name `helper` selects the same path) makes the PTX pass insert a
call to the device helper `__hbfsim_resolve` before every load of a
rewritten kernel. The helper checks the run's control state, finds the
load's registered range, applies the per-launch page filter, reserves the
page's service on the pool, and the warp waits in the kernel at the load
until the modeled completion, not at the point where the data is first
used. The modeled time of a run is the instrumented run's own wall time, so
the added HBF time is a nominal run minus a zero-wait run. The pass
manifest records `"fast_impl": "helper"`, `"fast_impl_reason": "requested"`.
It is also the path for the profiles settle mode refuses (no
architecture pool, no per-launch page filter, several pools; see
[fast-settle.md](fast-settle.md)). Cached settle modules [check the HBM cache on each claim](fast-settle.md#pools-behind-the-hbm-cache).
