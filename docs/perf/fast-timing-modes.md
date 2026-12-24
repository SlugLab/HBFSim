# FAST path timing modes and options

This page describes how the FAST path charges the modeled HBF read time of a
kernel launch, which modes and options exist, and how to select each. The page-state mechanism they share (the inline
first-touch claim, the settle area, request accounting) is in
[fast-settle.md](fast-settle.md).

## Summary

| what | default | other choices | selected with |
|---|---|---|---|
| where a page read is charged | [wait in the kernel](#the-in-kernel-wait-default) until the page is ready; the computed stall where that wait does not reach | computed stall everywhere; consume-point wait; settle rule | `HBFSIM_FAST_CONSUME` |
| wait for the flash bank of a page | on for HBF pools, off for the HBF pool over a link | off; bank and bus queues of the geometry | `HBFSIM_FAST_BANKS=0`; `HBFSIM_FAST_FLASH=1` |
| read latency of a page | fixed: the profile's `read_latency_ns` | model provider (per-page classes, schedule, temperature, API) | `HBFSIM_FAST_LATENCY_PROVIDER`, `HBFSIM_FAST_LATENCY_CONFIG`, pool key `read_latency_provider` |
| pages re-read from DRAM in one launch | not counted (each page charged once per launch) | measured per (kernel, grid) | `HBFSIM_FAST_REFETCH=measure` + `HBFSIM_FAST_REFETCH_TABLE` |
| L2 eviction priority of HBF loads | unchanged (nothing emitted) | `normal`, `first`, `last` | `HBFSIM_HBF_L2_PRIORITY`, profile key `hbf_l2_priority` |
| safety cap of the settle wait | none | a cap in ns | `HBFSIM_FAST_WAIT_CAP_NS` |
| pool bandwidth by request size | the pool's bandwidth at every size | a table of request size to bandwidth | pool key `bandwidth_by_request_bytes` |
| implementation | settle modules (the rows above) | the per-access helper, the comparison baseline | `HBFSIM_FAST_IMPL=per-access` (same as `helper`) |

All of these apply to FAST settle modules (`HBFSIM_FAST_IMPL` unset or
`settle`). The PTX pass reads the switches when it rewrites a module and
records them in the pass manifest (`pass-manifests.jsonl`): `fast_wait`
(`wait`, `slack` or `consume`), `fast_wait_reason`, `fast_access_count`, `l2_priority`, `l2_priority_loads`,
`l2_priority_copies`, `l2_priority_copy_note`, `fast_refetch`.

For [file-backed capacity ranges](../reference/capacity-fast.md), set
`HBFSIM_CAPACITY=1` before rewriting PTX and check the mapping restrictions.
[Hybrid](../reference/hybrid.md) uses the per-access helper for its FAST
requests. The settle options below do not control Hybrid.

## Where a page read is charged (`HBFSIM_FAST_CONSUME`)

For ordinary loads and `cp.async` groups, the following rules apply.

| value | name | what the kernel does | modeled kernel time |
|---|---|---|---|
| unset, empty | in-kernel wait (default) | waits where the data is first needed until the page's ready time, which the page state holds for all warps, on every kind of pool; [the cases it does not cover](#the-in-kernel-wait-default) get the computed stall | the kernel's own run, which contains the waits |
| `1`, `wait` | in-kernel wait | the same; what it does not cover gets the consume-point wait | the kernel's own run |
| `slack` | computed stall | at each point where loaded data is first needed it computes how long the thread would have waited and adds it to a per-thread stall register; it never waits | max(T_kernel + S, T_transfer), applied after the kernel |
| - | consume-point wait (older) | waits on `%globaltimer` at the point where the data is first needed (the `cp.async.wait_group` that completes a copy, or the first reader of an ordinary load) | the kernel's own run, which contains the waits |
| `0`, `settle` | settle rule | nothing beyond the claim | max(T_kernel + K, T_transfer), applied after the kernel |

### The in-kernel wait (default)

Every page has an 8-byte state: the epoch of the last launch that read it and
the time at which its data is there. The first warp that reads a page in a
launch puts the page into the pool's queue and writes into the state

    ready = end of the page's transfer slot + read latency + link round trip

This is the [pipelining rule](../reference/arch-pools.md) of every pool: pages
are sensed side by side and their transfers follow each other. Every warp that
reads the page while it is on its way, the first one or a later one, waits
until that time where it first needs the data: at the `cp.async.wait_group`
that completes the copy, or at the first reader of an ordinary load. Nothing is
added after the kernel. A launch whose pages arrive before they are needed
takes its native time. Overlap with computation, chains of dependent reads,
blocks that wait for each other at a `bar.sync` and a saturated pool need no
rule of their own: the kernel runs through them.

The modeled time of a kernel is `native + (nominal - zero-injected)`. A
zero-injected run does the bookkeeping and never waits. It takes no turns in the
queues either: it runs ahead of the modeled pool, and a queue that kept its
turns would delay a later run that does wait. Behind an ordinary load it also
leaves out what a run with waits does while the page is on its way (finding the
page's turn and its ready time), since that time is not added to the kernel.

What a claim does depends on the pool:

| pool | queue | what a claim adds |
|---|---|---|
| one stack, or a capacity range on several | one queue for the pool | - |
| behind a link | the same queue, at the rate of the slower of the stacks and the link | the round trip is part of the read latency |
| several stacks | one queue per stack | reads the page's directory word, which names its stack |
| behind the HBM cache | as above, for the pages the cache does not hold | the directory word says whether the page is resident (ready at once), in flight (ready when its fill ends) or missing (read and installed) |
| HBF, [bank queues](../reference/flash-geometry.md#bank-queues) (on by default) | the queue of the page's bank, too | one more pair of atomics beside the pool's; `HBFSIM_FAST_BANKS=0` leaves it out |
| flash effects ([flash-geometry.md](../reference/flash-geometry.md)) | the queues of the page's bank and channel, too | the page's own read time and program windows |
| `l2_cached: false` | one queue for the pool, in bytes | every load is a request of its own, also for bytes the launch has read before |

One stack or eight at the same total bandwidth, and a cold HBM cache with an
equally fast link in front, take the same time (GPU test `wait_pools_live`).
Prefetches take their turns in the same queues as the claims, so the two
compete for the bandwidth. The link of an [HBF pool that several clients
share](shared-hbf-pool.md) is settled among them once per launch.

The GPU test `wait_bank_floor_live` issues two asynchronous copies in one
commit group. It starts the pool and stack queues at known times, then reads
the queue tails and both page deadlines back from the GPU. This checks that
each HBF page uses one transfer even if its bank is busy or the warp took a
turn early. The two pages can share a stack, use different stacks, or have
one page in HBM. Run `ctest -R ^wait_bank_floor_live$ -V` in a CUDA build
for SM 80 or newer.

How it is built (`src/ptxpass_hbf/wait_emit.cpp`, `wait_pages_emit.cpp`):

- A copy site compares the page with the page it read last. Only a commit
  group with a new page issues atomics: one `atom.max` per page finds out
  whether this launch has read it before.
- A queue is kept in up to 32 words, each with an equal share of the bandwidth,
  which the warps of a grid use in turn. A single word would be the hottest
  address of the kernel. A slow pool uses fewer words, so that a word's turn
  stays below 128 ns; a 48 GB/s link uses one. On a pool with one queue the
  warp takes one turn for all new pages of a group, and the turn of its first
  group with the first copy, before the atomics return, because the native
  kernel issues the first copies of a block within 0.1 us and the pages of a
  block are therefore close together in the queue.
- The loads of an unrolled loop over an array move together, up to the first of
  them, and are tested as one: four or more loads from one register at a constant
  step reach at most two pages. ptxas issues such loads together in the native
  kernel, and a page test between them would allow only one in flight. Behind a
  new page the warp fetches what this pass and the next one read of it into the L2
  cache, because the native loop has those loads in flight, too, and their data
  comes with the page.
- Pools with a directory or flash effects need more round trips to memory. The
  sites of a group make them side by side. Behind the first one, the warp is
  blocked where it natively would go on, in a run with waits as in one
  without, so its deadlines move by that time. Otherwise the bookkeeping would
  hide part of the wait.
- Behind the copies of a pool with one queue nothing moves: the native latency of the
  copies is taken to hide the claims. Where the claims take longer, `native + (nominal -
  zero-injected)` comes out too short by up to that time in a step that waits.
  `HBFSIM_FAST_COPY_CLAIMS=exposed` moves the group's deadline by all of it, which
  gives too long a time by up to the native latency of the copies. The two bracket the
  modeled time.
- The host writes what the kernel has to know about the run into constant
  memory (`__hbfsim_wait_view`, `fast_settle::WaitView`) when it publishes the
  run's control block. The rewritten kernel calls no function and loads
  nothing at its entry.
- The register count stays within the bound that keeps the native number of
  blocks resident on an SM. The code for new pages needs up to 32 registers of
  its own. If the kernel leaves it fewer, ptxas keeps the kernel's values in local
  memory all the time, and the inner loops read them back in every pass, whether
  pages are claimed or not. Three things prevent it: every block carries `.pragma "frequency"`, by
  loop depth, and 1 for the code behind a new page (PTX ISA 9.0, driver 580 or
  later; `HBFSIM_FAST_BLOCK_FREQUENCY=0` leaves it out); kernels built for a cached
  pool or for several stacks take the registers of one more resident block if they
  are that tight; and these keep eight of the kernel's registers in local memory
  while a warp claims new pages.

What it does not cover gets the computed stall, or the consume-point wait if
`wait` was asked for. `fast_wait_reason` in the manifest says why:

| `fast_wait_reason` | case |
|---|---|
| `async_copy_completion_without_wait_group` | copies that complete through an `mbarrier`, bulk copies, predicated commits or waits; the settle rule applies |
| `wait_too_many_copies_in_a_group` | more than 24 copies in one commit group |
| `wait_random_cache` | an HBM cache with random replacement |
| `wait_uncached_pool` | `l2_cached: false` together with several stacks, an HBM cache or flash effects |
| `wait_refetch`, `wait_request_bytes`, `wait_l2_priority` | one of these options is on; the request size is covered with `l2_cached: false` |

The kernel is built for one page size, that of the pool in
`HBFSIM_FAST_PROFILE` (4 KiB without a profile), and for the claims this pool
needs. Kernels built with a pool behind the HBM cache (`a1`, `a5-hbf-pool`) have
the claims of every placement, so one build serves sessions of all five. A kernel
traps at its first launch in a run with another page size, with a pool
whose claims it lacks, or without a settle area.

Counters. A launch leaves no launch record. `pages` in
`fast-settle-report.json` and `fast_requests` of `hbfsim_get_stats` include the
pages these kernels claim (`wait_pages`); `arch-pool-report.json` includes their
cache hits, misses and evictions. The critical wait of a launch is the
largest sum of waits of any warp slot of the GPU. Counting the accesses costs an
instruction or two per load, so the pass leaves it out unless
`HBFSIM_FAST_ACCESS_COUNT=1`; `adapters/vllm/run_timing.sh` sets it for
`--request-accounting`.

#### Ordinary loads: together or each on its own

A basic block can have several ordinary loads on their way. Each is waited for at
the first use of its own value. The first use of one claims the pages of all pending
loads with one turn in the queue, because other warps may be waiting for the ready
times. It then sleeps for its own load only. The deadlines of the others stay in the
registers that held their page numbers. Before a forward branch or its label the open
loads are claimed, and their latest deadline goes on in one register to the first use
on either path. A loop, call, barrier, fence, wait for copies or return waits for
everything. Copies are not affected: every commit group has a deadline of its own.

`HBFSIM_FAST_LOAD_WAIT=together` gives the pending loads one deadline, the latest of
their pages'. The first instruction that names any of their registers waits for it, and
so does a label, branch, call, barrier, fence, `cp.async.wait_group` or return. If load
A is ready early and used first while load B is still being read, the use of A waits
for B. A load behind a branch starts only after the loads before the branch have
arrived. The rule costs one wait per block, and it never lets a value through early,
but it hides overlap that hardware has: cuVS CAGRA reads up to eight vector rows
between branches.

The two rules differ in a kernel only if a use has a pending load that it does not
name, or a forward branch finds one. The pass writes every other kernel exactly as
under `together`.

The manifest names the rule in `fast_load_wait` (`each` or `together`). Compared with
`together`, a changed kernel with forward branches has one 32-bit register more in the
PTX. ptxas can allocate more registers for it. The GPU tests `wait_live` and
`wait_live_together` read two pages with different latencies and check when each value
reaches its user under either rule.

### The computed stall and the settle rule

The delay the settle step applies after the kernel is

    delay = max(L, T_transfer - T_elapsed)

where

- L is the launch's latency term: computed stall: the per-wave sum of the
  largest thread stall; settle rule: the per-wave sum of the largest warp
  sum of first-touch latencies (each page the warp claims adds that page's
  service time; with the fixed provider this is K x page service, K the
  longest warp chain of first touches).
- T_transfer is the time until the last of the launch's pages arrives, if the
  launch asks for them all at its start: read latency + max(ceil(P / stacks) x
  per-stack page transfer, P x link page transfer) + link round trip. Per-page transfers are kept in picoseconds and rounded up once per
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

### Issue and consumption (computed stall and consume-point wait)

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
chain physically, the computed stall computes it per thread. Both charge a
page to the warp that claims it. A warp that reads the page while it is on its
way does not wait for it, and the computed stall does not carry the longest
stall of a block over a `bar.sync`. The in-kernel wait does both.

The generic consume pass falls back to plain settle for modules with
`mbarrier` completion, bulk copies or predicated commit/wait instructions.
It records `"fast_wait_reason": "async_copy_completion_without_wait_group"`.
A separate [tiled TMA read pass](../reference/tma.md) handles one supported
global-to-shared tile per CTA with fixed latency. It releases the consumer
only after native `mbarrier` completion and the modeled deadline.

The older consume-point wait traps at kernel entry on a pool behind a link. On a
[shared HBF pool](shared-hbf-pool.md), clients reserve one demand link across
processes or hosts. Each keeps its own HBM cache. Explicit prefetch does not
reserve this shared link.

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

The in-kernel wait runs through a chain of dependent loads like through any
other kernel. This section is about kernels that it does not cover and that
get the computed stall. With both `HBFSIM_FAST_CONSUME` and
`HBFSIM_FAST_SERIAL_KERNEL` unset, the pass checks such a kernel for a
straight-line integer load loop. Each address must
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
