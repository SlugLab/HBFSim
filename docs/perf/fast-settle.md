# FAST settle mode

FAST settle is the default implementation of the FAST timing path for the
profiles it models. The kernel tracks first touches of pages in
HBF-registered ranges. By default a kernel
[waits where it first needs a page](fast-timing-modes.md#the-in-kernel-wait-default).
This page describes the page states all modes share and the settle step, which
applies the delay of the computed stall and the settle rule after the kernel
(`HBFSIM_FAST_CONSUME=slack` or `settle`, and the few cases the default does not
cover). The per-access helper (`__hbfsim_resolve` at every
load) remains selectable and is the fallback for everything else.

## Which implementation a run gets

The PTX pass rewrites a module before the run's context exists and sees
neither the profile nor the timing model, so it chooses from the environment
(`include/hbfsim/fast_impl.hpp`):

    HBFSIM_FAST_IMPL=settle      settle, whatever the profile
    HBFSIM_FAST_IMPL=helper      the per-access helper (also: per-access)
    unset / empty / auto         settle if HBFSIM_FAST_PROFILE names a profile
                                 settle models; otherwise the helper

A profile settle models has architecture pools (one pool; any number of
stacks, with or without a link) and the per-launch page filter
(`charge_filter: per_launch_page`), with or without the HBM cache in front of
the pool: `configs/profiles/arch/a2`, `a3`, `a4-interleaved` (no cache) and `a1`, `a5-hbf-pool`, `a4-pcie`,
`a4-nvlink`, `nvme-*` (HBM cache; the pass builds the module with the cache
claim, manifest `"fast_cache": true`, section "Pools behind the HBM cache").
For the others the pass emits the helper and writes the reason into
the pass manifest (`pass-manifests.jsonl`, `"fast_impl": "helper"`,
`"fast_impl_reason"`):

| reason | profiles | why settle does not model it |
|---|---|---|
| `no_architecture_pools` | a0, the default flash profile | the legacy single FAST channel charges one request per warp page group, not per page and launch |
| `no_per_launch_page_filter` | pools with `charge_filter: none` | every access group is a request |
| `several_pools` | more than one pool | pages of one launch can have different service times (not implemented) |
| `no_fast_profile` | no `HBFSIM_FAST_PROFILE` | the launcher did not say which profile or timing model it runs (reference and hybrid timing need the helper) |
| `fast_profile_unreadable` | the named file does not load | |

The [placement launcher](../reference/placements.md) selects the profile
before the PTX pass runs. Check the pass manifest for the selected implementation.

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

Where a settle module charges a page read (at the point of use, computed or
waited, or by the settle rule after the kernel) is chosen with
`HBFSIM_FAST_CONSUME`; by default the kernel waits at the point of use until the
page is ready.
See [fast-timing-modes.md](fast-timing-modes.md). The rule and switches above
describe `HBFSIM_FAST_CONSUME=settle`.

## What the kernel does

The PTX pass (`src/ptxpass_hbf/transform.cpp`, `TransformRequest::fast_settle`)
changes an entry kernel that has global loads in three places:

- At the top, every thread calls `__hbfsim_settle_enter` once. One lane per
  converged group looks up the page-state view of the launch (first address
  and size of the page-state hull, the page-state array, the launch epoch
  from the launch's number, see [cuda-graphs.md](../reference/cuda-graphs.md))
  and shuffles it to the others.
- Before each `ld.global` and 16-byte `cp.async` it emits about 20 PTX
  instructions and no call: if the address lies in the hull and its page
  differs from the page this thread logged last, it loads the page's state
  word; a state that is neither this launch's epoch nor "outside every range"
  is a first touch in this launch, so the thread claims the page with
  `atom.exch`, looks the page's latency up in the launch's read-latency
  table (section "Read-latency provider") and adds the entry to its
  accumulator, one 64-bit register holding its chain (first touches, bits
  40-63) and the sum of their latencies (bits 0-39); if the exchange
  returned an older value, it also counts the page. Nothing waits. The original instruction is kept
  as it was (FAST ranges are never translated). An ordinary load (not a
  copy, not split for the L2 priority option) is issued before this
  sequence and claims with one `atom.max` of the launch epoch instead of the
  read and the exchange ([fast-timing-modes.md](fast-timing-modes.md),
  "Ordinary loads and dependent chains").
- Each load whose page is registered also adds one in-range access and its
  bytes to two per-thread registers (for request accounting and for the
  wave count).
- Before every `ret` / `exit` it calls `__hbfsim_settle_exit` with the
  thread's accumulator, pages, in-range accesses and bytes, the native
  kernel's register count (an immediate) and the area. One lane per
  converged group adds the group's pages and thread count to the launch's
  slot with one atomic, the number of its threads that read a registered
  page with a second, raises the launch's chain and its largest warp latency
  sum (the group's largest thread value), and, when request accounting is on,
  adds the group's in-range accesses and bytes; the group that completes the
  thread count settles the launch.

Stores are not instrumented in this mode (FAST weights are read-only).
Device functions (`.func`) keep the helper call for their loads.

## Delay rule

For a launch that touched P distinct registered pages, the settle step
applies after the kernel:

    delay = max(L, T_transfer - T_elapsed)
    L          = sum over waves of blocks of S_w
    T_transfer = read latency
                 + max(ceil(P / stacks) x per-stack page transfer,
                       linked pool: P x link page transfer)
                 + link round trip

with every time multiplied by the profile's `time_scale`, so the modeled
kernel time is max(T_kernel + L, T_transfer). S_w is the largest warp
latency sum among the warps of wave w that claimed a page: each thread adds,
for every page it finds untouched in this launch, that page's service time
from the read-latency table; a warp's sum is the largest of its threads'. A
page's service time is `arch::pool_service` of one page with the read
latency of the page's class (read latency + page transfer, plus the link's
round trip), the same per-page service time the helper path charges. The first
page of the launch pays the read latency and the others stream behind it, the
pipelining rule of every pool ([arch-pools.md](../reference/arch-pools.md)).
T_elapsed is the kernel's own run from the entry of the first warp of block
0 to the settle step: the native kernel already reads the bytes from GPU
memory, so the transfer replaces that part of its run instead of being added
on top of it. Per-page transfers are kept in picoseconds and rounded up once
per launch. The launch record keeps K (`chain`, below); the area totals keep
the sum of the launches' L (`latency_ns`). All three timing modes and their
options are described in [fast-timing-modes.md](fast-timing-modes.md).

In a pool of several stacks, `ceil(P / stacks)` is the page count of the
busiest stack, which the claims count. For example, logical pages 0 and 8 both use stack 0 in
an eight-stack profile. Their transfers take two page times at the
[bandwidth available to HBF](../reference/arch-pools.md).

K is counted as follows. A thread's sequence is the number of pages it found
untouched in this launch, in program order. A warp's is the longest of its
threads'. K is the longest warp sequence times the launch's waves,
ceil(busy blocks / (blocks per SM x SMs)): blocks of a later wave touch their
pages after the earlier wave has ended and wait again. K is a record; the
delay uses L, which sums the waves one by one: a wave whose warps found
every page already fetched by an earlier wave of the same launch adds
nothing (each block's wave = linear block index / resident blocks,
computed at kernel entry; a grid of one wave takes the largest warp sum).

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

- The latency term is added after the kernel's own work. On the device the
  waits would overlap the kernel's compute, so a launch's modeled time can
  exceed the in-kernel-wait model by at most that launch's native kernel
  time. The transfer term overlaps the kernel's own run (Delay rule).
- A thread that touches a page another warp claimed a moment earlier is not
  counted as waiting for it.
- K is the longest warp sequence times the waves, an upper bound of what one
  SM's sequence of blocks waits when busy blocks differ in length.
- Pages are counted on page-aligned frames of the address space starting at
  the lowest registered range. A range whose base is not page-aligned relative
  to that start (counted in `misaligned_ranges`) can move one page per range
  boundary between ranges.
- Two instrumented launches running at the same time share the page-state
  array; a page both touch can be counted in both (over-count, never under).
- Kernels that run from a CUDA graph count as launches of their own
  ([cuda-graphs.md](../reference/cuda-graphs.md)).

## Read-latency provider

`include/hbfsim/fast_latency.hpp` (device and host), configuration in
`include/hbfsim/fast_latency_config.hpp`. The page's latency is decided by the
thread that claims the page, at the time of the claim, from a table the host
keeps in the settle area; the kernel does not know where the numbers come
from.

Providers:

    fixed   one class; its entry is the pool's page service with the profile's
            read_latency_ns (for example 4, 10 or 20 us). Default.
    model   2^n classes (n <= 8), one read latency each, computed by the host
            from a source and republished while kernels run:
              static    a fixed per-class table
              schedule  steps of per-class tables, step i from i x period
                        after the context started timing (repeat or hold)
              thermal   every period the host reads a temperature (kelvin,
                        first number of temperature_file), takes the derating
                        level of the eq3 thermal observer's thresholds
                        (light_k, severe_k, shutdown_k -> level 0-3) and
                        multiplies every class latency by that level's
                        multiplier
              api       an initial table; any other model (MQSim per channel,
                        a thermal simulation) publishes later tables with
                        hbfsim_fast_latency_publish (include/hbfsim/api.h)

Page to class: class = (page index in the page-state hull >> class_shift) &
(classes - 1). class_shift 0 alternates classes page by page; class_shift s
gives runs of 2^s consecutive pages per class (for example the pages one
channel or die holds when the layout stripes pages over them).

Table layout (`fast_latency::Tables`, inside `fast_settle::Area`): a 64-bit
selector (bit 0 the active buffer, bits 8-15 classes - 1, bits 16-23
class_shift, bits 32-63 the update epoch), provider and source, two buffers
of 256 entries, and an update count. An entry is 1 << 40 | scaled service ns,
so one add updates a thread's chain and latency sum.

Update protocol (`fast_latency::Publisher`): the host writes the entries into
the buffer the current selector does not name, then the update count, then
the selector, each write on a private non-blocking stream and synchronised
before the next. A launch reads the selector once in
`__hbfsim_settle_enter` and uses that buffer for all its first touches, so a
launch never reads a half-written table and launches that start after a
publish use the new table. A launch still running two publishes later reads
the rewritten buffer for its remaining first touches, i.e. the latencies of
the time of those touches. The schedule and thermal sources run in a host
thread that wakes every period and publishes only when the table changed; a
selector of 0 (never published) makes a settle kernel trap.

Choosing the provider (first match wins):

    HBFSIM_FAST_LATENCY_PROVIDER=fixed        fixed, whatever else is set
    HBFSIM_FAST_LATENCY_CONFIG=<file.json>     the provider in that file
    profile pool key "read_latency_provider"   the provider in the profile
    otherwise                                  fixed
    (HBFSIM_FAST_LATENCY_PROVIDER=model fails unless one of the two gives a
    model table)

Examples:

    {"provider": "fixed"}
    {"provider": "model", "source": "static", "classes": 2, "class_shift": 0,
     "read_latency_ns": [5000, 20000]}
    {"provider": "model", "source": "schedule", "classes": 1, "period_ms": 1000,
     "steps": [[5000], [20000]], "repeat": true}
    {"provider": "model", "source": "thermal", "classes": 1, "period_ms": 1000,
     "read_latency_ns": [20000], "temperature_file": "/run/hbf-temp",
     "light_k": 358.15, "severe_k": 368.15, "shutdown_k": 378.15,
     "multiplier": [1, 1.5, 3, 10]}

An invalid configuration refuses the settle area (reason
`latency_provider_config`, the error printed once), so settle kernels trap
rather than run with an unintended latency. `fast-settle-report.json` records
`latency_provider`, `latency_classes`, `latency_class_shift`,
`latency_updates` and `latency_ns`.

Scope: the thermal source takes the temperature from a file; nothing in the
FAST path computes a temperature (the eq3 thermal observer runs in the MQSim
daemon path, `src/host_service/thermal_hook.cpp`). `fast_modeled_ns` stays
P x the pool's unscaled page service under the model provider.

## Pools behind the HBM cache

The daisy chain (`a1`) fills HBM through the HBM-side I/O. The HBF pool (`a5-hbf-pool`), legacy
off-package profiles (`a4-pcie`, `a4-nvlink`) and the NVMe calibration
profiles (`nvme-*`) fill HBM through a link. The linked profiles support computed stall and plain settle. Set `HBFSIM_FAST_PROFILE` before rewriting the module so
the pass can detect `hbm_cache` and enable the claim
(`TransformRequest::fast_cache`, manifest `"fast_cache": true`).

The first thread to claim a page in this launch reads the page's directory
word next to the page state ([arch-pools.md](../reference/arch-pools.md),
"Page directory"). A resident page whose fill is complete and whose CLOCK bit
is set needs nothing else: no call, no tag lookup, no write. Every other claim
calls `__hbfsim_settle_cache`, which runs `directory_claim` of
`include/hbfsim/fast_settle_cache.hpp`: it sets the CLOCK bit, reads the fill
time of a page in flight, or installs a miss without a lock. The cache
persists across launches in the same context, the per-access path uses the
same directory, and prefetches fill it.

An ordinary load is issued before its claim, as without a cache. The lanes
that issued it meet again after the claim. The time of the call is taken out
of the stall clock and of the kernel's own run, because it is the simulator's
time. The call uses no warp collective: lanes take different branches inside
it, so a mask captured before the call can include lanes that have already
left by the time a reduction runs. In an asynchronous copy, the threads that
lost the claim of the page call with `lookup` set and only read.

The thread accumulates the following amount for each outcome.

| outcome | added | counts as a request (P) |
|---|---|---|
| miss | the page's latency-table entry: pool page service = read latency + max(per-stack transfer, link transfer) + link round trip | yes |
| hit, fill completed | nothing (native HBM read) | no |
| hit, fill in flight | the time left until the fill completes | no |
| lookup, page not yet installed | the latency-table entry (the claimer is filling it) | no |

Only misses count in the launch's pages, so the transfer term of the delay
rule, `fast_requests` and `fast_modeled_ns` cover the misses, and the
consume variants fold only the claimer's miss or in-flight latency. A launch
waits for its own misses before it ends, so later launches find those fills
complete. The settle step reserves the launch's transfers on the pool's queues
from the launch's start on, behind the prefetches issued before it.
Each thread counts its filled hits and
the exit call adds them once per converged group. The settle step adds the
launch's misses (its pages) to the pool counters once per launch.
`arch-pool-report.json` gets the
same counters as on the per-access path (requests, bytes, `service_ns`,
`link_bytes`, `shared_native_bytes`, `cache_hits`, `cache_inflight_hits`,
`cache_misses`, `cache_evictions`). `filter_repeats` stays 0 (the page-state
array replaces the per-launch filter's tag array).

Differences from the per-access path:

- A miss does not reserve the pool's or the link's queue by itself. The settle
  step reserves the launch's misses as one batch.
- A demand fill counts as complete for every later launch, since its own
  launch waits for it. Zero-injected and nominal runs therefore see the same
  hits. Under eviction pressure, the order of concurrent fills can still
  change the hit count.
- A cross-warp touch adds the latency of the fill it finds. It does not wait
  at its consume point (the known limit of the consume variants for pages
  shared between warps).
- A range-table change rebuilds the page states, not the cache: the tag
  array and the page directory live for the context.
- Claim calls lengthen the instrumented kernel. To avoid giving the transfer
  credit for time spent on instrumentation, the settle step subtracts the
  estimated claim time from the elapsed run, clamped at zero
  (`fast_settle::elapsed_without_claims`). Each thread sums the time of its
  claims that called: from the load's issue on in the consume variants, the
  call alone in settle mode. A single-wave grid uses the largest sum. A multi-wave grid
  sums the maxima of up to 32 wave buckets, with later waves sharing the
  last bucket. Overlapping waves can make this estimate too large and
  leave too little overlap credit.

A module built without the cache claim traps on an area whose pool is behind
the cache (it would charge every hit). A module with the cache claim on a pool
without a cache charges every claim (the plain settle rule).

Tests: `fast_settle_cache` (CPU: outcomes and victims equal to the locked CLOCK
array, eight threads that claim, hit and prefetch at once, a moved directory,
lookup-only, counters), `ptx_settle_cache_transform` (CPU: order of load, word
and claim, the test before the call, enter flag),
`fast_impl_choice`/`fast_impl_plugin` (cached profiles choose settle with the
cache claim), `settle_cache_live` (GPU: cold launch = no-cache delay within
2 %, repeat launch = all hits and no delay, 16-page cache thrashes, linked
pool, daisy-chain shared bytes, zero-injected fills, pre-filled tags hit,
two streams that race on four sets, equal delays for one stack, eight stacks
and a cold daisy chain, module without the claim traps; settle and
computed-stall modes), `prefetch_rows_live` (GPU: rows by indices and by
scores, one request per missing page, GPU time).

## What the runtime refuses

The runtime builds the settle area whenever the range table changes
(`src/cuda_runtime/context.cpp`, `update_fast_settle`) and publishes it in
`ControlSnapshotHead::fast_area_address`. It refuses, and a settle kernel then traps at
its first launch instead of running unmodeled, when: the timing model is not
FAST; the profile has no architecture pools; the pool table has no
per-launch page filter; the ranges are not all FAST ranges on one pool;
a range's page size differs from the pool page size; or the hull would need
more than 2^28 page states. The first three are the profile-level reasons the
pass already avoids when the profile is named; the reason is printed once to
stderr whenever settle kernels may meet it (`fast_impl::settle_expected`).
A pool behind the HBM cache is not refused, but a module built without the
cache claim (the pass was not given the profile, for example
`HBFSIM_FAST_IMPL=settle` without `HBFSIM_FAST_PROFILE`) traps at its first
launch on such an area, since it would charge every hit; the runtime prints
the reason once.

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
