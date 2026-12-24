# Capacity ranges on the FAST path

HBFSim had two user-facing modes for registered memory:

| | timing (range mode 1) | capacity (range mode 2) |
|---|---|---|
| registered with | `hbfsim_register_device` | `hbfsim_map_file` |
| where the bytes live | the application's own GPU buffer | a backing file; resident pages in frames of a bounded HBM cache (`hbm_cache_bytes`) |
| what a load does | reads the buffer in place; the FAST path adds the modeled HBF time | must be translated to the frame of its page (the logical addresses are a reserved virtual-address span with no memory behind it) |
| timing path | FAST settle (default), per-access helper, reference, hybrid | reference path only: every access called the helper, which asked the host (ring, daemon, capacity worker, MQSim) for the frame and waited for the MQSim time |

The second column is now also available inside the FAST timing mode. A
capacity range becomes a per-range backing attribute (device buffer or file)
of the one FAST mode: both kinds are charged by the same settle rule from
the placement profile, and a capacity hit no longer leaves the GPU.

Code: [`include/hbfsim/fast_capacity.hpp`](../../include/hbfsim/fast_capacity.hpp)
(layout, hull, mailbox protocol, reclaim rule),
[`src/ptxpass_hbf/capacity_emit.cpp`](../../src/ptxpass_hbf/capacity_emit.cpp)
(emitted PTX), [`src/cuda_runtime/capacity_fast.cpp`](../../src/cuda_runtime/capacity_fast.cpp)
(host engine), [`src/cuda_runtime/context.cpp`](../../src/cuda_runtime/context.cpp)
(`hbfsim_map_file`, settle area). Tests: `fast_capacity`, `ptx_capacity_transform`,
`hbm_cache_veto` (CPU), `fast_capacity_live` (GPU).

## How to select it

`hbfsim_map_file` serves a capacity range on this path when all of these hold:

1. `HBFSIM_CAPACITY=1` in the environment of the process whose modules the PTX
   pass rewrites. The pass reads it when it rewrites a module (like
   `HBFSIM_FAST_PROFILE`), so it must be set before the first launch.
2. The pass builds the modules in settle mode: `HBFSIM_FAST_IMPL` unset, empty,
   `auto` or `settle`, and `HBFSIM_FAST_PROFILE` names the run's profile.
3. The context's timing model is `HBFSIM_MODEL_FAST`.
4. The range is read-only (`HBFSIM_RANGE_READ`).
5. The profile's pool is neither behind the HBM cache (a1, a4-pcie, a4-nvlink and
   nvme-* style pools) nor interleaved (a4-interleaved), and the run does not keep
   capacity program obligations (`HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS=1`).
6. The profile sets `hbm_cache_bytes` (the frame pool) and a `capacity_bytes` at
   least the mapped length, as for the reference path.

The other cases (`fast_capacity::map_route` and `fast_impl::capacity_fallback`
decide them; `tests/cpu/fast_capacity_test.cpp` and
`tests/cpu/fast_impl_choice_test.cpp` check them):

| case | what happens |
|---|---|
| `HBFSIM_CAPACITY` unset, a reference or hybrid timing model, or `HBFSIM_FAST_IMPL=helper` | the reference path, unchanged: it needs a daemon built with MQSim, and its capacity addresses are read through the per-access helper. A FAST run whose modules the pass built in settle mode cannot read such a range: its settle plan refuses it (`range_mode_not_fast`, printed) and settle kernels trap at their first launch, as before this path existed |
| `HBFSIM_CAPACITY=1`, `HBFSIM_FAST_IMPL` unset, empty or `auto`, and the pool of condition 5 is behind the HBM cache or interleaved, or program obligations are on | the pass builds helper modules instead of settle modules (the pass manifest records `"fast_impl": "helper"` with `"fast_impl_reason"` `capacity_on_cached_pool`, `capacity_on_interleaved_pool` or `capacity_program_obligations`), and capacity ranges take the reference path |
| `HBFSIM_CAPACITY=1`, settle modules, a read-write range | `hbfsim_map_file` returns `HBFSIM_UNSUPPORTED` and prints `capacity range refused (capacity_read_write)`: settle modules do not translate stores, and the reference path does not reach settle modules |
| `HBFSIM_CAPACITY=1` and `HBFSIM_FAST_IMPL=settle` on a pool of condition 5 or with program obligations | `HBFSIM_UNSUPPORTED`, with `capacity_on_cached_pool`, `capacity_on_interleaved_pool` or `capacity_program_obligations` printed: the forced settle modules carry the pool's claim and no capacity translation |

The settle plan keeps its own refusal of a capacity range on such a pool as a
second check, for a context whose profile differs from the one
`HBFSIM_FAST_PROFILE` names.

`hbf_microbench --mode capacity_fast` is the microbenchmark of this path.
The pass manifest records `"fast_capacity": true` for modules built with it.

## What runs where

Before each global load of a settle entry the pass emits:

1. `a = base + offset` (the logical address); if `a - hull_begin >= hull_span`,
   the load is not in a capacity range and keeps its address.
2. `page = (a - hull_begin) >> shift`. If it is the page this thread translated
   last, reuse that frame (no memory access).
3. Lanes translating the same page elect one lane with `match.any.sync`.
   It records a 64-bit tag in the page's touch word (`red.max`), executes
   `fence.sc.gpu`, and reads the page-table entry (frame | 1).
4. On a miss the elected lane calls `__hbfsim_capacity_miss`. It takes a
   ticket, posts the page to the host mailbox and waits for a frame. An
   empty answer or a timeout traps. On either a hit or a successful fill,
   the other lanes take the frame from the elected lane with `shfl.sync`.
5. The load is issued at `frame + (a & (page - 1))`. The settle first-touch
   claim that follows uses the logical address.

The host engine's thread answers mailbox requests in ticket order through the
capacity page service (backing read, copy into a frame, CLOCK replacement).
A hull page that lies between two capacity ranges is not capacity memory: the
host answers it with an entry whose frame is the page's own address, so the
load keeps its address (another allocation that sits in the gap is read in
place), and the entry stays in the page table.

## Frame reuse across streams

Rebuild the PTX plugin and runtime together and regenerate any cached
capacity modules. The reader registry changes the device layout to
`HBFCAPF2`. New modules trap on an older layout before accessing the slots.
Old modules see an empty hull and fault on unmapped capacity addresses.

Each capacity grid registers its full grid ID plus one before any lane can
translate a page. The last returning group clears the registration. A second
grid can finish first without releasing the earlier grid's frames. The
capacity path uses its own 64-bit tags, independent of the 32-bit timing
epoch and the settle report ring.

CLOCK checks the veto installed by `HbmCache::set_evictable` before reuse. An entry known
empty needs no device access. Otherwise the host invalidates it and reads
its touch word in stream order. A later translation sees the empty entry
and requests the page again. A reader that already holds the frame has
published a tag at least as large as its registration.

For an unverified tag the host first tells future readers to use larger
tags, then checks the active registrations. If any registration is at or
below the page tag, the host restores the entry and tries another frame.
Otherwise it can reuse this page and others with tags at or below that
bound without checking the registrations again. Gaps in grid IDs are safe.

The `fast_capacity_live` test holds 16 frames while a second stream reads
the same pages and exits. The first kernel must still see the original
bytes. After it exits, all 16 frames can be reused. A separate case holds
eight frames and fills eight unrelated pages. A launch needing 24 pages
with 16 frames still traps when no frame is safe to reuse.

## Modeled time

A capacity page is charged exactly like a timing page: its first touch in a
launch is claimed in the settle page-state array, and the kernel waits for its
ready time (or, with the computed stall and the settle rule, the settle step
applies the delay). The pool must have one queue: `hbf-only` and `side-by-side`,
without an HBM cache; several stacks count as one with their total bandwidth. Whether the page was
in a frame or had to be fetched by the host does not change the charge, and
MQSim is not involved. The functional fill of a miss does take real time
inside the kernel (the thread spins until the host answers); that time is in
the kernel's measured elapsed time. `FastCapacity::prefill` (an internal call;
`hbfsim_prefetch_async` does not reach it) fills the entries of a span before a
launch so that its first touches find their frames. It writes an entry only if
the page was not invalidated between its resolve and the write (the resolve
runs without the engine's lock; `fast_capacity::InstallGuard`), and resolves
the page again otherwise.

## Costs

The touch array uses eight bytes per hull page. Each capacity context
also keeps two 4,096-entry arrays of 64-bit reader tags and return counts.

### Measurements before the cross-stream fix

Measured on the RTX PRO 6000 Blackwell Server Edition (sm_120), CUDA 13.0.

**Runs without capacity ranges pay nothing.** The pass emits the capacity
sequence only into modules built with `HBFSIM_CAPACITY=1`. For 30 PTX
modules (the repository's PTX fixtures, the GPU-test kernels and six Triton
`fused_moe_kernel` modules) under five pass configurations (helper, settle,
computed stall, consume-point wait, HBM-cache claim), the output equals that of
the commit before this change byte for byte, except for nvcc's internal-linkage
prefix in the embedded helper's names, which follows the path of the
compiled source file. The kernel-tier bench (`benchmarks/vllm/run_fused_moe_bench.sh`,
six `fused_moe` shapes, zero injected wait, 3 + 20 launches, three alternating
runs per build) gives a geometric-mean ratio new/old of 0.9983 (sum of the six
medians: 0.9998); every output hash equals the native run's.

**Capacity modules.** A load inside the capacity hull costs an address
compare; a load of a page the thread did not translate last adds a
`red.max`, a `fence.sc.gpu` and one page-table load; a miss adds the warp
election and a host round trip. Registers of the six `fused_moe_kernel`
modules (ptxas sm_120a):

| module (native regs) | settle | settle + capacity | computed stall | computed stall + capacity |
|---|---:|---:|---:|---:|
| 40 (four modules) | 64 | 89 to 92 | 72 | 94 to 96 |
| 86 | 96 | 126 | 119 | 128 |
| 94 | 109 | 128 | 125 | 128 (8-byte stack frame, 4 bytes of spill loads) |

Before the warp election the capacity builds used 89, 125 and 125 registers
(settle + capacity) and had no stack frame.

**Misses.** The 110 GiB sparse check (`hbf_microbench --mode capacity_fast`,
random pattern, 128 accesses, 2 GiB of frames, a3 profile with 4 KiB pages,
backing file on tmpfs) took 12.27, 12.48 and 6.26 ms of kernel wall time in
three runs, including the 2.56 ms the settle step charges (128 first touches
at 20 us), with checksum `14245581564465502923`. The reference path of the same
commit, built with MQSim and run on the profile `scripts/run_microbench.py --over-vram`
derives from `nominal.json` (16 KiB pages, MQSim service time waited on every
access), took 169.94 to 171.51 ms in three runs with the same checksum;
[the 2026-08-11 proof](../proofs/2026-08-11-hybrid-complete.md) recorded
178.98 ms. The two paths ran different profiles: the FAST path needs an
architecture-pool profile, and the reference path did not start with the
a3-derived one. After the review fixes of this path (the warp election, the
cheaper reuse check, the gap answer) the FAST check took 6.40, 12.37 and
12.42 ms in three runs, with the same checksum.

In the cold case of `fast_capacity_live` (2,048 threads reading 8 pages, 16
frames) the host answered 2,208 requests when every missing lane asked for
itself (the run before the warp election); with the warp election it answered
73 or 74 requests in four runs (64 warps read two pages each; warps that miss
a page before another warp's answer reaches the page table each send one).

**Reuse of a full frame pool.** The same 110 GiB check with
`--fill-pages 532480 --fill-chunk 8192` first fills the 524,288 frames (2 GiB of
4 KiB frames) with one thread reading one page after the other, 8,192 pages a
launch, and then runs the 128 random accesses, each of which reuses a frame.
A fill launch's wall time minus its modeled time (8,192 first touches at 20
us) over its 8,192 pages is the time of one miss. Two runs of each build,
alternating, on the same GPU:

| | miss, free frame (launch 64) | miss that reuses a frame (launch 65) | timed access, full pool |
|---|---:|---:|---:|
| reuse check of the first version (launch-record read, touch read, entry write, touch read, each synchronized) | 13.89, 14.02 us | 45.40, 45.80 us | 48.52, 48.97 us |
| earlier optimized check (entry write and touch read in one synchronization) | 13.94, 14.40 us | 24.96, 26.07 us | 26.67, 28.12 us |

The timed column is (wall time - 2.56 ms modeled) / 128. Both builds contain
the two fixes below; without them the fill did not finish: `HbmCache::free_frame`
scanned every frame on each miss (a fill of N frames took O(N^2) steps, and
with a full pool every miss cost 721 to 787 us), and `hbfsim_flush` scanned the
clock once per resident page looking for dirty pages. `free_frame` now counts
the free frames and starts its scan at a hint, and `hbfsim_flush` skips the
clock scan when no page is dirty.

## Limits

- Read-only ranges. Stores to a capacity address are not translated and fault.
- Loads in non-inlined device functions take the per-access helper, which
  sends a capacity address to the reference path (it needs an MQSim daemon).
- `hbfsim_prefetch_async` does not fill capacity pages.
- A module built without `HBFSIM_CAPACITY=1` loads the unmapped logical address and
  faults (an illegal-address error, not silent data).
- An older live grid can conservatively pin pages it never read. Under
  pressure a miss traps if CLOCK finds no safe frame. A prefill returns
  failure in that case. Leave room for the overlapping working sets.
- Reader slots use `grid ID % 4096`. Two live capacity grids mapping to
  one slot trap before the second grid can translate a page. A tag that
  would wrap to zero also traps.
- Changing the capacity ranges (map, unmap) rebuilds the page table; do it
  between launches that read capacity ranges.
