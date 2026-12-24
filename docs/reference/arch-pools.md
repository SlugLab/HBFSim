# Architecture pools on the GPU-local timing path

This note describes the optional profile keys `pools`, `default_pool`,
`hbm_cache`, `charge_filter` and `charge_filter_slots`, the device-side
model behind them, and the shared-control ABI they use. The
[five HBF placements](placements.md) cover HBM-cached HBF, side-by-side HBM and
HBF, HBF alone, interleaved HBM/HBF stacks and a shared HBF pool.
NVMe profiles are separate calibration controls.

A profile without a `pools` key behaves exactly as before: the device helper
sees both table slots at zero and runs the single `fast_channel_tail_ns`
reservation unchanged.

Code: [`include/hbfsim/arch_pool.hpp`](../../include/hbfsim/arch_pool.hpp)
(all arithmetic and tag-array logic, host and device),
[`src/profile/profile.cpp`](../../src/profile/profile.cpp) (parsing,
validation, table image),
[`src/cuda_runtime/context.cpp`](../../src/cuda_runtime/context.cpp)
(allocation, publication, report),
[`src/cuda_runtime/device/hbf_device.cu`](../../src/cuda_runtime/device/hbf_device.cu)
(device integration). CPU tests:
[`tests/cpu/arch_pool_test.cpp`](../../tests/cpu/arch_pool_test.cpp).

## Status

The arithmetic, the tail reservations, the tag arrays, the profile loader and
the table image are covered by CPU tests (CTest name `arch_pool`).
[What has run on a GPU](#what-has-run-on-a-gpu) records the original
microbenchmark. To check the placements in your checkout, use the
[deployment guide](../perf/deploy.md).

## Profile keys

All keys are optional. Unknown keys inside a pool, a pool link or
`hbm_cache` are rejected, so a misspelled key fails at load time instead of
being ignored.

```json
"pools": [
  {"id": 0, "kind": "link_remote",
   "read_latency_ns": 20000,
   "program_latency_ns": 100000,
   "bandwidth_bytes_per_s": 1536000000000,
   "stacks": 1,
   "page_bytes": 4096,
   "capacity_bytes": 549755813888,
   "hbm_cached": true,
   "link": {"rtt_ns": 1000, "bandwidth_bytes_per_s": 128000000000,
            "shared_with_native": false}}
],
"default_pool": 0,
"hbm_cache": {"bytes": 30532120576, "page_bytes": 4096, "ways": 16,
              "policy": "clock", "seed": 0},
"charge_filter": "per_launch_page",
"charge_filter_slots": 1048576
```

Pool fields:

| Key | Required | Meaning | Validation |
|---|---|---|---|
| `id` | yes | Pool number, used by `default_pool` and by the range selector | integer in [0, 8), unique |
| `kind` | yes | `hbf`, `nvme` or `link_remote` (label only, except that `link_remote` needs a `link`) | one of the three |
| `read_latency_ns` | yes | Media read latency tR of one page | > 0 |
| `program_latency_ns` | no | Media program latency; default: the profile's `program_latency_ns` | > 0 |
| `bandwidth_bytes_per_s` | yes | Bandwidth of the **whole pool** (all stacks or drives together) | > 0 |
| `stacks` | no | Number of stacks or drives; the pool bandwidth is split evenly over them; default 1 | [1, 16] |
| `native_tsv_utilization` | no | Fraction of each stack’s TSV bandwidth reserved for HBM traffic. Applies to HBF pools without a link or HBM cache | [0, 1) |
| `native_traffic` | no | How reads of pages that the stacks keep in HBM are treated, for ranges registered with `HBFSIM_CACHE_POLICY_NATIVE` (`hbfsim_vllm_register_native_storage`). `count`: counted, at the GPU's own speed. `reserve`: held to `native_tsv_utilization` of each stack, as HBF is to the rest. `borrow`: HBM and HBF pages share one queue per stack at its whole bandwidth, so either side can use what the other leaves. Copies (`cp.async`) take the turns of an HBM page in parts of 512 bytes, as they read it, so that blocks share a stack as they do natively; ordinary loads take the whole page's turn at once. Default: such pages are not registered, and only HBF is limited. In-kernel wait only | needs `native_tsv_utilization`; `reserve` needs a share above 0 |
| `page_bytes` | no | Must equal the profile `page_bytes` (the range table uses one page size per context); default: that value | equal |
| `capacity_bytes` | no | Pool capacity, used only to bound `hbm_cache`; default: the profile `capacity_bytes` | > 0 |
| `l2_cached` | no | Whether the GPU's L2 cache keeps lines of this memory; default true. With `false` (host memory over PCIe) every byte a launch loads is transferred, not each page once, so a weight read by several tiles of a matrix multiply is transferred several times. FAST path only, one stack, no HBM cache. The default wait charges every load as a request of its size and waits its full latency; the computed stall and the settle rule put the bytes into the transfer term and need request accounting (`--request-accounting`), without which a launch traps | — |
| `repeated_read_slowdown` | no | With `l2_cached: false`: five factors, how much longer a byte takes when a launch loads its pages 1, 2, 4, 8 and 16 times; linear in between | — |
| `hbm_cached` | no | Whether the HBM cache (if present) sits in front of this pool; default true | — |
| `link` | no | Off-package or chain link: `rtt_ns` (round trip, charged once per request), `bandwidth_bytes_per_s` (> 0), `shared_with_native` (default false) | see left |

Other keys:

| Key | Meaning | Validation |
|---|---|---|
| `default_pool` | Pool used by every range whose selector is 0; default: the first pool listed | must name a declared pool |
| `hbm_cache.bytes` | Device-side HBM cache size. The modeled size is rounded down to whole sets: floor(bytes / (page_bytes x ways)) x page_bytes x ways | at least one set; not more than the summed `capacity_bytes` of the cached pools |
| `hbm_cache.page_bytes` | Cache line size; default the profile page size | must equal the profile page size |
| `hbm_cache.ways` | Associativity | [1, 32] |
| `hbm_cache.policy` | `clock` (second chance, the default) or `random` | one of the two |
| `hbm_cache.seed` | Seed of the random policy (deterministic for a given access order) | — |
| `charge_filter` | `none` (default) or `per_launch_page` | one of the two |
| `charge_filter_slots` | Entries in the per-launch filter (4-way); default 1,048,576 | power of two, at least 4 |

`hbm_cache` is unrelated to the older `hbm_cache_bytes` field, which sizes
the capacity-mode host frame cache. `hbm_cache`, `charge_filter` and
`default_pool` are rejected without `pools`; `pools` is rejected together
with `empirical_vmem`; an empty `"pools": []` is rejected (omit the key
for the legacy path).

A context whose profile has pools must be created in FAST mode
(`HBFSIM_MODEL_FAST`, vLLM `--hbf-timing-model fast`); REFERENCE and
HYBRID return `HBFSIM_INVALID_ARGUMENT`, because those paths time requests in
the host MQSim service, which knows one device only.

## Timing model

For a warp-instruction page group (the lanes of one warp instruction that touch
the same page of the same range, as on the existing fast path), the leader lane
evaluates, in this order:

1. **Per-launch filter** (`charge_filter: per_launch_page`). The first touch
   of a page in a kernel launch goes on to step 2; a repeat touch in the same
   launch is not charged but still waits until the first touch's ready time.
   The launch is identified by its number: the PTX special register `%gridid`, or
   the number of a [CUDA graph](cuda-graphs.md)'s replay. This is an
   approximation of the GPU L2: it assumes every repeat touch within one launch
   hits in L2, regardless of L2 capacity.
2. **HBM cache** (reads of pools with `hbm_cached` when `hbm_cache` is set).
   A set-associative tag array; each entry holds the page tag and the time its
   fill completes (`ready_ns`). A hit on a filled page runs natively with no
   charge. A hit on a page whose fill is still in flight waits until
   `ready_ns`. A miss reserves the pool (step 3), installs the tag with the
   reservation's ready time, and evicts by CLOCK or random replacement. Writes
   are write-through and do not allocate; dirty write-back is not modeled. The
   page directory below answers the lookup when the context keeps one.
3. **Pool reservation.** The page goes to stack `page mod stacks`. The
   media stage reserves `ceil(page_bytes x stacks x 1e9 / bandwidth)` ns on
   that stack's tail (first-in first-out, start = max(arrival, tail)); the
   transfer runs tR after its place on the tail. A pool with a `link` also
   reserves `ceil(page_bytes x 1e9 / link bandwidth)` ns on the pool's single
   link tail, starting with the page's media transfer, ends no earlier than
   that transfer, and adds `rtt_ns` once. Every duration is multiplied by
   `time_scale`.

**One pipelining rule.** Pages are sensed in parallel, and their transfers
follow each other. A batch of N pages that reaches one idle stack at time t is
ready at t + tR + N x transfer: the first page pays the sense, the others
stream behind it. A link forwards a page while the stack sends it
(cut-through), so a linked pool is ready at t + tR + max(media stream, link
stream) + rtt. `pool_service` (one page), `reserve_pool` (page by page) and
`batch_ns` (a whole launch in FAST settle) are the same rule, so a pool and
the same pool behind an equally fast link take equal time. The single-channel
path without `pools` keeps max(tR, transfer).

The leader then waits until the resulting ready time with the same wait loop,
timeout and liveness handling as the single-channel path; the
zero-injected-wait control skips the wait but keeps every reservation and
counter. On the timing-futures path (`HBFSIM_ENABLE_TIMING_FUTURES`) the
same ready time becomes the future's `ready_ns` and the consumer waits for it.

The unloaded service time of one request is
tR + max(per-stack transfer, link transfer) + rtt; this is what is added to
`fast_modeled_ns` for a charged request. Cache hits and filtered repeats add
nothing to `fast_requests` or `fast_modeled_ns`.

**FAST settle.** The settle modules (the default FAST implementation) use
the same HBM-cache tag array for pools behind the cache: the thread that
claims a page's first touch in a launch looks it up with the same key and
policy; see [fast-settle.md](../perf/fast-settle.md), section "Pools behind
the HBM cache". There the per-launch filter is the settle page-state array
(`filter_repeats` stays 0). By default each claim takes its page's turn in the
pool's queues, which the runtime keeps in the settle area
([in-kernel wait](../perf/fast-timing-modes.md#the-in-kernel-wait-default)), and
the kernel waits for the page's ready time. Prefetches of the same context use
these queues too. With the computed stall and the settle rule, the settle step
takes a cached launch's turns together, from the launch's start on; an uncached
launch uses the same batch formula without a queue.

**Page directory.** For a pool behind the HBM cache or with several stacks,
the runtime keeps one 64-bit word per page of the registered address hull
(`ArchPoolTable::directory`): whether the cache holds the page, whether its
fill is complete, its CLOCK bit, its way, its stack and its logical page. The
settle kernels read the word next to the page state. A resident page is a hit
without a call or a tag lookup, and a page is counted for its stack in line.
The tag array then decides replacement only. An install takes no lock: a
`fetch_or` in the word elects the installer, a compare-and-swap of the set's
clock word (reference bits, hand, install count) takes the way, and an
exchange of the tag returns the evicted page, whose word is cleared. Hits,
misses and victims are those of the locked CLOCK array, except that a fill in
flight is protected by its reference bit only. The words cost 8 bytes per 4 KiB
page (about 0.2 %). Ranges registered later under the same hull start keep the
cache as it is; any other change lays the words out anew and carries the tags
over. The claim call must stay free of loops in its usual path: ptxas adds a
YIELD to loops, and a lane that yields inside the call releases the lanes of
its warp that wait for it, so the warp runs in pieces from then on. The
in-kernel wait makes the same steps without a call.

**Several stacks.** The logical HBF page number modulo the stack count selects
the stack. Each stack transfers its own pages one after another: the in-kernel
wait keeps a queue per stack, and the transfer term of the other modes uses the
largest number of pages mapped to any one stack. A pool with
`native_tsv_utilization` (`a4-interleaved`) needs ranges of whole pages. Effective bandwidth per
stack is `bandwidth_bytes_per_s / stacks × (1 - native_tsv_utilization)`.
This fixed reservation models TSV sharing independently of HBM capacity.

**Shared link accounting.** `shared_with_native: true` marks a link that
shares I/O with the GPU's own memory traffic (the HBM-side interface in the
daisy-chain topology). Every request charged to such a pool adds its bytes to
`shared_native_bytes`. Native loads are **not** slowed by the model; the
counter exists so that an analysis can charge the contention explicitly.

**Prefetch (device half).** `__hbfsim_arch_prefetch_v1(address, bytes)` in
the device helper walks the pages of one registered TIMING range whose pool is
behind the HBM cache, reserves pool bandwidth now, and records the fill's ready
time in the cache tag; a later demand access waits only for what is left. A
page already resident or in flight is left alone.

**Prefetch (host entry).** `int hbfsim_prefetch_async(void* ptr, size_t bytes,
cudaStream_t stream)` (`include/hbfsim/prefetch.h`) is exported by the launch
gate. It accepts the call only when a timing owner is active in the current
CUDA context and `[ptr, ptr + bytes)` lies inside one registered range, and
then enqueues one warp on `stream`. Lanes check pages in distinct cache sets
in parallel. A hit, including a fill in flight, updates its CLOCK reference
bit and keeps its ready time. Lane 0 processes misses and pages that share
a set in address order, preserving replacement order and FIFO reservations.

**Prefetch by rows.** `hbfsim_prefetch_rows_async` prefetches the rows that a
device array of indices names, in one or two matrices, with one launch: both
weight matrices of the experts a router chose. `hbfsim_prefetch_routed_async`
is the one-matrix form. `hbfsim_prefetch_best_rows_async` takes router scores
(BF16, tokens x rows) instead and ranks them on the device. Threads share the
pages out; a resident page costs one read of its directory word. All pages
that miss are requested at the time the launch started, since the hardware the
kernel stands for issues them together.

The vLLM adapter's prefetch policies (`adapters/vllm/arch_placement.py`) use
these calls. `early` routes the hidden state that enters a layer through that
layer's own router, before attention, and prefetches the predicted experts;
the real router still decides what is computed.

The kernel's module (`src/cuda_runtime/device/prefetch_kernel.cu`, compiled to
PTX at build time and embedded in the gate) is loaded once per context and
bound through the same registry as instrumented modules, so it follows
activation and retirement of the owner. The call does not wait, and the
device half's result is not returned; the pool report's `prefetch_requests`
and `prefetch_already_present` show what happened. Return codes are listed in
the header.

## ABI

The control header layout and size are unchanged (`kControlAbiVersion` stays
5). Two previously zero fields gain a meaning:

- `SharedControlHeader::reserved_device_state[0]` (offset 368): device
  address of the `ArchPoolTable`; `reserved_device_state[1]`: its size
  (3,264 bytes, `sizeof(hbfsim::arch::ArchPoolTable)`, table version 2). Both zero means no
  pools. Anything else that does not describe a table with the right magic,
  version, size and `generation == control_generation` makes every timing
  access `Unsupported`; it never falls back to the single-channel path.
- `SharedRangeRecord::reserved1` (offset 56): bits [7:0] select the range's
  pool, 0 = `default_pool`, k = pool id k-1; bits [63:8] must be zero
  (otherwise the access is `Unsupported`). The host range table still writes
  0, so today every range uses the default pool.

Both offsets are pinned by `static_assert` in
`src/cuda_runtime/device/hbf_device.cuh` and
`src/host_service/control_layout.hpp`; the table layout is pinned in
`arch_pool.hpp`.

Version skew: a device helper built before this change ignores the two slots
and would time a `pools` profile with the single-channel path. The host
library and the helper PTX must come from the same build.

**Device allocation.** At context creation (CUDA-registered contexts only),
after `control_generation` is known, the host allocates one device buffer:
the table, then the cache set headers (16 bytes per set) and entries (24 bytes
per way), then the filter set headers and entries, each section 64-byte
aligned. A 4 KiB-page profile with a 30.5 GB, 16-way cache and the default
filter needs about 206 MiB of GPU memory. The buffer is zeroed, the
table is copied in, and the device is synchronized before the slots are
written.

**Report.** When a context that published a table is destroyed, the host
copies the table back and writes `arch-pool-report.json` into the context's
report directory: cache and filter geometry (including the modeled cache size
after rounding) and, per pool, `requests`, `demand_requests`,
`prefetch_requests`, `bytes`, `service_ns` (unscaled, no queueing),
`link_bytes`, `shared_native_bytes`, `cache_hits`,
`cache_inflight_hits`, `cache_misses`, `cache_evictions`,
`filter_repeats`, `prefetch_already_present`. Writing the report is best
effort; a failed write does not fail the release.

## Tests

CPU build (the full tree, CUDA and MQSim off):

```bash
cmake -S . -B build-cpu -G Ninja -DHBFSIM_ENABLE_CUDA=OFF -DHBFSIM_ENABLE_MQSIM=OFF
cmake --build build-cpu --target hbfsim_arch_pool_tests
ctest --test-dir build-cpu -R '^arch_pool$' --output-on-failure
```

The test runs the header functions with sequential memory operations (which
simulate the device CAS loops step by step, including a lost CAS) and with
`std::atomic_ref` under eight threads (tail reservations stay disjoint and
back to back; every tag-array miss calls its fill exactly once). It also loads
every pre-existing profile outside `configs/profiles/arch/` and checks that
none of them enables pools.

## What has run on a GPU

Host: NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, driver
595.112.07), HBFSim built with CUDA 13.0 (`HBFSIM_ENABLE_CUDA`,
`HBFSIM_ENABLE_MQSIM` and `HBFSIM_ENABLE_TIMING_FUTURES` on), bpftime agent
from `scripts/build_patched_bpftime.sh`. Profiles as checked in under `configs/profiles/`.

**Microbenchmark.** `scripts/run_microbench.py` (default quick matrix:
`benchmarks/cuda/hbf_microbench.cu`, sequential pattern, one launch, 64 reads
of 8-byte words: 63 in the first 4 KiB page, one in the last page of an 8 MiB
range). Every run returned the baseline checksum, one modeled launch and no
unsafe launch.

| Profile | Fast requests | `modeled_ns` | Pool report |
|---|---:|---:|---|
| `nominal.json` (no `pools`) | 64 | 640,000 | none (legacy path: 64 x 10,000 ns) |
| `arch/a3.json` (one pool, `per_launch_page`) | 2 | 40,000 | 2 requests, 62 filter repeats, `service_ns` 40,000 |
| `arch/a1.json` (pool behind a chain link, `hbm_cache`, `per_launch_page`) | 2 | 40,006 | 2 requests, 2 cache misses, 0 hits, 62 filter repeats, `service_ns` 40,006, `link_bytes` and `shared_native_bytes` 8,192 |

All three agree with the formulas above. Two distinct pages give two charged
requests and 62 filtered repeats. For `a3` each request costs
tR 20,000 ns + ceil(4,096 x 1e9 / 1.536e12) = 3 ns, 20,003 ns (20,000 ns before
the pipelining rule above, as in the runs recorded here). For `a1`
the same media time plus a 3 ns link transfer at 1.536 TB/s and `rtt_ns` 0
gives 20,003 ns per request.

Code that this run went through (read from the pool report): the pool
dispatch in `resolve_fast_or_hybrid()`, `resolve_arch_pool()`,
`arch_pool_lookup()`, the per-launch filter keyed by `grid_epoch()`, the
`DeviceArchOps` tail reservation and tag-array miss path, and in
`context.cpp` the allocation, publication and report at context destroy.

Not exercised by that run: cache hits and in-flight hits, eviction, more than
one stack, queueing on a busy stack or link, `time_scale` other than 1, the
timing-futures path, the device prefetch helper, and any check that the
measured wall-clock wait equals the modeled wait.

**Prefetch on a GPU** (`tests/gpu/prefetch_hit_check.py`: the same
microbenchmark on `configs/profiles/arch/a1.json`, with
`hbfsim_prefetch_async` called on the null stream before the read kernel; same
GPU, driver 595.112.07). All three runs keep the native checksum
9315500364110172835 and record no unsafe launch.

| Run | prefetch | requests | prefetch_requests | cache hits / misses | link_bytes | fast_modeled_ns |
|---|---|---:|---:|---|---:|---:|
| none | — | 2 | 0 | 0 / 2 | 8,192 | 40,006 |
| read | page 0 (read by the kernel) | 2 | 1 | 1 / 1 | 8,192 | 20,003 |
| unread | page 1 (never read) | 3 | 1 | 0 / 2 | 12,288 | 40,006 |

The prefetched page is read as a cache hit and charges nothing to the kernel;
the prefetch of an unread page adds exactly one page to the link. The fill
had completed before the read (no in-flight hit), so the remaining-wait path
of an in-flight hit was not exercised.

**vLLM smoke test** (`tests/gpu/run_arch_smoke.py` on OLMoE-1B-7B-0924) did
not reach the pool model:

- With the default strict instrumentation policy, every timed cell stops at
  model load: `strict instrumentation runtime capability missing:
  bpftime_nv_strict_bridge_capabilities_v1`. That symbol comes from the
  supported-weights bpftime patch chain, which `build_patched_bpftime.sh`
  does not apply.
- With `--instrumentation-policy partial`, the two nominal cells (A3 and A1)
  generate the same eight output tokens as the native cell. However, every
  `fused_moe_kernel` launch is recorded as `opaque_unmodeled_timing`, the
  access counters stay at zero, and `run_with_bpftime.sh` exits 70 ("no valid
  instrumentation activation artifacts"). The two zero-delay controls stop at
  `access-accounting begin failed: -1`: `adapters/vllm/run.py` starts the
  eval-delay session and then the access-accounting session separately, and
  `access_begin` in `src/cuda_runtime/launch_gate.cpp` refuses the second
  while the first is active outside a joint begin.

Still to run before using numbers from a `pools` profile: a vLLM run in which
the fused MoE kernels are instrumented, and a microbenchmark whose access
pattern produces cache hits, evictions and back-to-back requests on one stack.

Known limits of the model as written: one page size per context; writes do not
allocate in the HBM cache; native traffic is never slowed (only counted); the
filter assumes unlimited L2 within a launch; per-set spin locks serialize
concurrent misses to the same cache set; no host API yet selects a non-default
pool for a range.
