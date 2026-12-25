# CPU-only build, test scope and troubleshooting

These notes accompany the Quick start in the [README](../../README.md). They were moved
out of the README so that the README keeps only the commands a new user runs.

## Test results with CUDA disabled

With `HBFSIM_ENABLE_CUDA=OFF`, configure succeeds, the build completes, and ctest registers 118
tests. With a `ptxas` from CUDA 13.1 all 118 passed. `tma_ptxpass` is skipped when CMake finds a
`ptxas` older than CUDA 13.0. [CONTRIBUTING.md](../../CONTRIBUTING.md) gives the
reason for the skip and what the CUDA-dependent tests check in this configuration.

Three tests depend on the machine:

- `vmem_tuning` checks the calibration against its source CSV. The CSV is not in the repository. Without
  it (and without `HBFSIM_VMEM_SOURCE_CSV`) the test skips this check and still passes.
- `context_lifecycle` builds a context from the `cd8p-vmem-p50` profile (1.92 TB, 4 KiB pages). The MQSim
  engine for this geometry used to need about 15 GB. MQSim now builds its page tables where requests
  touch them (test `mqsim_memory`), and the test passes with a memory limit of 6 GB. CI still excludes it.
- `live_clock` runs readers in real time against the daemon, so the host must need less time per read than
  the modeled drive. It is skipped in a build without optimisation and with fewer than four processors.
  Run it on a machine that has processors to spare. CI excludes it.

CI runs all other tests; see the
[CI configuration](../../.github/workflows/ci.yml) and [TODO](../../TODO.md).

Without `-DCMAKE_BUILD_TYPE` the build is Release (optimised); `NDEBUG` is not defined in any
configuration because the tests check with `assert()`. The counts above are from a Release build; CI
runs the suite once as Release and once as Debug.

## Correctness fixes that are on by default

Two CMake options turn on fixes for defects that stop a run or lose modeled time. Both default to
`ON`. Turn one `OFF` only to reproduce a number recorded before the fix; with an option `OFF`
the tests that show its defect are registered as expected failures, so the suite stays green and
still proves that the option changed something.

| Option | What it fixes | Tests |
|---|---|---|
| `HBFSIM_FIX_MQSIM_GC_PROGRESS` | Applies MQSim patches `0005-lazy-read-materialization` and `0006-rga-gc-progress-fallback`. Without them, once fewer than 10 free blocks (`max_ongoing_gc_reqs_per_plane`) remain in a plane MQSim parks user writes, and when the random garbage-collection sample holds no block with an invalid page no collection is scheduled, so the parked write never completes; in the daemon that is a write that times out. Blocks whose pages were first touched by a read were never eligible for collection. The two patches only work together, so one option applies both. | `mqsim_gc_progress_written`, `mqsim_gc_progress_cold_read`, `mqsim_lazy_read` (32 blocks of 8 pages: 144 first touches, then overwrites; without the fix the 17th overwrite never completes) |
| `HBFSIM_FIX_CAPACITY_PROGRAM_CARRY` | In capacity mode, a dirty page evicted to make room is written back to the backing store and owes one modeled NAND Program. When the fill that follows fails (backing read, host-to-HBM copy or publish), the Program used to be dropped, so the modeled time came out one program latency short per occurrence. The page service now hands it on with the next result that carries no Program of its own, or at the next modeling flush of its range. | `capacity_page_service_fill_failure_program`, `capacity_page_service_fill_failure_flush` |

Effect on modeled numbers. `HBFSIM_FIX_MQSIM_GC_PROGRESS` changes only workloads whose writes
bring a plane below 10 free blocks: before the fix such a run stopped, after it the write
completes after a garbage collection. Patch 0005 adds no NAND operation and no latency to a
first read. The media benchmark (`hbf_mqsim_bench`, `configs/profiles/nominal.json`, 4,096
random 16 KiB requests, seed 7) gave the same p50 and p99 with the option on and off for read
(653,430 ns and 1,348,750 ns), write (6,327,639 ns and 13,057,538 ns) and mixed (3,532,628 ns and
7,338,148 ns) requests. `HBFSIM_FIX_CAPACITY_PROGRAM_CARRY` changes only runs in which a fill
fails after a dirty eviction; a run without I/O or copy errors hands on the same Programs as
before. A carried Program is charged with the next request of the page service rather than with
the failed one.

The environment variable `HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS=1`, read when a context is
created, selects a different and stricter accounting for the same case: an obligation table
shared by the runtime and the daemon records every such Program and attaches it to the failed
request itself. It requires a nonzero request timeout and is rejected with UCIe. It is off by
default, has CPU tests only (`capacity_program_obligations`, `capacity_program_bootstrap`) and
no GPU run; when it is set the carry above is not used.

Limits that remain with both fixes on:

- A write to a page that was never written still stalls when its plane is below 10 free blocks
  and no block of the plane holds an invalid page, because nothing can be collected. The adapter
  exposes the whole physical capacity as logical capacity with no over-provisioning, so a run
  that writes nearly every page of a plane once reaches this state; `mqsim_gc_no_eligible` pins
  it (the 161st distinct write on a 256-page plane).
- Reading nearly every page of a plane once also exhausts it, since MQSim allocates a physical
  page on the first read of an unmapped page: on the 32-block fixture the engine exits with
  `Requesting a free block from an empty pool!` at the 240th of 256 first reads (with the fix
  off it spins at full CPU from the 200th). Keep the bytes a run registers clearly below the
  profile capacity; for the shipped profiles the point lies at roughly 92% (`aggressive.json`)
  to 99% (`cd8p-vmem-p50.json`) of a plane, estimated from their blocks per plane, not run.

## SASS recovery is off by default

SASS recovery is experimental and is **off by default** in the user entry point.
The [SASS runtime tools](../../tools/sass_runtime/) explain how to opt in and how to
report the layers whose bindings actually ran. Native PTX instrumentation is
independent of this option.

## Build error with libbpf and clang installed

Earlier versions stopped at CMake generate with `CMake can not determine linker language for target: hbfsim_llama_probe_module` when the libbpf development package and clang were installed and CUDA was off. The CUDA probe module is now declared only with `HBFSIM_ENABLE_CUDA=ON`, and the Quick start configures and builds on a host with libbpf 1.6.3 and clang installed (sequence `quickstart` of [`scripts/ci/check_clean_build.sh`](../../scripts/ci/check_clean_build.sh)).

## Effective capacity of the media benchmark

When `--capacity-bytes` is not passed, the media benchmark limits capacity to 16 blocks per plane. The example run in the README Quick start had an effective capacity of 64 GiB and a cache of 64 MiB, not the full configured values in `nominal.json`. Save `effective_profile` when comparing experiments.
