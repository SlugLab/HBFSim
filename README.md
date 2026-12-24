# HBFSim

**A fast HBF simulator that runs real LLM workloads on a real GPU.**

[Design goals](#question) · [Architecture](#architecture) · [Placements](docs/reference/placements.md) · [v1.1 release notes](docs/releases/v1.1.0.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/SlugLab/HBFSim/actions/workflows/ci.yml/badge.svg)](https://github.com/SlugLab/HBFSim/actions/workflows/ci.yml)
[![arXiv:2609.09800](https://img.shields.io/badge/arXiv-2609.09800-b31b1b.svg)](https://arxiv.org/abs/2609.09800)

**English** | [简体中文](README.zh-CN.md)

HBFSim is a platform for comprehensively evaluating High-Bandwidth Flash (**HBF**), the first memory tier that stacks NAND flash inside the accelerator package, with bandwidth comparable to HBM and capacity comparable to an SSD. The first HBF devices are expected to sample in early 2027. HBFSim executes a complete LLM (such as Qwen3-30B) normally on a real GPU at very low simulation cost, and applies HBF latency, capacity, and thermal effects to that application during execution.

📖 [HBF primer](#hbf-intro) \
📦 [Key features](#features) \
🚀 [Quick start](#quickstart) \
⚙️ [How it works](#mechanisms) \
📄 [Our paper](https://arxiv.org/abs/2609.09800) \
📝 [Open work in TODO.md](TODO.md)

## Choose an HBF placement

Choose where HBF sits with `--placement`. Use a full name, a short word, or
one letter. By default, FAST makes a kernel wait where it first needs a page
until the modeled ready time of that page. Cached configurations
track fills across launches. Two clients can share a link to an HBF pool.

| Placement | Aliases | How the application uses memory |
|---|---|---|
| `hbf-only` | `hbf`, `h` | HBF serves all selected weights. |
| `side-by-side` | `side`, `s` | HBM and HBF hold different weights. |
| `daisy-chain` | `daisy`, `d` | HBM caches HBF pages. |
| `interleaved` | `interleave`, `i` | HBM and HBF share TSVs within each stack. Consecutive 4 KiB pages rotate across stacks. |
| `hbf-pool` | `pool`, `p` | Clients share a link to an external HBF pool. Each keeps its own HBM cache. |

See the [placement guide](docs/reference/placements.md) and [timing modes](docs/perf/fast-timing-modes.md).
The [v1.0 release notes](docs/releases/v1.0.0.md) preserve the earlier measurements.

## Changes since [v1.1](docs/releases/v1.1.0.md)

- [FAST timing](docs/perf/fast-timing-modes.md#the-in-kernel-wait-default) now waits inside the kernel by default on all five placements, at the point where the kernel first needs a page. The few kernels that the in-kernel wait does not cover get the older computed stall. Set `HBFSIM_FAST_CONSUME=slack` to use the computed stall everywhere.
- [Bank queues](docs/reference/flash-geometry.md#bank-queues) let a flash bank read one page at a time on the four in-package placements. They are on by default. Set `HBFSIM_FAST_BANKS=0` before the kernels are rewritten to turn them off.
- [CUDA graphs](docs/reference/cuda-graphs.md): each kernel of each replay is timed as a launch of its own. Graphs with conditional nodes or file-backed capacity ranges are refused.
- [Hybrid](docs/reference/hybrid.md) lets you choose the fraction of timing requests sent to MQSim. [FAST Capacity](docs/reference/capacity-fast.md) handles hits on eligible read-only file mappings on the GPU.
- [TMA](docs/reference/tma.md) can overlap a tiled read with independent work in one CTA. The consumer waits for both the native barrier and modeled service.
- [HBF Pool](docs/perf/shared-hbf-pool.md) can share one demand queue across GPUs on separate hosts over SSH. Each GPU keeps its own cache. Several processes on one host can share the link of a pool through one file (`HBFSIM_SHARED_POOL`).
- [Models larger than GPU memory](docs/reference/capacity-resident.md): when the caller can name the pages a kernel will read, such as the routed experts, a file of any size is read through a bounded set of GPU frames.
- [Hybrid and Comprehensive](docs/reference/hybrid.md#merge-repeated-pages-of-a-launch) can merge repeated reads of a page in one launch with `HBFSIM_COMPREHENSIVE_MERGE=launch_page`. A FAST run starts no MQSim engine.
- The [SASS workflow](scripts/sass_workflow.py) recovers observed entries with their original launch layouts and checks their outputs on the GPU before binding. See the [recovery guide](docs/reference/sass-recovery.md).
- The standalone [HBF-IR prototype](tools/hbfir/README.md) instruments PTX and AMDGPU LLVM IR. AMD validation covers compilation and disassembly only.

<details>
<summary>v1.0 results and limitations</summary>

## What's new in v1.0

All measurements were taken on an NVIDIA RTX PRO 6000 Blackwell with CUDA 13.0. This list describes v1.0. FAST now waits inside the kernel, and pools behind an HBM cache no longer use the helper path.

- New default fast path for runs that name an a2/a3 architecture profile. Each instrumented load gets an inline check, the first touch of each 4 KiB page in a launch is recorded, and the launch's HBF delay is applied as a GPU-side wait at the end of the kernel. Outputs are bitwise equal to native. The older helper path stays available with `HBFSIM_FAST_IMPL=helper`, and it is still used for profiles the new path does not model: HBM cache, flash/no pool, filter off, and several pools.
- Qwen3-30B with the expert weights of all 48 layers registered, a3 profile, instrumentation on and no injected wait: generation time is 0.1493 s against 0.0893 s native (2 input + 2 output tokens) and 0.5477 s against 0.3413 s native (32+8). The previous public release took 2.944 s and 10.081 s for the same runs.
- A single vLLM Triton fused_moe kernel (Qwen3-30B expert shapes, M = 2/32/256) runs at 1.03-1.56x native with instrumentation on and no injected wait. The previous release ran it at 155-643x.
- The injected delay matches the model. With a 2 ms read latency, the added kernel time equals the modeled delay (for example 4.0008 ms vs 4 ms, and 19.9997 ms vs 20 ms). With a 4.096 GB/s pool, it equals pages x 1 us within 0.001 ms.
- Fix in the helper path: request accounting now groups a warp's lanes by page before counting. The previous release counted one request per lane, so with request accounting on it over-charged modeled time by up to 32x. Results produced by earlier releases with request accounting on should be re-run.
- Host cost per launch went from a median of 130.6 us to 3.0 us.
- Placement modeling: architecture pools (HBF and NVMe device classes with latency and bandwidth, links with round-trip time and bandwidth, HBM as a cache of HBF pages), architecture profiles a0-a4 and NVMe baselines under `configs/profiles/arch`, and the harness `scripts/eval/arch`.
- SASS-to-PTX recovery for modules that ship without PTX: lifter crate at `sass/lifter` (CMake option `HBFSIM_ENABLE_SASS_LIFTER`, default OFF), offline tool `tools/sass_runtime`, and binding at first launch through bpftime patch 0006 and `scripts/sass_workflow.py`. Recovered kernels must give the same outputs as the originals on the GPU before they are used. Coverage of large vendor-library kernels is partial.
- Also new: wait counters read with `hbfsim_get_wait_stats` and a zero-injected control mode (`HBFSIM_HBF_WAIT_MODE=zero_injected`); host entry `hbfsim_prefetch_async(ptr, bytes, stream)`; a thermal observer interface with a default derating policy (`HBFSIM_ENABLE_THERMAL`, reference/MQSim path only, default parameters uncalibrated).
- Build: a clean checkout builds with CUDA 13.0 on GCC 15 without extra flags (`scripts/ci/check_clean_build.sh`). The bpftime patch series (0002-0007) builds against CUDA 13.0 with LLVM 20. MQSim GC progress fix and program-cost carry are on by default; turn off `HBFSIM_FIX_MQSIM_GC_PROGRESS` and `HBFSIM_FIX_CAPACITY_PROGRAM_CARRY` to reproduce older results. CPU tests pass: the CUDA-off configuration that CI runs has 99 tests, of which CI runs 96 (it excludes `vmem_tuning`, `run_with_bpftime` and `context_lifecycle`); the full configuration has 130 tests, or 142 with `-DHBFSIM_ENABLE_TIMING_FUTURES=ON` (the three GPU tests skip without a GPU).

Known limits in v1.0:

- For short requests at the model level, wall-clock time is bound by host work, so a 20 us delay overlaps host work.
- v1.0 refused TMA kernels at launch. The current [tiled read path](docs/reference/tma.md) supports a single CTA-local transfer.
- The v1.0 synthetic wait test marked seven cases as expected failures. The current `wait_stats_synthetic` runs all cases and checks per-warp charges separately from kernel duration.
- OLMoE scale and CUDA-graph capture were not tested in this release.

</details>

<a id="question"></a>
## Why HBFSim? What are the design goals?

The memory wall problem is becoming more and more severe in the LLM inference stage. LLM serving is constrained by the limited capacity and high price of HBM. The industry therefore pins its hopes on HBF. System designers need to evaluate the organizational architecture between HBM and HBF and decide which data to place in HBF. Traditional simulator methods cannot give the answer:

| Existing method | Executes the real workload | Runs on real hardware | Models the medium | Models temperature | Why it is not enough |
|---|:---:|:---:|:---:|:---:|---|
| Fixed trace replay | ✗ | ✗ | ✓ | ✗ | A different HBF configuration can change the KV allocation, data migration, and kernel invocations; the trace recorded under the original configuration does not contain these changes, and re-collecting it takes a large amount of time. |
| Full-GPU cycle-level simulation | ✓ | ✗ | ✓ | ✗ | The simulation overhead is unacceptable: single-threaded Accel-Sim takes [more than 5 days](#methodology) to simulate lavaMD. |
| CPU / NVMe interception | ✓ | ✓ | ✓ | ✗ | The interception point is not on the in-package GPU memory-access path. |
| Vendor parameter sheet | ✗ | ✗ | ✗ | ✗ | The timing parameters of HBF have not been published, and the specification defers them all to each vendor's product datasheet. |
| HBFSim | ✓ | ✓ | ✓ | ✓ | — |

HBFSim has the following five design goals:

**1. Preserve the overlap between memory accesses and computation on the GPU**

A kernel can issue a load and keep computing with data it already has. HBFSim records when the requested page will be ready. At the first instruction that uses the data, the warp waits only for the remaining delay. The GPU schedules other warps as usual.

HBFSim checks each instrumented address against the registered HBF ranges. For a supported [tiled TMA read](docs/reference/tma.md), the first dependent load from shared memory waits for both the GPU copy and the modeled HBF read.

**2. Instrument kernels even when a library ships only machine code**

Some libraries ship GPU kernels as machine code (SASS) without the intermediate code (PTX) that HBFSim rewrites. The optional [SASS recovery workflow](docs/reference/sass-recovery.md) translates supported kernels back to PTX. It runs the original and recovered kernels on the GPU with identical inputs and compares their outputs byte for byte by default. A test case can [allow a difference of one unit in the last place](docs/reference/sass-recovery.md#admission-test) for named BF16 outputs. HBFSim uses the recovered kernel only for launch configurations that passed the check. The same PTX pass instruments both kinds of kernels.

**3. Keep simulation fast**

The GPU runs the workload directly. Fast computes page readiness on the GPU, avoiding a host round trip for each request. Comprehensive sends every request to MQSim on the host. [Hybrid](docs/reference/hybrid.md) sends a configurable fraction to MQSim and handles the rest on the GPU.

> **Earlier README estimate across different workloads**
>
> HBFSim simulates about **4,650 times** as fast as HBF simulation based on GPGPU-Sim.
>
> This estimate can be reproduced by dividing the [slowdown of 16-thread Accel-Sim on lavaMD](#methodology) (766,423×) by the [slowdown of HBFSim’s reference path on Qwen3-30B](docs/proofs/2026-08-11-vllm-exact-live-delay.md) (164.70×). Each used its own native baseline. The lavaMD run had no HBF model. The Qwen3 run registered only the first 16 KiB of one weight tensor as HBF.

**4. Compare different HBF architectures by changing the configuration, without re-recording a trace**

Run the same workload with a different [placement](docs/reference/placements.md). With `--placement daisy-chain`, HBM caches HBF pages. With `--placement side-by-side`, HBM and HBF hold separate sets of weights. The GPU executes the kernels again, so a change in which warps stall can change the order of later requests.

**5. Answer concrete design questions**

HBFSim is used to evaluate various questions on real LLM workloads, for example:

- **Capacity split between HBM and HBF**. Compare [five placements](docs/reference/placements.md) and vary how much data resides in HBM. The first four place HBF on the package. HBF Pool models an external pool shared by clients.
- **Data placement**: for weights and KV cache with different lifetimes, which to place on HBM and which to place on HBF.
- **Sharing a link across stacks.** When one GPU reads from several HBF stacks, does striping pages across more stacks improve throughput, or does the link limit it? The optional [UCIe backend](docs/ucie/README.md) routes reads to one MQSim worker per stack and models transfers over the shared link.
- **Expert prefetching.** How early must an MoE router predict the next expert to hide the read latency? For pools with a modeled HBM cache, [prefetching](include/hbfsim/prefetch.h) reserves bandwidth and records when each page will be ready. A later read waits only for the unfinished part of the transfer.
- **Slowdown caused by temperature**: the temperature where the transistors sit inside the chip is higher than the temperature of the package surface.
  - The hotter NAND gets, the shorter its data retention period, so refresh has to run more often, and refresh also takes bandwidth.
  - A simulator that does not model temperature reports a rate that does not change over time, and so overestimates the sustainable service rate of HBF over a long run.
  - How heat slows HBF down is explained in the [HBF primer](#hbf-intro).

<a id="features"></a>
## Key features

- **Automatic PTX rewriting, no manual kernel changes**: HBFSim uses eBPF to intercept the GPU execution path and automatically rewrites supported PTX global loads/stores, with no need to modify CUDA kernels by hand one by one.
- **SASS→PTX recovery for closed-source kernels (optional)**: instruments supported kernels that ship without PTX after they pass admission checks. [Compile a PTX module, inline SASS or mixed CUDA fatbin](tools/sass_runtime/README.md#compile-a-ptx-or-mixed-kernel).
- **Registration by address, timing only for HBF addresses**: an application registers HBF address ranges through the [C API](include/hbfsim/api.h); unregistered addresses keep the native memory-access path and receive no injected HBF latency.
- **Two modes, Timing-only and Capacity**: in Timing-only mode, data stays in GPU memory, and simulated latency is injected only for registered accesses. Capacity mode backs logical data with a file and holds resident pages in a bounded page cache in GPU memory, so that logical capacity beyond physical GPU memory can run; sparse accesses to a 110 GiB logical address range have been validated on a GPU with 98 GB of memory.
- **Two timing backends**: `reference` hands requests to online MQSim, which uses a detailed media service model; `fast` computes timing locally on the GPU from the selected profile, avoiding a host round trip per request; a `hybrid` mode combines `reference` and `fast`.
- **One GPU connected to multiple HBF devices (UCIe, optional)**: models AXI read transfers, page striping across HBF devices, and request coalescing, with one MQSim worker per HBF device; enabled with `HBFSIM_ENABLE_UCIE=ON`.
- **Thermal behavior and reliability (optional)**: connects junction temperature, service policy, data retention deadlines, and refresh.
- **Coverage check before launch**: before every kernel launch, the coverage gate checks whether that execution is within the modelable scope; when a Capacity address may reach code that cannot be proven safe, the coverage gate rejects the kernel launch.
- **Modeled time and wall-clock time reported separately**: the media benchmark and the CUDA microbenchmarks output modeled device time and wall-clock time separately, and do not count the simulator's own overhead as HBF latency.
- **CUDA graphs** let vLLM replay a decode step with a single launch. Add [`--cuda-graphs`](adapters/vllm/README.md#decode-with-cuda-graphs) to `adapters/vllm/run_timing.sh` for Fast timing. Prefill stays eager.
- **Integration with real inference frameworks**: adapters for vLLM and llama.cpp are provided.

<a id="quickstart"></a>
## Quick start

On a [configured GPU host](docs/perf/deploy.md), build and check one placement
or add a local model to compare output tokens across all five placements.
The first command only lists the names and needs no GPU.

```bash
python3 scripts/placement.py --list
./scripts/deploy.sh --placement daisy-chain
./scripts/deploy.sh --qwen /models/Qwen3-30B-A3B
```

For the recorded research setup, see the [RTX 5090 build environment and full build
commands](docs/build/rtx-5090-environment.md). For a build or runtime problem, use the
[troubleshooting guide and report forms](docs/troubleshooting.md).

HBFSim needs native Linux, CMake 3.25 or newer, Ninja, a compiler with C++20 support,
OpenSSL, and Python 3. The CUDA components need CUDA 12.8 or newer; on a host whose default
compiler is GCC 15, use CUDA 13.0, because nvcc 12.8 stops with "unsupported GNU version! gcc
versions later than 14 are not supported". The media simulator and
the benchmark of the media simulator build without CUDA, which is the configuration below.

```bash
git clone https://github.com/SlugLab/HBFSim.git
cd HBFSim

HBFSIM_ENABLE_CUDA=OFF HBFSIM_ENABLE_MQSIM=ON ./scripts/bootstrap.sh
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

### Example run

The media benchmark runs without a GPU. The media benchmark drives the online MQSim reference
model with deterministic sequential requests and emits one JSON document:

```console
$ ./build/hbf_mqsim_bench --profile configs/profiles/nominal.json \
    --requests 1024 --bytes 16384 --operation read --arrival-gap-ns 0
{
  "effective_profile": {
    "aggregate_bandwidth_bytes_per_s": 512000000000,
    "blocks_per_plane": 16,
    "capacity_bytes": 68719476736,
    "channels": 32,
    "hbm_cache_bytes": 67108864,
    "nand_technology": "SLC",
    "plane_allocation_scheme": "CWDP",
    "program_latency_ns": 100000,
    "read_latency_ns": 10000
  },
  "engine": "mqsim-hbf-media-only",
  "latency_ns": { "average": 170115, "p50": 164960, "p99": 329920 },
  "modeled_bandwidth_bytes_per_s": 50852376333.65665,
  "requests": { "completed": 1024, "submitted": 1024 },
  "simulator_requests_per_s": 6557.51045857279,
  "timing_ns": { "modeled": 329920, "wall": 156156823 }
}
```

`timing_ns.modeled` is the device time HBFSim computed; `timing_ns.wall` is how long the
computation itself took. HBFSim reports the two times separately everywhere, because a
simulator can be functionally correct while the simulator's own overhead exceeds the latency
being modeled.

For test results, the tests that CI skips, CPU build errors, and the effective capacity of the
media benchmark, see the [CPU build and test notes](docs/build/cpu-build-and-tests.md).

<a id="hbf-intro"></a>
## Introduction to HBF

HBF stacks NAND flash inside the accelerator package, below HBM and above SSDs. According to Chapter 3 of the [v0.7.0 specification](docs/HBF_OCP/ocp2026-hbf-architecture-specification-v0-7-0.pdf), HBF has 8 to 16 times the capacity of HBM with the same read bandwidth as HBM; Section 4.1 and Table 4 of the specification give **512 GiB** as an example capacity per HBF device (16 NAND dies stacked inside one HBF device, that is, 16-Hi) and **3.072 TB/s** as the user bandwidth per HBF device at the highest speed grade. HBF cannot be bought yet: SanDisk plans to ship samples of its first HBF inference products in 2027 (according to [StorageReview's report on the SanDisk investor day in August 2026](https://www.storagereview.com/news/sandisk-tapes-out-its-first-hbf-memory-die-targets-2027-for-inference-product-samples)), while the timeline SK hynix showed at FMS 2026 places HBF samples in early 2028.

Because NAND is sensitive to temperature, every 10 °C rise between 20 and 70 °C shortens the data retention period to about 1/4 to 1/3 of the original period (the range is our calculation with the Arrhenius equation, using the activation energy of 1.04 eV that [HeatWatch](https://www.cs.cmu.edu/~yixinluo/index_files/heatwatch_hpca18.pdf) measured on 3D NAND). Heat keeps HBF from sustaining peak speed and causes a severe thermal throttling problem: the specification defines thermal throttling, in which the device lowers its power once the junction temperature reaches a threshold, so reads and writes slow down and, in severe cases, operations pause. The specification also guarantees 24 hours of data retention at 85 °C while the device is powered on, and refresh is typically needed every 24 to 48 hours (Chapter 9 and Section 11.5). HBF devices share the package with the GPU and HBM; when one GPU connects to multiple HBF devices, heat from the GPU, the neighboring HBM, and the neighboring HBF devices raises the temperature of each HBF device. The thermal state of the GPU also changes performance: we measured the same BF16 8192x8192 matrix multiply running alone on the same GPU at 379.117 TFLOP/s with the GPU cold and at 348.427 TFLOP/s with the GPU hot, 8.10% lower; the drop comes from the GPU compute chip lowering its own clock, not from the HBF rate ([experiment record](docs/proofs/2026-08-10-live-gpu-cd8p-thermal.md)).

Industry evaluations of HBF do not agree, and each draws its conclusions from its own testing or models: SanDisk's HBF fact sheet from July 2025 states that its numbers come from internal testing and simulation; the [H³ paper](https://doi.org/10.1109/LCA.2026.3660969) by SK hynix researchers uses an internal simulator; a HotInfra '26 workshop [paper](https://hotinfra.org/2026/papers/hotinfra26-final83.pdf) by three Micron researchers uses a roofline analytical model, which the authors say does not necessarily represent Micron's official position; Oxmiq Labs used rack-scale simulation at Hot Chips 2026 ([ServeTheHome report](https://www.servethehome.com/oxmiq-labs-hbf-in-ai-compute-at-hot-chips-2026/)). Design decisions such as how much capacity to give HBM versus HBF, or which tensors to place in HBF, cannot wait for the devices to reach the market.

<a id="architecture"></a>
## Overall architecture

<div align="center">
  <img src="docs/assets/hbfsim-architecture.png" alt="HBFSim routes native and recovered PTX through one pass. The GPU runs the kernels and the placement and timing models determine when pages are ready." width="1100">
</div>

The dashed line separates the running system above from the HBF model below. Blue arrows trace actual page data. On a Capacity miss, the host reads the backing file and fills a frame in GPU memory. In Timing-only mode, the data stays in place. The model returns a ready time to the kernel. [View the full diagram](docs/assets/hbfsim-architecture.svg).

<a id="methodology"></a>
## Why traditional evaluation methods cannot be reused

**Evaluating HBF cannot mean only swapping in a new set of memory parameters for an existing GPU model, nor substituting a fixed trace for real execution after the capacity configuration changes.** The question we need to answer is how the same inference system runs under a different HBM–HBF configuration, not only how long the same sequence of requests takes in another media model.

### Fixed trace replay cannot generate execution behavior under a new configuration by itself

The current architecture of HBF, the way HBF is organized with HBM, and other such parameters are all unsettled; these parameters can change the KV allocation, data migration, and kernel invocations of an LLM. A trace simulator cannot flexibly simulate different HBF architectures. The reason is that a trace recorded under the original configuration does not automatically gain the instructions that the new configuration needs to execute, nor does the trace automatically drop migrations that are no longer needed. **Replaying the same trace with new parameters is not the same as rerunning the system with the new capacity configuration.** A trace simulator must spend a large amount of time re-collecting traces, extending traces, or adding a feedback mechanism, while trace replay itself also has a large overhead. As a result, a trace simulator cannot quickly simulate different architecture choices for HBF.

### Full-GPU cycle-level simulation turns computation into an evaluation bottleneck too

The overhead brought by full GPU microarchitecture simulation is unacceptable. Taking the two cycle-level GPU simulators [GPGPU-Sim](https://doi.org/10.1109/ISPASS.2009.4919648) and [Accel-Sim](https://doi.org/10.1109/ISCA45697.2020.00047) as examples, the table below lists the simulation speeds reported in the corresponding papers, with the data taken from the table in the motivation section of [our paper](https://arxiv.org/abs/2609.09800):

| Simulator and setting | Metric | Value |
|---|---|---:|
| Accel-Sim simulating lavaMD, single-threaded | Wall-clock time | More than 5 days |
| Accel-Sim simulating lavaMD, single-threaded | Slowdown versus real hardware | 10,748,031 times |
| Accel-Sim simulating lavaMD, 16 threads | Slowdown versus real hardware | 766,423 times |
| Accel-Sim, trace mode | Simulated warp instructions per second | 12,500 |
| Accel-Sim, execution mode | Simulated warp instructions per second | 6,000 |
| GPGPU-Sim 3.x | Simulated warp instructions per second | 3,000 |
| Accel-Sim 2.0 | Simulated warp instructions per second | 27,500 |

lavaMD is a GPU benchmark program; the three lavaMD rows come from the paper by Huerta and González, [Parallelizing a Modern GPU Simulator](https://arxiv.org/abs/2502.14691). By simulated warp instructions per second, the fastest entry in the table is Accel-Sim 2.0, which still simulates only 27,500.

The execution cost of cycle-level simulation limits production-scale models, long runs, and multidimensional parameter sweeps; extracting one Transformer block and extrapolating also cannot directly replace end-to-end execution after the capacity changes. [Accel-Sim 2.0](https://arxiv.org/abs/2608.22602)

### CPU or NVMe interception points are not on the HBF access path

Host page tables, CPU performance counters, and NVMe queues are valid interception locations in their respective systems, but **in-package HBF loads/stores issued by the GPU do not pass through these locations**. Moving the wait time of a host-side I/O directly onto a GPU memory access does not mean that HBF has been simulated. HBFSim places the hook point for supported accesses inside the GPU kernel. [PTX instrumentation design](docs/skills/02-ptx-instrumentation.md)

<div align="center">
  <img src="docs/assets/hbfsim-comparison.png" alt="Three evaluation routes: fixed trace replay computes new timing for the old access sequence; full-GPU cycle-level simulation re-simulates the whole GPU for every experiment; HBFSim runs the workload on a real GPU and models HBF online only for the accesses that actually happen" width="900">
</div>

The choice HBFSim makes is: **keep the real computation and the accesses as they happen, and model only the program-visible effects of HBF.** HBFSim does not replace the whole system with a simpler formula; HBFSim limits the part that must be simulated to HBF and avoids reimplementing GPU execution.

<a id="mechanisms"></a>
## Core mechanisms

### 1. Registration and instrumentation: routing GPU accesses into the HBF model

An application or adapter specifies which addresses belong to the HBF address range through explicit address registration. Unregistered addresses keep native memory-access semantics and receive no injected HBF latency; registration must finish before the first launch of the relevant kernel.

HBFSim uses an interception path derived from **bpftime / eGPU** to automatically rewrite supported PTX global loads/stores, with no need to modify CUDA kernels by hand one by one. PTX is the intermediate code generated by the NVIDIA compiler, from which the compiler backend then still generates GPU machine instructions. For precompiled kernels that lack PTX, the optional **SASS→PTX recovery path** hands selected kernels back to the same instrumentation flow.

Before every kernel launch, the **coverage gate** checks whether that execution is within the modelable scope. The coverage gate does not only record "the address is registered"; the coverage gate also distinguishes whether an access actually went through the instrumentation path.

| Access and code situation | Handling |
|---|---|
| Unregistered ordinary GPU memory address | Keeps the native memory-access path |
| Registered address, and the access can be rewritten safely | Enters the corresponding HBF modeling path |
| A Capacity address may reach code that cannot be proven safe | Rejects the kernel launch |
| A Timing address reaches code that cannot be proven safe | Allowed to execute by default, but recorded as `opaque_unmodeled_timing` and not counted toward modeled coverage; the launch is rejected under the `strict` policy |

The supported basic accesses include scalar and vector global loads/stores; uncovered operations such as unsupported atomics and texture accesses are reported. For details, see [PTX instrumentation](docs/skills/02-ptx-instrumentation.md), [CUDA memory semantics](docs/skills/03-cuda-memory-semantics.md), and [SASS recovery](tools/sass_runtime/README.md).

### 2. GPU execution and waiting: hideable latency must not all become stalls

After a real GPU issues a load, the GPU can keep executing instructions that do not depend on the load's result, and waits only when a consumer needs the data. If the simulator synchronously waits for the full simulated latency at the issue point of the load, the wait prevents the independent instructions after the load from executing early and changes the original overlap between computation and memory access.

On all five placement profiles, the default FAST path records a modeled ready time for each page, and the kernel waits on the GPU at the point where it first needs that page. If an HBF read takes 10 µs and independent instructions cover 4 µs, the consumer has 6 µs left to wait. It waits those 6 µs inside the kernel while other warps keep running. `HBFSIM_FAST_CONSUME=slack` selects the older method, which computes the remaining stall at first use and applies it at kernel exit. The [timing guide](docs/perf/fast-timing-modes.md) also covers `cp.async` groups and the per-access helper.

The separate experimental device-future path requires `HBFSIM_ENABLE_TIMING_FUTURES=ON`, CUDA 13 and `sm_120`. See the [implementation notes](docs/52-main-gpu-thermal-integration/README.md).

### 3. GPU memory and capacity service: studying "slower memory" and "larger memory" separately

| Mode | Where the data actually lives | What the mode is suited to study |
|---|---|---|
| **Timing-only** | Data stays in real GPU memory, and simulated latency is injected for registered accesses | Sensitivity to latency, bandwidth, and contention |
| **Capacity** | A file backs the logical data, and a bounded page cache in GPU memory holds resident pages | Logical capacity beyond physical GPU memory, paging, and cache behavior |

File mappings in one context share a bounded HBM page cache. The host reads missing pages from the backing file. On the reference path, dirty evictions also incur a write-back and modeled program. See the [eviction and write limitations](docs/51-defect-review-and-fixes.md). The original 110 GiB sparse check did not exercise eviction.

For [FAST Capacity](docs/reference/capacity-fast.md), set `HBFSIM_CAPACITY=1` and `HBFSIM_FAST_PROFILE` before PTX rewriting. Settle modules translate hits on the GPU. This requires a read-only mapping, a pool without modeled HBM caching or interleaving, and no capacity program obligations. Overlapping readers can temporarily pin extra frames. Size the frame pool for their combined working sets. A settle module rejects read-write mappings. The per-access helper routes Capacity requests to the MQSim service.

For timing ranges behind a modeled HBM cache, [`hbfsim_prefetch_async`](include/hbfsim/prefetch.h) reserves bandwidth on misses and records when each fill completes. Demand reads wait only for the remaining time. Prefetch does not fill Capacity frames or use the shared demand queue. The offline sensitivity model is a separate build option (`HBFSIM_ENABLE_EVAL_TOOLS`).

### 4. Timing backends: the detailed reference path and the GPU-local fast path

HBFSim uses **MQSim as a flash media model, not as a model of the SSD host software stack**, and provides three timing modes.

| Timing mode | How the mode works |
|---|---|
| `reference` | Requests go to online MQSim, which uses a detailed media service model |
| `fast` | Computes timing locally on the GPU from the selected profile, avoiding a host round trip per request |
| `hybrid` | Routes a fraction of timing requests through Comprehensive (MQSim) and the rest through the Fast helper |

Use `--placement h --hbf-timing-model hybrid --comprehensive-ratio 0.1` in the vLLM launcher to send one in ten timing requests to MQSim after warp grouping. See [Hybrid timing](docs/reference/hybrid.md) for the seed and request counters.

Synthetic FAST profiles support hypothetical sweeps. `cd8p-vmem-p50` uses a measured software calibration curve. See the [backend experiments](docs/proofs/2026-08-11-hybrid-complete.md).

The optional **UCIe backend for multiple HBF devices** (called multistack in the code and configuration) simulates one GPU connected to multiple HBF devices; the backend further models AXI read transfers, page striping across HBF devices, request coalescing, and independent service limits, with one MQSim worker per HBF device. The UCIe backend is enabled with `HBFSIM_ENABLE_UCIE=ON`. [UCIe documentation](docs/ucie/README.md) · [v0.1.1 release notes](docs/releases/v0.1.1.md)

### 5. Thermal behavior and reliability: feeding temperature back into media service

The optional **EQ3 module** connects junction temperature, service policy, data retention deadlines, and refresh. Temperature is not just a column at the end of a report: temperature affects the sustainable service rate and also shortens data retention deadlines; the refresh performed to retain data in turn adds read/write traffic and maintenance overhead.

EQ3 simulates the heat inside a package where one GPU connects to multiple memory devices: each of the four topology configurations under [`configs/eq3_thermal/topologies/`](configs/eq3_thermal/topologies/) places 8 memory devices (HBM or HBF devices) around one GPU, covering the four on-package [placements](#question), with HBF devices that are 8-Hi (8 NAND dies stacked inside one HBF device) or 16-Hi. The parameters of the four topologies are assumed values, and the thermal resistances and capacitances are uncalibrated test values.

EQ3 records service and maintenance statistics and increments a wear count on each successful erase; there is currently no lifetime model for outputting MTBF. For the module design, how to enable the module, and validation records, see the [EQ3 thermal documentation](docs/eq3_thermal/README.md) and the [system thermal experiments](experiments/eq3_system_thermal/README.md).

### 6. Coverage and reporting: separating device behavior from simulator overhead

When interpreting results, distinguish **modeled device time, host service time, wall-clock time, and the overhead of HBFSim itself**. Modeled device time describes the service of the configured HBF model; wall-clock time may also include instrumentation, request round trips, and host processing, and cannot be taken directly as inference latency on future HBF hardware.

The media benchmark and the CUDA microbenchmarks already output modeled time and wall-clock time separately, and the coverage log records which launches were actually modeled. No report yet splits all four kinds of time in one place, so performance comparisons should be read together with the path used, the profile, and the raw records. [Experiment records](docs/proofs/) · [Evaluation methods](docs/eval/)

<a id="configuration"></a>
## Default configuration

The default build provides address registration, supported PTX memory-access rewriting, coverage checks, the two modes Timing / Capacity, and the MQSim reference path plus the GPU-local fast path. The options below control additional components; whether a feature has been validated on a GPU should be judged from the corresponding module documentation.

| Option | Default | Purpose |
|---|---|---|
| `HBFSIM_ENABLE_CUDA` | `ON` | CUDA instrumentation and runtime components |
| `HBFSIM_ENABLE_MQSIM` | `ON` | MQSim host service |
| `HBFSIM_ENABLE_UCIE` | `OFF` | UCIe backend for multiple HBF devices |
| `HBFSIM_ENABLE_LLM_TESTS` | `OFF` | llama.cpp and vLLM integration tests |
| `HBFSIM_ENABLE_SASS_LIFTER` | `OFF` | Build the SASS-to-PTX lifter for modules without PTX |
| `HBFSIM_ENABLE_THERMAL` | `ON` | Link the thermal observer and default derating policy into the daemon (reference/MQSim path only; default parameters uncalibrated) |
| `HBFSIM_ENABLE_EVAL_TOOLS` | `OFF` | Offline evaluation, prefetch-sensitivity model, and replay tools |
| `HBFSIM_ENABLE_TIMING_FUTURES` | `OFF` | Experimental dependency-point waiting path; requires CUDA 13 and `sm_120` |

For how the options are passed, all [run-time options](docs/reference/configuration-details.md#run-time-options) with their defaults, the profiles, and the current implementation scope, see [Configuration details](docs/reference/configuration-details.md).

<a id="integration"></a>
## Integrating an application

Requires native Linux, CMake ≥ 3.25, Ninja, a compiler with C++20 support, OpenSSL, Python 3, and Git. The GPU components require CUDA ≥ 12.8; for the additional requirements of specific experimental paths, see [Default configuration](#configuration). For the complete environment setup, see the [RTX 5090 build documentation](docs/build/rtx-5090-environment.md).

### Build the GPU components and connect an application

The following commands use a separate build directory; replace the CUDA path with the actual installation location on your machine.

```bash
HBFSIM_BUILD_DIR="$PWD/build-gpu" \
HBFSIM_ENABLE_CUDA=ON \
HBFSIM_CUDA_ROOT=/usr/local/cuda-12.8 \
  ./scripts/bootstrap.sh

cmake --build build-gpu -j"$(nproc)"
```

The separate experimental device-future path needs CUDA 13 and `sm_120`; enable it by reconfiguring the same directory with `cmake -S . -B build-gpu -DHBFSIM_ENABLE_TIMING_FUTURES=ON` and building again. [`scripts/ci/check_clean_build.sh`](scripts/ci/check_clean_build.sh) runs the Quick start, the build above and this reconfigured build on a fresh clone of one commit.

An application registers the addresses to be modeled through the [C API](include/hbfsim/api.h), for example registering a span of allocated GPU memory as a Timing range:

```cpp
const hbfsim_range_options range{
    .mode = HBFSIM_RANGE_MODE_TIMING,
    .permissions = HBFSIM_RANGE_READ_WRITE,
    .cache_policy = HBFSIM_CACHE_POLICY_NONE,
    .stream_id = 0,
};
if (hbfsim_register_device(context, data, options.bytes,
                           &range) != HBFSIM_OK) {
    fail("hbfsim_register_device failed");
}
```

The snippet is taken from the [CUDA microbenchmark](benchmarks/cuda/hbf_microbench.cu). **Registering addresses and rewriting kernels are two separate steps: calling the C API alone does not perform instrumentation automatically.** Use `scripts/run_with_bpftime.sh -- command [args ...]` to start an application that has completed registration, and set `HBFSIM_BUILD_DIR` to the build directory in use.

For existing inference frameworks, start from the corresponding adapter: [vLLM Timing](adapters/vllm/README.md), [llama.cpp](adapters/llama_cpp/); [vLLM Capacity](adapters/vllm_capacity/) is an offline capacity trace replay tool and does not load vLLM. Environment requirements and commands for the model and SASS research paths stay in their own documents, to avoid mixing them with the basic build. If you run into problems, see the [troubleshooting notes](docs/troubleshooting.md).

<a id="examples"></a>
## Examples and validation

The public validation of HBFSim covers integration with real inference frameworks, weight registration and consumer binding, logical capacity beyond GPU memory, timing calibration, the fast path, and thermal behavior. **The experiments listed below are representative; they are not all of the project's tests or all of its use cases.** For more run records, see [proofs](docs/proofs/), [OLMoE validation](docs/hbfsim-supported-weights/README.md), and the [reproduction packages](reproduction/).

| Scenario | Representative result | Record |
|---|---|---|
| **Real vLLM inference** | vLLM 0.15.1 serves Qwen3-30B-A3B; modeled latency is injected within the registered region, and the output token IDs match the baseline | [vLLM experiment](docs/proofs/2026-08-11-vllm-exact-live-delay.md) |
| **OLMoE weight integration** | The native PTX path registers 98 supported storages; with SASS recovery, all 147 deduplicated weight storages are registered, and consumer binding and fixed-request validation are completed | [Native PTX](docs/hbfsim-supported-weights/RESULTS.md) · [SASS reproduction package](reproduction/sass-final147-20260926/README.md) |
| **Logical capacity beyond GPU memory** | A 110 GiB logical address range with a 2 GiB GPU page cache; all 128 sparse accesses completed, and the checksum matches the baseline | [Capacity experiment](docs/proofs/2026-08-11-hybrid-complete.md) |
| **Timing calibration** | The six calibration points at 1, 4, 16, 64, 256, and 512 contiguous 4 KiB pages match exactly; the match is a consistency check on fitted points | [Calibration experiment](docs/proofs/2026-08-11-cd8p-vmem-tuning.md) |
| **Simulator fast path** | On the same deterministic Qwen3-30B case, the reference path takes 44.469 s and the fast path takes 2.014352 s; wall-clock time drops to about 1/22, and the outputs match | [Path comparison](docs/proofs/2026-08-11-hybrid-complete.md) |
| **Temperature sensitivity** | The same BF16 matrix multiply reaches 379.117 / 348.427 TFLOP/s in the cold and hot machine states; measured GPU compute throughput drops by 8.10% | [Thermal behavior experiment](docs/proofs/2026-08-10-live-gpu-cd8p-thermal.md) |

Use each result within the scope of its experiment: **the fast-path speedup is a ratio of the wall-clock times of two simulated runs; 110 GiB is a sparse logical-capacity validation; the temperature experiment measures the GPU's own downclocking.** None of the three results is measured performance of an HBF device.

<details>
<summary>Expand experiment configuration, coverage scope, and reproduction notes</summary>

**Experiment hardware.** Except for the OLMoE weight experiment, which ran on an RTX 5090, the other GPU results in the table above come from an NVIDIA RTX PRO 6000 Blackwell Server Edition with driver 595.84. The GDDR7 memory of the RTX PRO 6000 plays the role of the HBM tier of the modeled system in the experiments and is not real HBM. [Environment record](docs/eval/capacity_qwen3_30b_a3b.md)

**vLLM.** The listed Qwen3-30B experiment registers the first 16,384 bytes of `model.layers.0.mlp.experts.w13_weight`. Of 2,304 `fused_moe_kernel` launches, 24 were modeled launches, and 4 Triton kernel variants were bound. The vLLM experiment validates online injection within the specified region and the consistency of the output, and is not equivalent to HBF timing coverage of the whole model. [Record](docs/proofs/2026-08-11-vllm-exact-live-delay.md)

**OLMoE.** The native PTX path registers 98 storages totaling 13,091,213,312 bytes; the remaining 49 storages stay on the native path. The SASS path registers all 147 deduplicated storages totaling 13,838,323,712 bytes, and both fixed short requests return `[[70, 13]]`. Complete registration does not mean that the short requests accessed every byte or every expert, nor does complete registration represent general coverage of arbitrary models and kernels. The full 98-storage experiment has not yet been rerun in full with the rebuilt components, which have been validated on an 8-storage representative case; the final147 reproduction package has not yet completed a clean rebuild or a cross-machine GPU reproduction. [Source rebuild record](docs/hbfsim-supported-weights/REBUILT_SOURCE_VALIDATION.md) · [final147 report](reproduction/sass-final147-20260926/evidence-tree/rebuttal_20260921/sass-lifter-20260924/reports/final147-20260926-v1/REPORT.md)

**Capacity.** The 110 GiB logical range ran on a GPU that reports 97,887 MiB of memory; the checksum of the 128 accesses is `14245581564465502923`, and there were 0 unsafe launches. The capacity experiment did not physically read the entire 110 GiB and did not go through the eviction path. [Record](docs/proofs/2026-08-11-hybrid-complete.md)

**Calibration.** `cd8p-vmem-p50` comes from the complete vmem software path on a Dell CD8P NVMe SSD, including overheads such as page faults and the driver; `cd8p-vmem-p50` is neither an HBF measurement nor raw NAND latency. All six breakpoints took part in the fit; held-out validation and a fast/reference consistency comparison on the same input are still in the [validation plan](TODO.md#validation).

**Thermal behavior.** The -8.10% in the table above comes from a comparison of cold and hot exclusive matrix-multiply runs; another experiment, with a matrix multiply running concurrently with fio, gave -3.72%, and the thermal configuration uses the -3.72% figure. The -8.10% and -3.72% figures correspond to different run conditions and should not substitute for each other. [Related record](docs/proofs/2026-08-11-hybrid-complete.md)

**End-to-end performance.** The table reports simulator run times. It does not break down prefill, decode or time per output token. [Evaluation scope](docs/eval/capacity_qwen3_30b_a3b.md)

</details>

<a id="roadmap"></a>
## Roadmap

This section keeps only the feature milestones that affect usage and research capability; for detailed acceptance criteria, see [TODO.md](TODO.md). For release, documentation cleanup, and repository maintenance records, see the [release notes](docs/releases/v0.1.1.md).

### Done

- [x] **GPU memory-access integration and capacity tier:** explicit address registration, automatic PTX rewriting, launch coverage checks, and the two modes Timing / Capacity.
- [x] **Online media modeling:** the MQSim reference path, the GPU-local fast path, and the hybrid mode, plus the optional EQ3 thermal and maintenance module.
- [x] **Inference framework and weight integration:** vLLM and llama.cpp adapters; 98-storage validation of OLMoE on native PTX and 147-storage fixed-request validation on the optional SASS path.
- [x] **Extension to multiple HBF devices:** the UCIe interface, independent MQSim workers, page striping, and request coalescing.
- [x] **Waiting and compatibility improvements:** the experimental implementation of dependency-point waiting with RTX 5090 semantics checks; fixes for PTX target compatibility and for several groups of timing and instrumentation defects.

### In progress

- [ ] **Fix write and eviction semantics:** model writes in 4 KiB program units, respect the sequential programming constraint, and fix the frame lifetime race.
- [ ] **Improve media data reuse:** introduce a page buffer and cross-warp page-residency filtering, so that repeated accesses are not counted repeatedly as media reads.
- [ ] **[Extend the UCIe backend](TODO.md#modeling-stacks-links-and-topology)** to support more configurations and compare capacity and bandwidth across stack counts.

<a id="documentation"></a>
## Documentation and code guide

| Goal | Entry point |
|---|---|
| Build, run, and troubleshoot | [Build environment](docs/build/rtx-5090-environment.md) · [Troubleshooting](docs/troubleshooting.md) |
| Understand the internal implementation | [Documentation index](docs/README.md) · [Subsystem reading guide](docs/skills/) |
| Run and reproduce experiments | [Experiment records](docs/proofs/) · [Evaluation runbooks](docs/eval/) · [Reproduction packages](reproduction/) |
| Use extension modules | [UCIe / multiple HBF devices](docs/ucie/README.md) · [EQ3](docs/eq3_thermal/README.md) · [SASS recovery](tools/sass_runtime/README.md) |
| View plans and releases | [TODO](TODO.md) · [v1.1](docs/releases/v1.1.0.md) · [v1.0.0](docs/releases/v1.0.0.md) · [v0.1.1](docs/releases/v0.1.1.md) |

Historical documents, logs, and input examples use public copies with normalized paths; for how to fill in paths and verify the copies, see [PUBLIC_COPY_NOTICE.md](PUBLIC_COPY_NOTICE.md).

<details>
<summary>Repository structure</summary>

```text
HBFSim/
├── src/             # CUDA runtime, PTX pass, capacity service, timing and thermal models
├── include/hbfsim/  # public C API and host / device interfaces
├── adapters/        # vLLM and llama.cpp adapters, offline capacity trace replay
├── benchmarks/      # CUDA, MQSim, UCIe and offline evaluation benchmarks
├── configs/         # profiles, thermal configs, sweep parameters and JSON Schemas
├── scripts/         # build, run entry points, evaluation and calibration tools
├── tests/           # CPU / GPU tests and PTX fixtures
├── tools/           # SASS recovery, native PTX reproduction and thermal tools
├── experiments/     # EQ3 system thermal, rate and maintenance experiments
├── reproduction/    # fixed-experiment reproduction packages and acceptance records
├── third_party/     # pinned bpftime and MQSim
├── patches/         # patches for external dependencies
├── cmake/           # dependency builds, version pinning and PTX embedding
└── docs/            # design, experiment, specification, build and troubleshooting docs
```

`paper/` is unrelated to building and testing; bootstrap initializes only the two build dependencies bpftime and MQSim.

</details>

<a id="citation"></a>
## Paper and citation

[HBFSim: Fast and Faithful Simulation of High-Bandwidth Flash Under Real GPU Execution](https://arxiv.org/abs/2609.09800)

```bibtex
@article{hu2026hbfsim,
  title   = {HBFSim: Fast and Faithful Simulation of High-Bandwidth Flash Under Real GPU Execution},
  author  = {Hu, Yanpeng and Yang, Yiwei and Zhu, Yuanwu and Zheng, Yusheng and Quinn, Andi and Zhang, Wei},
  journal = {arXiv preprint arXiv:2609.09800},
  year    = {2026}
}
```

The repository also provides [CITATION.cff](CITATION.cff), so a citation can be obtained through GitHub's "Cite this repository".

<a id="contributing"></a>
## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution guide. When submitting performance or correctness results, please also provide reproducible commands, the environment, the profile, coverage records, and raw output, and state clearly whether each number is modeled time or wall-clock time.

Usage questions can be discussed in [Q&A](https://github.com/SlugLab/HBFSim/discussions/new?category=q-a); bug reports use the [issue template](https://github.com/SlugLab/HBFSim/issues/new?template=bug_report.yml), and code contributions use the [PR template](.github/pull_request_template.md). Participants are asked to follow the [code of conduct](CODE_OF_CONDUCT.md).

<a id="acknowledgements"></a>
## License and acknowledgements

HBFSim is licensed under the [Apache License 2.0](LICENSE).

We thank **bpftime / eGPU** for providing the foundation for GPU interception and PTX instrumentation, and **MQSim from the ETH Zurich SAFARI Research Group** for providing the flash media model. bpftime and MQSim are kept as pinned-version dependencies, and each follows its upstream license.

We thank the contributors of [hetGPU](https://github.com/vickiegpt/Concordia) for providing the SASS→PTX recovery pipeline, which allows selected precompiled NVIDIA kernels to enter the memory-access instrumentation flow of HBFSim. hetGPU is derived from ZLUDA and is licensed under Apache-2.0 or MIT.
