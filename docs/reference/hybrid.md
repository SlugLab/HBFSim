# Hybrid timing

Hybrid sends a configurable share of HBF timing requests to Comprehensive
(online MQSim). The GPU handles the remaining requests with the Fast helper.
Each request executes one of the two paths.

## Run a small check

Use a CUDA build with MQSim and bpftime. Set `HBFSIM_BUILD_DIR` and
`HBFSIM_BPFTIME_BUILD_DIR` to the two build directories.

```sh
python3 scripts/run_microbench.py --quick \
    --profile configs/profiles/arch/a3-single.json \
    --comprehensive-ratio 0.1 --hybrid-seed 42 --output /tmp/hbf-mix.json
```

This adds a Hybrid case to the baseline and Fast runs. Inspect the Hybrid
case's `requests` object. For timing reads, `reference`, `submitted` and
`completed` should agree. Compute the observed share as
`reference / (fast + reference)`.

## Run an application

Append these options to the [vLLM timing command](../../adapters/vllm/README.md).

```sh
--placement h --hbf-timing-model hybrid --comprehensive-ratio 0.10 --hybrid-seed 42
```

The vLLM runner and its automatic workflow accept `--hbf-timing-model`.
The llama.cpp runner uses `--timing-model`. Both accept `fast`, `hybrid`
and `comprehensive` (also spelled `reference`). The automatic workflow and
llama.cpp use an explicit `--profile`. Use the [single HBF device](../../configs/profiles/arch/a3-single.json)
for Hybrid and Comprehensive. It matches the capacity, page size, read
latency and aggregate bandwidth of Fast's [HBF-only profile](../../configs/profiles/arch/a3.json).
The other four placements use the GPU's architecture pools and require Fast.

For C and C++ applications, set `options.mode = HBFSIM_MODEL_HYBRID` and
configure the environment before creating the context and preparing PTX.

```sh
export HBFSIM_FAST_IMPL=helper
export HBFSIM_COMPREHENSIVE_RATIO=0.10
export HBFSIM_HYBRID_SEED=42
```

Read `fast_requests` and `reference_requests` with `hbfsim_get_stats`.
Unset the ratio and seed before creating a pure Fast or Comprehensive context.

## Merge repeated pages of a launch

By default every warp that touches a page sends its own request. Large kernels
read a page with many warps, so a run over whole models repeats most requests.

```sh
export HBFSIM_COMPREHENSIVE_MERGE=launch_page
```

With this setting the first warp that reads a page in a kernel launch sends the
request, warps that need the page before it is ready wait for the same request,
and later warps of the launch continue at once. Fast treats a page the same
way. Hybrid then applies its ratio to the merged requests. The setting is read
when the context is created and uses 16 MiB of GPU memory. A page whose table
set is full, a write and a capacity range are sent separately.

## Device time without the cost of the host

A Comprehensive run answers every request on the host, so its wall time contains the time of
the simulation. Two settings separate them.

```sh
export HBFSIM_COMPREHENSIVE_CLOCK=scaled   # and "time_scale": 5000 in the profile
```

The modeled device now runs `time_scale` times slower than the GPU. MQSim receives arrival
times divided by the scale, the GPU waits the modeled time multiplied by it, and MQSim never
runs past the time the GPU has reached. The host has `time_scale` times longer to answer.
The time that HBF adds to a kernel is (Comprehensive - Zero) / `time_scale`.

Choose the scale so that the largest burst of requests reaches the host in a small part of a
scaled read. The daemon writes `comprehensive-report.json` with the array reads, the
requests that arrived after MQSim had passed their time, and the largest such delay in device
time. Double the scale to check a result. Kernels run for seconds, so raise
`request_timeout_ns`. A slot of the request ring
is free again when its warp has the data, and slots are used in order, so one slow read can
hold back later requests. Give `ring_capacity` as many entries as a launch has requests, up
to 1,048,576 (256 MiB of host memory). Every load waits for its data
in this path, and the kernel's own work counts at full speed only through the Native run.

## Predict the time on a slow device

By default (`HBFSIM_COMPREHENSIVE_CLOCK` unset or `free`) the daemon runs MQSim until it is idle
at every poll. MQSim's clock then leads the GPU's, a read that comes later starts at that later
time, and a queue in front of the device is lost. The host needs microseconds per read, far
longer than HBF needs per page, so such a run measures the time of the simulation, not of HBF.

For a device slower than the host, such as a drive read through page faults, set

```sh
export HBFSIM_COMPREHENSIVE_CLOCK=live     # "time_scale": 1
```

MQSim now stays with the GPU's clock and the kernel time is the prediction. The daemon may run
`HBFSIM_COMPREHENSIVE_LOOKAHEAD_NS` (default 20,000) ahead, so that a completion reaches the GPU
before its time. A read that arrives in between keeps its full latency. The device must need
longer per read than MQSim (up to about 7 us on a server core); otherwise use `scaled`.

## What the ratio counts

The ratio applies to service requests from timing ranges after warp grouping.
A warp touching two pages can issue two requests. The ratio counts neither
kernels nor bytes. A ratio of 0 selects the Fast helper for every request.
A ratio of 1 sends every request to the host. Fast's architecture profiles
can instead merge repeated pages across an entire launch.

The runtime rounds the fraction to parts per million. The optional unsigned
32-bit seed (default 0) sets the initial phase. The device assigns consecutive
tickets within each context. For any run of N consecutive tickets, the
Comprehensive count differs from N times the rounded ratio by less than one.
Parallel scheduling can change which addresses receive those tickets.

An explicit ratio takes effect on the first request. Without one, the profile
retains its original `reference_warmup_requests` and `reference_sample_rate`
hash sampling. Capacity ranges continue to use the host service.
