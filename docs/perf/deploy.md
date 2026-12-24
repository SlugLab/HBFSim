# Build and check five HBF placements

From a checkout with a CUDA GPU and the dependencies below, run

```bash
./scripts/deploy.sh
```

The script checks the compiler, CUDA toolkit, NVIDIA driver and Python packages,
initializes the pinned bpftime and MQSim submodules, builds patched bpftime and
HBFSim with CUDA and MQSim, then runs CTest and the GPU smoke checks. The default
smoke uses seeded tensors shaped like one Qwen3-30B-A3B expert layer. It needs
no model download. To run just one placement or also check real generation, use

```bash
./scripts/deploy.sh --placement interleaved
./scripts/deploy.sh --qwen /models/Qwen3-30B-A3B
```

## Prerequisites

Use native Linux, Git, CMake 3.25+, Ninja, a C++20 host compiler, OpenSSL,
Clang with BPF support, libbpf and LLVM development files, util-linux
(`flock`), GNU `timeout`, and an NVIDIA driver with `nvidia-smi`.
See the [build instructions](../../README.md#integration) and
[bpftime build script](../../scripts/build_patched_bpftime.sh).
The reference environment uses CUDA 13.0, sm_120 and LLVM 20. Activate a Python
environment with PyTorch, Triton and vLLM before starting. The smoke check calls
vLLM internals and was developed with vLLM 0.15.1 and PyTorch 2.9.1.
For `--qwen`, supply the local model directory with tokenizer and safetensors
and enough VRAM for BF16 weights and the vLLM workspace.

## Selection

| Placement | Word | Letter | Profile | What happens on a read |
|---|---|---|---|---|
| `daisy-chain` | `daisy` | `d` | `a1` | HBM caches HBF pages. A miss fills the cache over the HBM interface. |
| `side-by-side` | `side` | `s` | `a2` | HBM and HBF hold different weights. The default split keeps half the selected bytes in HBM. |
| `hbf-only` | `hbf` | `h` | `a3` | Every selected weight resides in the in-package HBF pool. |
| `interleaved` | `interleave` | `i` | `a4-interleaved` | HBM and HBF share TSVs within each stack. Consecutive 4 KiB HBF pages rotate across stacks. |
| `hbf-pool` | `pool` | `p` | `a5-hbf-pool` | Each client has its own HBM cache. Misses use the shared link to an external HBF pool. |

`--placement` overrides `HBFSIM_PLACEMENT`. Omitting both runs all five.
Profiles live in `configs/profiles/arch/<profile>.json`. To check a name and
its path without launching a GPU workload, run
`python3 scripts/placement.py --placement i`. It resolves to `a4-interleaved.json`. The two static placements,
`side-by-side` and `interleaved`, keep half of the selected weight bytes in HBM
by default. See the [placement guide](../reference/placements.md) for the mapping.
The all-HBM baseline is the native reference. NVMe profiles are calibration
inputs. The smoke test issues GPU loads and requires no physical HBF device.

Each placement uses the default FAST timing: a kernel waits where it first
needs a page. The [timing modes](fast-timing-modes.md) describe it, the
computed stall and the per-access comparison path. For `hbf-pool` the smoke allocates a fresh local pool file
for each control and nominal run. This checks one client. To exercise contention,
give the concurrent clients the same absolute `HBFSIM_SHARED_POOL` path in
a private local directory and select `hbf-pool` in each client. Use a new file for each
independent trial.

## Results and reruns

See [shared-link accounting](shared-hbf-pool.md) for the two-client test.

The script prints the results directory and a pass/fail table, writes
`summary.json` with one entry per placement and workload (e.g.,
`interleaved/k0`), and returns nonzero on a failed check. Inspect each cell's
`run.log` and raw JSON for details. Native runs populate the Triton cache.
Each instrumented run gets a separate copy of that native cache and stages
its own rewritten PTX. The script compares both zero-injected and nominal
outputs with native.

* K0 runs two tokens through the real vLLM `fused_moe` kernel. The first
  launch of each projection starts cold so that the cache profiles incur
  misses. The check compares the projection and final output hashes and
  checks the cold page count against the routed experts. It also checks
  aggregate page service against the profile's read latency, media transfer,
  link transfer and round trip. The exposed stall can be smaller because
  independent requests overlap.
* Qwen generates two tokens from one two-token prompt with seed 0. Expert
  tensors across all layers are eligible for placement. The adapter uses
  partial instrumentation and a native warm-up. The check compares prompt
  and generated token IDs, verifies the actual registered bytes and placement
  policy, and checks the request's wait counters.

The modeled and realized columns show the nominal critical wait and the time
spent waiting on the GPU, both in nanoseconds. The final column gives the
signed difference between nominal and zero-injected elapsed
time in milliseconds, using CUDA events for K0 and generation time for Qwen.
Both controls must read the expected HBF pages. Only the nominal run waits and
reports a stall. The elapsed difference can be negative when cold compilation and host scheduling
take longer in the zero-injected control.
Use these runs to check functionality. Use repeated warm runs for performance
comparisons.

| Environment variable | Default |
| --- | --- |
| `HBFSIM_BUILD_DIR` | `$PWD/build-deploy` when launched from the repository root |
| `HBFSIM_BPFTIME_BUILD_DIR` | `$PWD/build-bpftime-hbfsim` at the repository root |
| `HBFSIM_BUILD_JOBS` | `6` |
| `HBFSIM_CUDA_ROOT` | `/usr/local/cuda-13.0` |
| `HBFSIM_CUDA_ARCHITECTURES` | `120` |
| `HBFSIM_GPU_LOCK` | `$HBFSIM_BUILD_DIR/gpu.lock` |

Use absolute paths. On a shared device, set `HBFSIM_GPU_LOCK` to the same
file for all builds and launchers. CTest acquires its own GPU locks, so run
the script directly. Repeating the command reuses build directories and
creates a fresh `smoke-*` results directory. Use `--reuse-bpftime` to reuse
a matching patched build, or `--smoke-only` to skip both builds and CTest.
Instrumented launches check the bpftime patch-series stamp in either case.
Build products, model weights and run directories stay outside version control.
