# Choose where HBF sits

`--placement` selects how HBM and HBF serve a GPU load. Use a name, a short
word or a single letter. The loader records the full name. The profile ID
identifies the JSON file in [configs/profiles/arch](../../configs/profiles/arch).

| Placement | Word | Letter | Profile | What happens on a read |
|---|---|---|---|---|
| `daisy-chain` | `daisy` | `d` | `a1` | HBM caches HBF pages. A miss fills the cache over the HBM interface. |
| `side-by-side` | `side` | `s` | `a2` | HBM and HBF hold different weights. The default split keeps half the selected bytes in HBM. |
| `hbf-only` | `hbf` | `h` | `a3` | Every selected weight resides in the in-package HBF pool. |
| `cxl-direct` | `direct` | `c` | `a4-cxl` | An HBM miss goes to a dedicated CXL.mem pool. |
| `cxl-pool` | `pool` | `p` | `a5-cxl` | Clients share the bandwidth of a switched CXL.mem pool. |

## Select a placement

From a checkout, inspect the available names and resolve a profile without a GPU.

```sh
python3 scripts/placement.py --list
python3 scripts/placement.py --placement d --name
python3 scripts/placement.py --placement daisy
```

The second command prints `daisy-chain` and the third prints the path to
`a1.json`. A command-line choice overrides `HBFSIM_PLACEMENT`. The
[deployment script](../perf/deploy.md) runs all five when neither is set.

```sh
./scripts/deploy.sh --placement daisy-chain
./scripts/deploy.sh --placement s --qwen /models/Qwen3-30B-A3B
```

Use the same selector in [the vLLM launcher](../../adapters/vllm/run_timing.sh).
It sets `HBFSIM_FAST_PROFILE` before rewriting PTX. A custom profile must
match the architecture ID. Supply an absolute profile path to an installed
adapter running outside the source tree. Keep the selected profile fixed
throughout a run.

For scripts written against the development version, replace positional
letters `a, b, c, d, e` with `daisy-chain, side-by-side, hbf-only,
cxl-direct, cxl-pool` in that order. **The meanings of `c` and `d` changed.**
Use full names in saved commands. The all-HBM reference and the legacy NVMe,
PCIe and NVLink profiles remain separate controls.

## What the GPU does

In timing mode, the application keeps its tensors in GPU memory. HBFSim
charges the selected addresses according to the profile. Side-by-side
placement can split a tensor. The transformed kernel checks the address
of the indexed weight even when the tensor starts in the HBM portion.
The vLLM adapter honors `hbfsim_arch.hbm_budget_fraction` and keeps distinct
CUDA allocations in separate registrations.

Daisy-chain and both CXL placements keep HBM cache tags across launches.
A completed fill can serve another access immediately. An access during a
fill waits for the remaining time. [Computed stall](../perf/fast-timing-modes.md)
is the default for all five placements. `HBFSIM_FAST_CONSUME=settle` also
works for all five. Use `HBFSIM_FAST_CONSUME=wait` only with `side-by-side`
or `hbf-only`. It cannot reserve a link and a linked launch will trap.

## Share one link

For `cxl-pool`, run the following in the parent shell before starting two
clients on the same host. Each client needs a separate report directory.

```sh
export HBFSIM_PLACEMENT=cxl-pool
export HBFSIM_SHARED_POOL="$(mktemp -d /dev/shm/hbfsim.XXXXXXXX)/link"
python3 scripts/placement.py --launch
```

Both clients reserve bandwidth in the same [demand queue](../perf/shared-cxl.md).
Their HBM caches remain independent. Use a fresh file for each job and unset
both variables afterward. The deployment check sets up its own single client.

The runtime uses `hbfsim_arch.id` to recognize a shared pool even if you change the display name.
Both CXL profiles model load/store traffic. Their default payload rate is
48 GB/s, assuming 75% utilization of a 64 GB/s link. The scenario sets the
round trip to 200 ns for direct access and 300 ns through a switch. Change
`pools[0].link` in a copy of the profile to model a different link. These
parameters require no physical CXL device.
