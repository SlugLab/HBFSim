# Choose where HBF sits

`--placement` selects how HBM and HBF serve a GPU load. Use a name, a short
word or a single letter. The loader records the full name. The profile ID
identifies the JSON file in [configs/profiles/arch](../../configs/profiles/arch).

| Placement | Word | Letter | Profile | What happens on a read |
|---|---|---|---|---|
| `daisy-chain` | `daisy` | `d` | `a1` | HBM caches HBF pages. A miss fills the cache over the HBM interface. |
| `side-by-side` | `side` | `s` | `a2` | HBM and HBF hold different weights. The default split keeps half the selected bytes in HBM. |
| `hbf-only` | `hbf` | `h` | `a3` | Every selected weight resides in the in-package HBF pool. |
| `interleaved` | `interleave` | `i` | `a4-interleaved` | HBM and HBF share TSVs within each stack. Consecutive 4 KiB HBF pages rotate across stacks. |
| `hbf-pool` | `pool` | `p` | `a5-hbf-pool` | Each client has its own HBM cache. Misses use the shared link to an external HBF pool. |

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
Fast sets `HBFSIM_FAST_PROFILE` before rewriting PTX. For HBF-only,
`--placement h --hbf-timing-model hybrid --comprehensive-ratio 0.1`
uses the equivalent single-device profile and sends 10% of requests to
[Comprehensive](hybrid.md). A custom profile must
match the architecture ID. Supply an absolute profile path to an installed
adapter running outside the source tree. Keep the selected profile fixed
throughout a run.

Use full names in saved commands. The v1.1 dedicated-link profile has
been retired. Interleaved stacks model a different organization, so old
timings for that link do not apply. The all-HBM reference and the legacy
NVMe, PCIe and NVLink profiles remain separate controls.

## What the GPU does

In timing mode, the application keeps its tensors in GPU memory. HBFSim
charges the selected addresses according to the profile. For `side-by-side`
and `interleaved`, the vLLM adapter keeps a fixed fraction of selected weights
in HBM (`hbfsim_arch.hbm_budget_fraction`, default 0.5). A tensor can cross
the split. The kernel checks each indexed address, and the adapter registers
distinct CUDA allocations separately.

In `side-by-side`, HBM and HBF occupy separate stacks. In `interleaved`, each
stack combines HBM and HBF on shared through-silicon vias (TSVs), following
[Yin et al., Figure 4(d)](https://arxiv.org/abs/2608.13127v2).
The `a4-interleaved.json` profile maps consecutive 4 KiB HBF pages to eight
stacks in round-robin order. Each stack has 192 GB/s of peak bandwidth.
The model reserves half for HBM traffic (`pools[0].native_tsv_utilization`),
leaving 96 GB/s per stack for HBF. This reservation is independent of the
fraction of weights kept in HBM. The busiest stack determines transfer time.
The default media read latency is 20 µs.
By default HBM reads run at the GPU's own speed and only HBF is held to its
share. With `pools[0].native_traffic` and the resident weights registered as
native storage, HBM pages also take turns on their stack: in a queue of their
own (`reserve`) or in one queue with HBF (`borrow`). They have no flash
latency. These modes need the in-kernel wait. See [pool fields](arch-pools.md).
Interleaved settle requires 4 KiB-aligned bases and whole pages. Use
`HBFSIM_FAST_IMPL=helper` for partial registrations.

`daisy-chain` and `hbf-pool` keep HBM cache tags across launches.
A completed fill can serve another access immediately. An access during a
fill waits for the remaining time. In every placement a kernel waits
[where it first needs a page](../perf/fast-timing-modes.md#the-in-kernel-wait-default)
until the page is ready. `HBFSIM_FAST_CONSUME=slack` (computed stall) and
`settle` apply the delay after the kernel instead.

## Bandwidth and latency

The five profiles start with a 20 µs read latency per 4 KiB page and a
1.536 TB/s aggregate media peak. The table gives the effect of each default
placement. Link bandwidth is payload bandwidth. A round trip adds to the
media service time on a miss.

| Placement | HBF transfer limit | HBM policy |
|---|---|---|
| `d` | 1.536 TB/s, then a 1.536 TB/s fill path with no extra round trip | 16-way CLOCK cache on the HBM interface |
| `s` | 1.536 TB/s on a separate stack | Static residency, independent interface |
| `h` | 1.536 TB/s on the HBF stack | Zero HBM bytes for selected weights |
| `i` | 96 GB/s per stack after reservation, up to 768 GB/s across eight stacks | Static residency, shared TSVs |
| `p` | Shared 48 GB/s link with a 300 ns round trip | Separate 16-way CLOCK cache per client |

On the daisy chain the model charges fills to the HBM interface. For
interleaved stacks, the model reserves a configurable share for HBM.
Neither mode slows native GPU memory instructions in response to HBF traffic.
A page kept in HBM incurs no HBF charge.

To check address mapping after a CUDA build, run
`ctest --test-dir build-deploy -V -R '^settle_live$'`. This test holds the
eight CUDA addresses fixed and changes the logical page stride from one
to eight. It also lowers the bandwidth to expose the busiest stack, then
removes the HBM reservation. With the default peak, media latency dominates
these eight reads.

## Share one link

For `hbf-pool`, run the following in the parent shell before starting two
clients on the same host. Each client needs a separate report directory.

```sh
export HBFSIM_PLACEMENT=hbf-pool
export HBFSIM_SHARED_POOL="$(mktemp -d /dev/shm/hbfsim.XXXXXXXX)/link"
python3 scripts/placement.py --launch
```

Both clients reserve bandwidth in the same [demand queue](../perf/shared-hbf-pool.md).
Their HBM caches remain independent. Use a fresh file for each job and unset
both variables afterward. The deployment check sets up its own single client.
For GPUs on separate hosts, use the [private Unix socket
transport](../perf/shared-hbf-pool.md#gpus-on-separate-hosts) with SSH forwarding.

The runtime recognizes `a5-hbf-pool` by `hbfsim_arch.id`, independently of
the display name. The default pool link carries 48 GB/s of payload and adds
a 300 ns round trip. To model a different link, change `pools[0].link` in a
copy of `a5-hbf-pool.json`.
