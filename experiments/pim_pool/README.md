# MoE expert commands in HBFSim

Use the experimental command path to estimate how much weight traffic stays
inside an HBF pool and how long a GPU group waits for a partial expert result.
For GPU loads that fetch pages, use the [FAST shared link](../../docs/perf/shared-hbf-pool.md).

In the Qwen3-30B-A3B profile the pool owns the first 384 intermediate
coordinates of each routed expert. Each coordinate uses matching gate and up
rows and the corresponding down column. The local GPUs compute the other 384
coordinates. Both sides apply the router coefficients. The GPU group adds
the pool result once, after reducing local contributions.

```text
one or eight logical GPU ranks
          | gather inputs
          +---- local expert slices ---- FP32 tree reduction ----+
          |                                                      |
          +---- one command ---- HBF stacks ---- partial sum ----+--> add once --> broadcast
```

The C++ model predicts service time. The optional tensor service also evaluates
the pool slice on a CPU. The application supplies router outputs and runs
attention and the remaining model layers. Enabling the module leaves the CUDA
interceptors, device ABI and MQSim unchanged.

## Build and test

Run these commands from the repository root on Linux with Git, CMake 3.25+,
a C++20 compiler, OpenSSL development files and Python 3. CMake checks the
pinned bpftime commit even in a CPU build. The option defaults to `OFF`.

```sh
git submodule update --init third_party/bpftime
cmake -S . -B build-pim -DHBFSIM_ENABLE_CUDA=OFF -DHBFSIM_ENABLE_MQSIM=OFF -DHBFSIM_ENABLE_PIM_POOL=ON
cmake --build build-pim -j1 --target hbfsim_pim_replay pim_pool_test pim_node_test hbfpim hbfsim_arch_pool_tests
ctest --test-dir build-pim -R '^(pim_pool|pim_node|pim_live|pim_rpc|arch_pool)$' --output-on-failure
export HBFPIM_LIB="$PWD/build-pim/libhbfpim.so"
export PYTHONPATH="$PWD/adapters${PYTHONPATH:+:$PYTHONPATH}"
```

The five CPU tests cover the shared timing primitives, the pool, the GPU
group model, the live adapter and protocol error handling. For a first call,
send two tokens to the same eight experts. No checkpoint is required.

```sh
python3 -B - <<'PY'
from hbfpim import Client

client = Client(ranks=8)
try:
    pool_ns = client.issue(0, [list(range(8))] * 2)
    r = client.last
    assert r["unique"] == 8
    assert r["media_bytes"] == 8 * 3 * 2048 * 384 * 2
    assert r["wire_bytes"] == 2 * (8192 + 32)
    print(pool_ns, r["ready_ns"], r["media_bytes"], r["wire_bytes"])
finally:
    client.close()
PY
```

The two tokens share 37,748,736 bytes of BF16 weight reads. The modeled link
carries 16,448 bytes including both directions. The Python call passes only
expert IDs. The modeled payload includes activations and results. Use
`collective_bytes` for intra-host traffic and `local_bytes` for local weight reads.

## Replay a trace

The following synthetic smoke test creates a fresh output directory. The
three durations are illustrative inputs in ns. Replace both files with
matching routing and timing data for a workload comparison.

```sh
replay="$PWD/build-pim/hbfsim_pim_replay"
out=$(mktemp -d)
(
  cd "$out" || exit 1
  python3 - <<'PY'
import csv
import random

rng = random.Random(2312)
with open("routes.csv", "w", newline="") as routes, open("gpu.txt", "w") as gpu:
    writer = csv.writer(routes)
    writer.writerow(["step", "layer", "row"] + [f"e{i}" for i in range(8)])
    for layer in range(48):
        print(60000, 60000, 120000, file=gpu)
        for row in range(16):
            writer.writerow([0, layer, row] + rng.sample(range(128), 8))
PY
  "$replay" routes.csv gpu.txt >replay.csv || exit 1
  wc -l replay.csv layers.csv mixed.csv pool_ns.txt weight_ns.txt
)
echo "$out"
```

The example prints line counts of 206, 49, 7, 48 and 48 respectively, followed by the output directory. The CSV counts include a header.

| Output | Scope |
|---|---|
| `replay.csv` | `qwen-service` uses all supplied steps. `qwen-local` uses the first step and GPU durations. The `k31-*` scenarios use generated routes. |
| `layers.csv` | First step, one row per layer. `bytes` counts physical reads, `rx` and `tx` count request and reply bytes. |
| `pool_ns.txt`, `weight_ns.txt` | First step, 48 lines each. Compare pool service with the modeled time to ship the selected weight slices over the link. |
| `mixed.csv` | Synthetic decode and prefill sharing a pool, independent of the supplied trace. |

The driver expects the B16 fixture with header step,layer,row,e0,...,e7 and contiguous zero-based indices. Each layer has sixteen rows with eight distinct expert IDs from 0 to 127. GPU input has 48 lines, each with three whitespace-separated durations in ns for the first half, second half and full batch. The driver writes pool_ns.txt, weight_ns.txt and layers.csv for the first step. Use a fresh output directory. The API accepts other dimensions through Config. Synthetic examples use seed 2312, uniform sampling without replacement per token and a fresh stream per batch size.

## Timing assumptions

A Pool owns stack tails, full-duplex links and separate fanout and reduction tails. Each issue describes one routed layer with one immutable weight version. Submit commands in arrival order. combine rejects mismatched keys. An expert job reads its aligned gate, up and down slices once. Work scales with routed slots. The replay profile charges 17 bytes per 32 weights, rounds physical reads to pages, and charges one pipeline fill per active stack per tile. Each job overlaps its own arithmetic with media transfer. Input uses two bytes per coordinate and four per route. Internal traffic counts a two-byte input and four-byte partial per routed coordinate. A reduced output costs two bytes per coordinate. Input, fanout, compute, reduction and reply are sequential within a tile. Simultaneous commands may overlap at different resources. A capacity violation rejects the command. SRAM limits bound staged input, intermediate and controller output. They do not model a concrete accumulator microarchitecture.

Placement 0 is static EP. Placement 1 greedily schedules whole experts in descending service time among eligible replicas. Placement 2 also divides hot jobs at the compute crossover, charging extra reads. Groups partition stacks by index modulo groups. Replication across servers and shared replicas both occupy storage. The driver compares isolated pools, shared commands, in-order and merged returns, and observed-gap scheduling. Zero GPU samples limit a row to pool service. Synthetic attention and local durations are sensitivity assumptions. Report each client's finish, avoid counting the two logical halves of whole twice, and interpret unique as the sum of distinct experts per tile. Empty wait fields in private_ping are unavailable.

This PoC assumes perfect control visibility at dispatch, a pipelined media backend, and fixed service rates. It excludes physical NIC transport, routing-controller compute, wear, thermal throttling, activation-function and normalization overhead. Phase decisions model an upper bound on the information available to a coordinating controller. The outputs are workload-specific timing predictions. The replay executable does not inject deadlines into GPU kernels.

Config::limit_power converts an installation budget to a per-stack read cap with equal power sharing. Apply it to the full stack count before partitioning private pools. The power24 fixture uses 1,200 W total, 200 W fixed and 4.5 W logic per stack, with 8.5 pJ per read bit. It holds routes, local work, activation traffic and compute rate identical to jitter24. It is an energy constraint, not a validated cooling model.

mixed.csv uses the 24-stack setup. A B48 decoder requests four steps while another client submits 886 prefill tokens. This service-only trace uses one shared pool, identical seeded rows, independent client dependencies and no GPU delay. Chunk 0 omits prefill. Chunk 1 denotes adaptive dispatch of 32 tokens while decoding is active, then the remainder on receipt of the decoder completion notification. Other values specify fixed prefill chunk sizes. A chunk must finish all layers before the next chunk begins. Input submission wins a simultaneous arrival. Times exclude attention and all other non-pool work.

## Online command path

Use the environment variables from [Build and test](#build-and-test) in every terminal. [Client](../../adapters/hbfpim.py) accepts layers 0–47 and 1–4096 rows. Each row contains eight distinct integer expert IDs in the range 0–127. A Python `hbfpim.Client` has one Node and one Pool. issue(layer, ids) consumes the current router output and returns the time to the pool reply, including input gathering. last["ready_ns"] includes the local TP reduction, one addition of the reply and broadcast. A command advances the node clock to that point. The host model must account separately for attention and the rest of the decoding step. The BF16 profile uses 64 bytes per 32 weights, 1.5 TFLOP/s per stack and a conditional 200 TFLOP/s per GPU. Eight ranks split 384 columns evenly. The W4 profile needs 32-wide alignment. No TP rank gets an independent copy of the NIC.

### Share a route broker

Run `python3 -B adapters/hbfpim.py serve 24783 fifo` in one terminal. Wait for `READY`, then use another terminal for the client.

```sh
python3 -B - <<'PY'
from hbfpim import Remote

client = Remote(24783, 0)
try:
    print(client.issue(0, 0, [list(range(8))]))
finally:
    client.close()
PY
```

The route-only loopback broker shares a simulated pool between clients. FIFO dispatch uses broker arrivals. To use `merge` in place of `fifo`, issue matching model, step and layer requests concurrently from client IDs 0 and 1. A single client will time out. Paired clients share a sequence number: count bytes and work once. The remote queue field is the extra completion time against an empty pool; the local field counts collective rail waits. A client must issue at most one outstanding command per key. This is a trusted test harness, not a network-facing service.

### Compute a partial vector over TCP

Stop the broker before reusing the port. Install PyTorch, NumPy and safetensors. Set `MODEL_ROOT` to a local Qwen3-30B-A3B BF16 snapshot with `model.safetensors.index.json` and all referenced shards. Run `python3 -B adapters/pim_tensor.py 24783 "$MODEL_ROOT"` and wait for `READY`. Both services listen on loopback. Use private SSH forwarding for a second host and restrict access to trusted clients.

In the application, call `ExpertRPC(24783).execute(layer, x, ids, weights)` from [pim_tensor](../../adapters/pim_tensor.py). Reuse the client and call `close()` when finished. For 1–64 tokens, pass BF16 activations shaped `[B, 2048]`, integer IDs and FP32 coefficients both shaped `[B, 8]`. The call returns a partial tensor shaped `[B, 2048]` and modeled `pool_ns`. The caller adds the local contribution.

The separate pim_tensor adapter serves real activations. It accepts only the Qwen3-30B-A3B expert profile, fixed shape per token and monotonically increasing request IDs. Use a verified model checkout. Its BF16 input and FP32 reply differ from the 2-byte reply in route-only timing. It reads gate/up rows and corresponding down columns from the model, computes the partial result in FP32 on CPU and returns actual vectors. CPU execution, TCP time and HBFSim predictions are distinct. The functional server serializes execution. It neither enforces model-time deadlines on the wall clock nor implements the command-only broker's paired optimization.
