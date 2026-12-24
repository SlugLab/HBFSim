# CUDA graphs

A CUDA graph records the kernels a program launches and runs them again with one
call. vLLM records its decode step this way, which takes the host out of the
time per token. FAST timing works for graphs without any setting: each kernel of
each replay is a launch of its own, with its own page claims, waits and cache
lookups, as if the program had launched it.

The [vLLM launcher](../../adapters/vllm/README.md#decode-with-cuda-graphs)
uses eager execution by default. Pass `--cuda-graphs` to capture the decode
step. If you warm up with native kernels, the launcher records the graph
again after the adapter has bound the rewritten kernels.

## What a session has to do with a graph

A graph holds kernels and arguments, nothing of HBFSim's configuration. Latency,
bandwidth, placement, the zero-injected mode and the registered ranges belong to
the session that is open when the graph is replayed. A program can record a graph
once and replay it in many sessions.

Two things are fixed when a graph is recorded:

- **The kernels.** A graph recorded before HBFSim replaced a kernel contains the
  original, and its replays run the original. For kernels that the bpftime agent
  replaces at launch, the gate refuses such a replay while a session has ranges
  that the kernel reads (`graph_recorded_original_kernel`): record the graph
  again. The vLLM adapter exchanges Triton kernels in Python, where the gate cannot
  see that there is a replacement; the replay then runs unmodeled, and its
  coverage record says `opaque_unmodeled`. Record vLLM's graphs after the adapter
  has bound its kernels.
- **The pool features a kernel was rewritten for** (HBM cache, several stacks, bank
  queues), as for launches: a kernel traps in a session whose pool needs more
  ([fast-timing-modes.md](../perf/fast-timing-modes.md)).

## Launch numbers

HBFSim keys everything it keeps per launch by a number that is unique within the
CUDA context. For a launch by the program this is the PTX register `%gridid`. A
kernel node of an executable graph gets its `%gridid` when the graph is
instantiated and shows the same one at every replay. Without further measures all
replays count as one launch: the first replay claims the pages, later ones find
them claimed and wait for nothing, and the counter of the longest wait keeps
growing.

The launch gate therefore adds one node to a graph while the graph is
instantiated or updated, and takes it out of the program's graph afterwards. All
former root nodes depend on it, so it runs first in every replay. It is a kernel of
one block that reserves as many new numbers as the graph has nodes and writes one
for each node into a table in GPU memory
([graph_launches.hpp](../../include/hbfsim/graph_launches.hpp),
[graph_replay.hpp](../../src/cuda_runtime/graph_replay.hpp)). A rewritten kernel
compares its `%gridid` with the largest one that a graph node has, which stands in
constant memory. A launch by the program is above it and is done. A graph node
reads its number from the table, through the L1 cache.

CUDA starts a replay of an executable graph only after the previous one has
ended, on whatever stream. The numbers of a replay therefore stay valid while its
kernels run, also when several graphs, or a graph and the program's own launches,
run at the same time.

Numbers of graph launches come from the upper half of the 32-bit range. They start
again after 2^31 node launches, about four hours of vLLM decode steps without a
pause; the numbering node then clears what depends on their order.

The gate finds the `%gridid`'s of the nodes by launching a kernel that reads its own
before and after the instantiation. At the first graph of a context it also replays
a small graph twice and checks that the driver behaves as described. If it does not,
graphs with rewritten kernels are refused on registered ranges, not modeled wrongly.

## Admission

A launch that is recorded passes the gate like any other and is refused for the
same reasons. In addition the gate reads all kernel nodes and their arguments, also
in child graphs, when a graph is instantiated by `cudaGraphInstantiate*` or
`cuGraphInstantiate*`. It decides on each kernel by the rules for launches. A graph
with a refused kernel is not instantiated (`cudaErrorNotSupported`).

Ranges and sessions can change after that. At a replay the gate compares one
counter; if a range, module or session has changed since its last decision on the
graph, or a node was given other arguments, it inspects all kernels again. A graph
that was recorded without a session is thus refused in a session where it would
break a rule, and runs again afterwards.

Refused on registered ranges, with `graph_not_supported` and the reason in
`operation`, if the graph contains a kernel that would be modeled:

| `operation` | case |
|---|---|
| `conditional node` | a node whose kernels may run several times in one replay |
| `graph launched by the GPU` | instantiated for device launch |
| `capacity range` | file-backed ranges; the host brings their pages in before each launch |
| `timing futures` | their trace budget is counted by launch |
| `rewritten kernels came with an update` | `cudaGraphExecUpdate` or `cudaGraphExecKernelNodeSetParams` put rewritten kernels into a graph that had none; instantiate it anew |
| other text | the graph could not be numbered: more than 4,096 live graphs, too many nodes, no GPU memory for the table (8 MB) |

A graph made through an interface the gate does not see (a statically linked CUDA
runtime) is refused while ranges are registered: `graph_not_seen_when_instantiated`.

## Prefetches and the shared link

`hbfsim_prefetch_async` and the calls for routed rows enqueue a kernel on the given
stream. On a stream that is being recorded the prefetch becomes a node of the graph,
with the address, the row table and the pointer to the routing result it was called
with, and is issued at every replay. Which rows it fetches is read from the routing
result at that time. If its matrix is no longer registered at a replay, the replay
is refused (`graph_prefetch_outside_range`).

A choice that the program makes in Python, such as whether to prefetch in a layer at
all, is taken once, when the graph is recorded, and Python code that counts requests
does not run at a replay. Record a graph for each prefetch policy.

Kernels of a graph ask the host of a [shared link](../perf/shared-hbf-pool.md) as
launched kernels do.

## Coverage records

Recorded launches and replays have three more fields in the coverage file:

| `graph` | record of |
|---|---|
| `capture` | a launch that was recorded and did not run, or a refused instantiation |
| `launch` | one replay; `graph_kernels` is the number of its kernels, `graph_modeled` how many of them read registered ranges, `module_id` names the graph |

There is one record per replay, not one per kernel. `hbfsim_graph_launches_v1` of the
launch gate returns the graphs instantiated, replays approved, refusals, and replays
of numbered graphs that the GPU has counted.

## Limits

- One GPU driver was tested (595.112, sm_120, CUDA 12.8 and 13.0 runtimes). The check
  at the first graph guards against others.
- With the computed stall and the settle rule a launch uses one of 4,096 slots, chosen
  by its number. Two launches that run at the same time could meet in a slot if one
  comes from a graph and one from the program, or both from graphs on different
  streams (chance about 1 in 4,096 for each such pair). The in-kernel wait does not use
  these slots except behind a shared link.
- Instantiating a graph with rewritten kernels takes the gate's exclusive lock: other
  threads' launches wait for it.

## Tests

- CPU: `graph_launches` (numbers, their end, the table), `gate_graph` (admission at
  recording, instantiation, update and replay; records), `launch_gate_symbols`.
- GPU: `graph_live` compares replays with the same launches by the program: pages,
  waits, hits, evictions and outputs, for the in-kernel wait on four kinds of pool, the
  computed stall and the settle rule; mixed with launches, on two streams, side by side,
  in child graphs, after updates, across sessions with other latencies, across the end
  of the numbers, with a recorded prefetch, on a shared link.
