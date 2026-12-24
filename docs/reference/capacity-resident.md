# Models larger than GPU memory: the resident capacity space

A read-only file of any size becomes a range of device addresses. A bounded
pool of HBM frames is mapped at the addresses the next launches read. Kernels
run unmodified at the logical addresses, and HBFSim charges the range like
registered device memory.

[Capacity ranges on the FAST path](capacity-fast.md) solve the case where
nobody knows in advance which pages a kernel reads: every load is translated
through a page table on the GPU and a miss asks the host. The resident space
is for callers that do know. In a mixture-of-experts layer the router's
result names the experts that the next two `fused_moe` kernels read.

| | capacity range (`hbfsim_map_file`) | resident space (`hbfsim_space_open`) |
|---|---|---|
| which pages | any, found by the kernel | named by the caller before the launch |
| address translation in the kernel | page table, 20 to 30 more registers | none |
| unit of a frame | one modeled page (4 KiB) | one chunk (2 MiB, the CUDA allocation granularity) |
| fill | one page per miss | 16 reader threads, chunks copied in parallel |
| a read of a page that is not resident | waits for the host | faults (CUDA error 700), never wrong data |
| a store | not translated, faults | faults: logical addresses are mapped read-only |

Code: [`include/hbfsim/resident_space.hpp`](../../include/hbfsim/resident_space.hpp)
(which chunk is in which frame, least recently requested first),
[`src/cuda_runtime/resident_space.cpp`](../../src/cuda_runtime/resident_space.cpp)
(mapping and fills), the `hbfsim_space_*` functions in
[`include/hbfsim/api.h`](../../include/hbfsim/api.h). Tests: `resident_space` (CPU),
`resident_space_live` (GPU).

## Use

1. `hbfsim_space_open` reserves the addresses and allocates the frames.
2. `hbfsim_register_device(context, base, bytes, ...)` registers the whole space
   for timing, although only a part of it has memory behind it.
3. Before a launch, `hbfsim_space_ensure` makes every chunk of the given byte
   spans resident at once. It waits for the CUDA context before it replaces a
   chunk (`HBFSIM_SPACE_DRAINED` skips the wait when the caller has done so).
   A request larger than the frame pool changes nothing and fails.

The space does not belong to a context: sessions with different profiles can
be opened and closed over the same resident frames.

## Frames are not the modeled HBM

The frames only make the program run. What the modeled system keeps in HBM is
set per page: `hbfsim_fast_page_states` returns the page-state array of the
context, and between launches the caller stores `HBFSIM_PAGE_IN_HBM` for a page
that the modeled system has in HBM and 0 for one it reads from HBF. A run
with 4 GiB of frames and one with 64 GiB of frames charge the same pages.

## vLLM

[`adapters/vllm/resident_experts.py`](../../adapters/vllm/resident_experts.py) puts
the routed experts of a mixture-of-experts model into a space:

- vLLM creates the expert parameters on the `meta` device and never loads them.
  Afterwards they alias the logical addresses.
- Live routing: each layer waits for the router, fills its experts and runs.
  4 GiB of frames are enough for Qwen3-Next-80B-A3B (one layer has 3 GiB of
  experts).
- Known routing: from the routes of an identical earlier run the layer calls are cut
  into segments whose experts fit in the frames together. Between two segments
  the GPU is drained, the clock stops, the frames are filled, and the clock
  continues. Inside a segment vLLM runs with its normal asynchronous launches.

Split the checkpoint first. [`pack_experts.py`](../../benchmarks/capacity/pack_experts.py)
writes `experts.bin` and the other tensors into a new directory:

```bash
python3 benchmarks/capacity/pack_experts.py --model <checkpoint> --output <packed>
```

Then install the experts before the engine is created. This runs with live
routing and 4 GiB of frames. `HBFSIM_VLLM_EXTENSION` names
`libhbfsim_vllm_extension.so`, and `adapters/vllm` is on `PYTHONPATH`:

```python
import pathlib
from resident_experts import ResidentExperts

packed = pathlib.Path("<packed>")
experts = ResidentExperts(packed, frame_bytes=4 << 30)
experts.install()                       # before LLM(...)
from vllm import LLM, SamplingParams
llm = LLM(model=str(packed), dtype="bfloat16", enforce_eager=True)
experts.start()                         # before each batch of requests
print(llm.generate(["Hello"], SamplingParams(temperature=0.0, max_tokens=8)))
```

`experts.start(record=True)` keeps the routes of a batch in `experts.record`.
`segments(routes, experts.experts_per_pool)` turns them into the plan for
`experts.start(plan)`. `hbm_plan`, `step_placement` and
`ResidentExperts.place` choose which experts the modeled system holds in HBM at
each step.

### Wall time and GPU time

The time spent filling frames belongs to the simulator. `experts.clock.active(begin, end)`
returns a wall-clock interval without it. In vLLM's eager mode the host can
need longer to launch the kernels of a decode step than the GPU needs to run
them, so a wait inside one kernel can disappear behind the launch of the next.
Set `experts.gpu = GpuTime()` to hold the GPU at a gate while the host queues
the kernels of a layer and to time the layer with two events on the GPU. Token
sampling is not included. If the host ever waits for the GPU behind a closed
gate, a watchdog opens it and the run fails.

## Limits

- The caller must name everything a launch reads. A missing chunk ends the CUDA context.
- Read-only.
- A chunk is at least 2 MiB. An expert smaller than that shares its chunk.
- Triton asks the driver about the base pointer of a tensor, so the adapter
  keeps the first chunk of a layer's two tensors mapped while the layer runs.
- CUDA graphs are not supported: the adapter fills frames from Python between layers.
