"""Serve a mixture-of-experts model whose routed experts exceed GPU memory.

The routed experts stay in one file (benchmarks/capacity/pack_experts.py). A
resident capacity space (include/hbfsim/resident_space.hpp) gives every expert
a device address, and the experts a layer needs are made resident before its
fused_moe kernels start. Attention, router and all other weights stay in HBM.

Two ways to know what a layer needs:
  live     read the router's result of this layer, then fill (one host
           synchronization per layer)
  staged   the routes of an identical earlier run: fill once per segment, a
           run of consecutive layers whose experts fit in the frames together

Filling frames is work of the simulator, not of the modeled memory. The time
of every fill is taken out of the run: the GPU is drained, the clock stops,
the frames are filled, the clock continues (Clock).

HBM placement of experts is separate from the frames: HbmPlan says which
experts the modeled system holds in HBM at each layer call, and PageStates
writes that into HBFSim's page-state array between engine steps, so that only
the other experts are charged as HBF reads.
"""
from __future__ import annotations

import bisect
import ctypes
import json
import os
import pathlib
import time
from collections import Counter, OrderedDict
from typing import Any, Iterable, Sequence

HBFSIM_SPACE_DRAINED = 1
PAGE_IN_HBM = -1  # HBFSIM_PAGE_IN_HBM as int64


# --- planning (no GPU) -----------------------------------------------------

class Layout:
    """Byte offsets of every routed expert in experts.bin."""

    def __init__(self, meta: dict[str, Any]):
        self.meta = meta
        self.experts = int(meta["experts"])
        self.bytes = int(meta["bytes"])
        self.w13_bytes = int(meta["w13_expert_bytes"])
        self.w2_bytes = int(meta["w2_expert_bytes"])
        self.expert_bytes = self.w13_bytes + self.w2_bytes
        self.layers = sorted(int(x) for x in meta["layers"])

    def spans(self, layer: int, experts: Iterable[int]) -> list[tuple[int, int]]:
        at = self.meta["layers"][str(layer)]
        out = []
        for e in experts:
            out.append((at["w13"] + int(e) * self.w13_bytes, self.w13_bytes))
            out.append((at["w2"] + int(e) * self.w2_bytes, self.w2_bytes))
        return out

    def anchors(self, layer: int) -> list[tuple[int, int]]:
        """The first bytes of the layer's two tensors. Triton asks the driver
        about the pointer it is given, so that address must be mapped even
        when expert 0 is not routed."""
        at = self.meta["layers"][str(layer)]
        return [(at["w13"], 1), (at["w2"], 1)]

    def chunks(self, layer: int, experts: Iterable[int], chunk_bytes: int) -> list[int]:
        out: set[int] = set()
        for offset, size in self.spans(layer, experts):
            out.update(range(offset // chunk_bytes, (offset + size - 1) // chunk_bytes + 1))
        return sorted(out)


Route = tuple[int, tuple[int, ...]]  # (layer, distinct experts), one per MoE layer call


def segments(routes: Sequence[Route], limit: int) -> dict[int, list[tuple[int, int]]]:
    """Greedy cut of the calls: start index -> distinct (layer, expert) pairs of
    the segment, at most 'limit' of them."""
    out: dict[int, list[tuple[int, int]]] = {}
    start, current = 0, set()
    for i, (layer, experts) in enumerate(routes):
        new = {(layer, e) for e in experts}
        if len(new) > limit:
            raise ValueError(f"call {i} needs {len(new)} experts, the frames hold {limit}")
        if len(current | new) > limit:
            out[start] = sorted(current)
            start, current = i, set()
        current |= new
    if routes:
        out[start] = sorted(current)
    return out


def popular(routes: Sequence[Route], count: int) -> list[tuple[int, int]]:
    """The experts read by most layer calls (ties by position)."""
    seen: Counter[tuple[int, int]] = Counter()
    for layer, experts in routes:
        seen.update((layer, e) for e in experts)
    return [k for k, _ in sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))[:count]]


class HbmPlan:
    """What the modeled system keeps in HBM: a fixed set of experts, or the
    ones most recently used (a missing expert is read from HBF by the kernel
    itself and kept). hits[i] are the experts of layer call i found in HBM,
    misses[i] the ones read from HBF.
    """

    def __init__(self, initial: Iterable[tuple[int, int]], routes: Sequence[Route], count: int,
                 policy: str):
        self.policy, self.count = policy, count
        self.initial = list(initial)
        if len(self.initial) > count:
            raise ValueError("more resident experts than the budget")
        self.hits: list[tuple[int, ...]] = []
        self.misses: list[tuple[int, ...]] = []
        held: OrderedDict[tuple[int, int], None] = OrderedDict((k, None) for k in self.initial)
        for layer, experts in routes:
            self.hits.append(tuple(e for e in experts if (layer, e) in held))
            self.misses.append(tuple(e for e in experts if (layer, e) not in held))
            if policy == "static":
                continue
            for e in experts:
                held[layer, e] = None
                held.move_to_end((layer, e))
            while len(held) > count:
                held.popitem(last=False)
        self.final = list(held)


def hbm_plan(policy: str, count: int, warm: Sequence[Route], routes: Sequence[Route]) -> HbmPlan:
    """static: the most popular experts of the warm-up routes. lru: the experts
    most recently used, starting from the state the warm-up routes leave."""
    if policy == "static":
        return HbmPlan(popular(warm, count), routes, count, policy)
    if policy == "lru":
        return HbmPlan(HbmPlan([], warm, count, policy).final, routes, count, policy)
    raise ValueError(policy)


def step_placement(plans: Sequence[HbmPlan], routes: Sequence[Route], layers: int
                   ) -> list[tuple[list[tuple[int, int]], list[tuple[int, int]]]]:
    """Per engine step, the (layer, expert) pairs read from HBM and from HBF
    when step s follows plans[s]. A step calls every layer once, so its whole
    placement can be written before the step starts."""
    if len(routes) != layers * len(plans):
        raise ValueError("one plan per step is needed")
    out = []
    for step, plan in enumerate(plans):
        calls = range(step * layers, (step + 1) * layers)
        if len({routes[i][0] for i in calls}) != layers:
            raise ValueError(f"step {step} does not call every layer once")
        out.append(([(routes[i][0], e) for i in calls for e in plan.hits[i]],
                    [(routes[i][0], e) for i in calls for e in plan.misses[i]]))
    return out


class Clock:
    """Wall time without the pauses."""

    def __init__(self) -> None:
        self.starts: list[float] = []
        self.ends: list[float] = []

    def pause(self, begin: float, end: float) -> None:
        self.starts.append(begin)
        self.ends.append(end)

    def active(self, begin: float, end: float) -> float:
        lo = bisect.bisect_left(self.starts, begin)
        hi = bisect.bisect_right(self.ends, end)
        return (end - begin) - sum(e - s for s, e in zip(self.starts[lo:hi], self.ends[lo:hi]))


class GpuTime:
    """GPU time of each engine step when launches are never the bottleneck.

    vLLM's Python code needs longer to launch the small kernels of a decode
    step than the GPU needs to run them, so in wall time a wait inside a
    kernel can hide behind the launch of the next one. Here the GPU is held
    at a gate while the host launches the kernels up to the next layer
    boundary, then the gate opens and the kernels run back to back, as they do
    from a CUDA graph. The piece is timed with two events on the GPU. A step
    is the sum of its pieces from the model's first kernel to its last (token
    sampling is not included). Frame fills lie between pieces. The prompt step
    keeps its wall time: its linear attention reads sizes back to the host,
    and its kernels are long enough to keep the GPU busy.
    """

    def __init__(self, limit_s: float = 5.0):
        import threading
        import torch
        self.flag = torch.zeros(16, dtype=torch.int32, pin_memory=True)
        self.word = self.flag.numpy()
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.driver.cuStreamWaitValue32_v2.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        self.value, self.start, self.step = 0, None, 0
        self.pieces: list[tuple[int, Any, Any]] = []
        self.limit_s, self.opened, self.stalled = limit_s, 0.0, False
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        # A host wait inside a piece would never return. Open the gate and
        # report the run as unusable.
        while True:
            time.sleep(1.0)
            if self.start is not None and time.perf_counter() - self.opened > self.limit_s:
                self.stalled = True
                import faulthandler
                faulthandler.dump_traceback()  # where the host waits
                self.word[0] = self.value

    def _event(self) -> Any:
        import torch
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def begin(self, step: int) -> None:
        if self.stalled or step == 0:
            return  # take() reports a stall
        import torch
        self.value += 1
        self.opened = time.perf_counter()
        status = self.driver.cuStreamWaitValue32_v2(
            torch.cuda.current_stream().cuda_stream, self.flag.data_ptr(), self.value, 0)
        if status:
            raise RuntimeError(f"cuStreamWaitValue32 failed ({status})")
        self.start, self.step = self._event(), step

    def end(self) -> None:
        if self.start is not None:
            self.pieces.append((self.step, self.start, self._event()))
            self.start = None
            self.word[0] = self.value

    def take(self, steps: int) -> list[float]:
        """Seconds per step since the last call. The GPU must be idle."""
        if self.stalled:
            raise RuntimeError("the host waited for the GPU inside a timed piece")
        out = [0.0] * steps
        for step, a, b in self.pieces:
            out[step] += a.elapsed_time(b) / 1e3
        self.pieces = []
        return out


# --- libhbfsim ---------------------------------------------------------------

class _Span(ctypes.Structure):
    _fields_ = [("offset", ctypes.c_uint64), ("bytes", ctypes.c_uint64)]


class _SpaceOptions(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("io_threads", ctypes.c_uint32),
                ("chunk_bytes", ctypes.c_uint64), ("frame_bytes", ctypes.c_uint64)]


class _SpaceStats(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("read_only", ctypes.c_uint32)] + [
        (n, ctypes.c_uint64) for n in (
            "logical_bytes", "chunk_bytes", "frames", "resident_chunks", "calls", "chunk_requests",
            "chunk_hits", "chunk_fills", "evictions", "failures", "bytes_read", "drain_ns",
            "fill_ns", "map_ns", "total_ns")]


class _PageStates(ctypes.Structure):
    _fields_ = [("page_states", ctypes.c_void_p), ("begin", ctypes.c_uint64),
                ("pages", ctypes.c_uint64), ("page_shift", ctypes.c_uint32),
                ("reserved", ctypes.c_uint32)]


def alias(address: int, size_bytes: int, dtype: Any, shape: Sequence[int]) -> Any:
    """A tensor over device memory torch does not own."""
    import torch
    storage = torch._C._construct_storage_from_data_pointer(
        address, torch.device("cuda", torch.cuda.current_device()), size_bytes)
    stride, n = [], 1
    for extent in reversed(shape):
        stride.append(n)
        n *= extent
    out = torch.empty(0, dtype=dtype, device="cuda")
    return out.set_(storage, 0, tuple(shape), tuple(reversed(stride)))


class Space:
    def __init__(self, path: pathlib.Path, size: int, frame_bytes: int, threads: int = 16,
                 library: str | None = None):
        # The extension holds the same symbols as the timing session, so that
        # hbfsim_register_device knows this space.
        self._lib = ctypes.CDLL(library or os.environ["HBFSIM_VLLM_EXTENSION"])
        self._lib.hbfsim_space_open.argtypes = [
            ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(_SpaceOptions),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        self._lib.hbfsim_space_ensure.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_Span), ctypes.c_size_t, ctypes.c_uint32]
        self._lib.hbfsim_space_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SpaceStats)]
        self._lib.hbfsim_space_close.argtypes = [ctypes.c_void_p]
        self._lib.hbfsim_space_close.restype = None
        options = _SpaceOptions(ctypes.sizeof(_SpaceOptions), threads, 0, frame_bytes)
        self._handle, base = ctypes.c_void_p(), ctypes.c_void_p()
        status = self._lib.hbfsim_space_open(os.fsencode(path), 0, size, ctypes.byref(options),
                                             ctypes.byref(self._handle), ctypes.byref(base))
        if status:
            raise RuntimeError(f"hbfsim_space_open failed ({status})")
        self.base, self.size = int(base.value), size
        self.chunk_bytes = int(self.stats()["chunk_bytes"])

    def ensure(self, spans: Sequence[tuple[int, int]], drained: bool) -> None:
        array = (_Span * len(spans))(*spans)
        status = self._lib.hbfsim_space_ensure(self._handle, array, len(spans),
                                               HBFSIM_SPACE_DRAINED if drained else 0)
        if status:
            raise RuntimeError(f"hbfsim_space_ensure failed ({status})")

    def stats(self) -> dict[str, int]:
        out = _SpaceStats()
        out.struct_size = ctypes.sizeof(out)
        if self._lib.hbfsim_space_get_stats(self._handle, ctypes.byref(out)):
            raise RuntimeError("hbfsim_space_get_stats failed")
        return {n: int(getattr(out, n)) for n, _ in out._fields_[1:]}

    def close(self) -> None:
        if self._handle:
            self._lib.hbfsim_space_close(self._handle)
            self._handle = ctypes.c_void_p()


class PageStates:
    """Writes placements into the page-state array of an open timing session."""

    def __init__(self, session: Any, space: Space, layout: Layout):
        import torch
        library = session._library
        function = library.hbfsim_vllm_session_page_states
        function.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PageStates)]
        view = _PageStates()
        if function(session._handle, ctypes.byref(view)):
            raise RuntimeError("the timing session has no page-state array")
        if view.begin != space.base or view.pages << view.page_shift != space.size:
            raise RuntimeError("the timing session does not cover exactly the capacity space")
        per_chunk = space.chunk_bytes >> view.page_shift
        count = view.pages // per_chunk
        self.words = alias(view.page_states, count * per_chunk * 8, torch.int64, (count, per_chunk))
        self.space, self.layout = space, layout

    def index(self, experts: Iterable[tuple[int, int]]) -> Any:
        import torch
        by_layer: dict[int, list[int]] = {}
        for layer, e in experts:
            by_layer.setdefault(layer, []).append(e)
        chunks = [c for layer, es in by_layer.items()
                  for c in self.layout.chunks(layer, es, self.space.chunk_bytes)]
        return torch.tensor(chunks, dtype=torch.int64, device="cuda") if chunks else None

    def store(self, index: Any, in_hbm: bool) -> None:
        if index is not None:
            self.words.index_fill_(0, index, PAGE_IN_HBM if in_hbm else 0)


# --- vLLM ---------------------------------------------------------------------

class ResidentExperts:
    """Install before LLM(...), then bind(model) is called by the weight loader."""

    def __init__(self, directory: pathlib.Path, frame_bytes: int, library: str | None = None):
        self.directory = pathlib.Path(directory)
        self.layout = Layout(json.loads((self.directory / "experts.json").read_text()))
        self.frame_bytes, self.library = frame_bytes, library
        self.space: Space | None = None
        self.clock = Clock()
        self.record: list[Route] | None = None
        self.plan: dict[int, list[tuple[int, int]]] | None = None
        self.states: PageStates | None = None
        self.placement: list[tuple[Any, Any]] = []
        self.gpu: GpuTime | None = None  # set: time the steps on the GPU
        self.call = 0
        self.layer_of: dict[int, int] = {}

    @property
    def experts_per_pool(self) -> int:
        """Whole experts that fit beside the anchors of every layer."""
        anchors = 2 * len(self.layout.layers) * self.space.chunk_bytes
        return (self.frame_bytes - anchors) // self.layout.expert_bytes

    def install(self) -> None:
        import torch
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod as Method)
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader as Loader

        create, forward, load = Method.create_weights, Method.forward_cuda, Loader.load_model
        weights = Loader.load_weights
        owner = self

        def create_weights(method, layer, *args, **kwargs):
            with torch.device("meta"):
                create(method, layer, *args, **kwargs)

        def load_weights(loader, model, model_config):
            inner = model.load_weights

            def tracked(items):
                loaded = inner(items)
                # The routed experts are served from the space, not loaded.
                return loaded | {n for n, p in model.named_parameters() if p.is_meta}

            model.load_weights = tracked
            try:
                weights(loader, model, model_config)
            finally:
                del model.load_weights

        def load_model(loader, *args, **kwargs):
            model = load(loader, *args, **kwargs)
            owner.bind(model)
            return model

        def forward_cuda(method, layer, x, topk_weights, topk_ids):
            return owner.run(lambda: forward(method, layer, x, topk_weights, topk_ids),
                             layer, topk_ids)

        Method.create_weights = create_weights
        Method.forward_cuda = forward_cuda
        Loader.load_weights = load_weights
        Loader.load_model = load_model

    def bind(self, model: Any) -> None:
        import torch
        layout = self.layout
        self.space = Space(self.directory / "experts.bin", layout.bytes, self.frame_bytes,
                           library=self.library)
        self.watch(model)
        found = 0
        for name, module in model.named_modules():
            if not hasattr(module, "w13_weight"):
                continue
            layer = int(name.split(".layers.")[1].split(".")[0])
            at = layout.meta["layers"][str(layer)]
            for attribute, offset, each in (("w13_weight", at["w13"], layout.w13_bytes),
                                            ("w2_weight", at["w2"], layout.w2_bytes)):
                old = getattr(module, attribute)
                if not old.is_meta or old.numel() * 2 != layout.experts * each:
                    raise RuntimeError(f"{name}.{attribute}: unexpected parameter {tuple(old.shape)}")
                data = alias(self.space.base + offset, layout.experts * each, torch.bfloat16, old.shape)
                setattr(module, attribute, torch.nn.Parameter(data, requires_grad=False))
            self.layer_of[id(module)] = layer
            found += 1
        if found != len(layout.layers):
            raise RuntimeError(f"bound {found} of {len(layout.layers)} layers")

    def watch(self, model: Any) -> None:
        def before(*_: Any) -> None:
            if self.gpu is not None:
                self.gpu.begin(self.call // len(self.layout.layers))

        def after(*_: Any) -> None:
            if self.gpu is not None:
                self.gpu.end()

        model.register_forward_pre_hook(before)
        model.register_forward_hook(after)

    def start(self, plan: dict[int, list[tuple[int, int]]] | None = None, record: bool = False) -> None:
        """Before each request batch. plan None: live routing."""
        self.call, self.plan = 0, plan
        self.record = [] if record else None

    def run(self, kernels: Any, module: Any, topk_ids: Any) -> Any:
        import torch
        layer, index = self.layer_of[id(module)], self.call
        self.call += 1
        gpu = self.gpu  # the placement and the frames are written between two timed pieces
        if gpu is not None:
            gpu.end()
        self.mark(index)
        if self.plan is None:
            experts = torch.unique(topk_ids).tolist()  # waits for the router
            begin = time.perf_counter()
            self.space.ensure(self.layout.anchors(layer) + self.layout.spans(layer, experts), drained=False)
            self.clock.pause(begin, time.perf_counter())
            if self.record is not None:
                self.record.append((layer, tuple(experts)))
        elif index in self.plan:
            torch.cuda.synchronize()
            begin = time.perf_counter()
            by_layer: dict[int, list[int]] = {}
            for at, e in self.plan[index]:
                by_layer.setdefault(at, []).append(e)
            self.space.ensure([s for at, es in by_layer.items()
                               for s in self.layout.anchors(at) + self.layout.spans(at, es)], drained=True)
            self.clock.pause(begin, time.perf_counter())
        if gpu is not None:
            gpu.begin(index // len(self.layout.layers))
        return kernels()

    def mark(self, index: int) -> None:
        """Writes the placement of the step that call 'index' starts. The
        previous step has returned its tokens, so no kernel is running."""
        import torch
        step, first = divmod(index, len(self.layout.layers))
        if first or self.states is None:
            return
        torch.cuda.synchronize()
        begin = time.perf_counter()
        in_hbm, in_hbf = self.placement[step]
        self.states.store(in_hbm, True)
        self.states.store(in_hbf, False)
        torch.cuda.synchronize()
        self.clock.pause(begin, time.perf_counter())

    def place(self, session: Any, steps: Sequence[tuple[list, list]] | None) -> None:
        """The modeled HBM contents of every step of the next batch
        (step_placement) in an open session. None: no session."""
        self.states, self.placement = None, []
        if session is None or steps is None:
            return
        self.states = PageStates(session, self.space, self.layout)
        self.placement = [(self.states.index(a), self.states.index(b)) for a, b in steps]
