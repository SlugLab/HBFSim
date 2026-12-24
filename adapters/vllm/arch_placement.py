"""HBF placement and prefetch hooks for vLLM.

Activated by HBFSIM_PLACEMENT or a per-cell HBFSIM_ARCH_CONFIG JSON file.
Without either setting every function here is a no-op
and hbfsim_loader registers exactly what it registered before.

Config schema v1:
  {"schema_version": 1, "arch": "a0".."nvme-1x100",
   "placement": {"policy": "all" | "static_hot",
                 "hbm_budget_bytes": int | null, "hbm_budget_fraction": float | null,
                 "routing_counts_path": path | null},
   "prefetch": {"policy": "none" | "same_layer" | "next_layer" | "routed_w2" | "early",
                "min_routes": int,
                "lookahead": 0 | 1, "routed_w2": bool, "measure_recall": bool},
   "routing_hook": "none" | "auto" | "select_experts" | "capturer",
   "record_routing": bool, "output_dir": path | null}

Placement:
  all         register every selected weight storage (A3, and A1/A4/NVMe whose
              HBM cache is modeled by the runtime from the profile's hbm_cache)
  static_hot  A2: non-expert weights, then experts in descending routing count,
              stay native ("HBM") until the budget is used; everything else is
              registered as HBF timing ranges.  Without routing counts the
              order is (layer, expert) and the record says so.
Prefetch: after the router of layer l returns top-k ids,
  routed_w2   prefetches selected W2 rows on the GPU at or above min_routes,
  same_layer  prefetches layer l's routed expert slices,
  next_layer  prefetches layer l+1's slices for the same ids (prediction = the
              previous layer's top-k).
  early       routes before attention: layer l's own router weights applied to
              the hidden state that enters the layer (lookahead 1: that enters
              layer l-1) predict its experts, and both weight matrices of the
              predicted experts are prefetched while attention runs.  The real
              router still decides what is computed, so the output does not
              change; what the prediction missed is read on demand, W2 behind
              a prefetch after the router (routed_w2, default true).
              measure_recall counts on the GPU how many routed experts were
              predicted (extra kernels: not for timing runs).
  Calls go to the runtime API  int hbfsim_prefetch_async(void* ptr, size_t bytes,
  cudaStream_t stream)  found by symbol lookup (the launch gate exports it); when
  absent the policy degrades to a no-op and arch-runtime.json records
  API_UNAVAILABLE.
  Expert ids are copied to the host (one sync per MoE layer); controls run with
  the same hook so the cost cancels in nominal - zero-delay differences.
Importing this module does not import torch or vLLM.
"""
from __future__ import annotations

import atexit
import ctypes
import dataclasses
import json
import os
import pathlib
import re
from collections.abc import Callable, Iterable
from typing import Any

import hbfsim_placement as choice

ENV = "HBFSIM_ARCH_CONFIG"
PLACEMENTS = ("all", "static_hot")
HOST_POLICIES = ("none", "same_layer", "next_layer")
PREFETCH_POLICIES = (*HOST_POLICIES, "routed_w2", "early")
ROUTING_HOOKS = ("none", "auto", "select_experts", "capturer")
_EXPERT_ALIAS = re.compile(r"layers\.(\d+)\..*experts\.(w13_weight|w2_weight)$")
_LAYER_MODULE = re.compile(r"layers\.(\d+)\.")
_SESSION: "ArchSession | None" = None


@dataclasses.dataclass(frozen=True)
class Slice:
    layer: int
    expert: int
    kind: str
    address: int
    size: int


def load_config(environ: dict | None = None) -> dict | None:
    environ = os.environ if environ is None else environ
    path = environ.get(ENV)
    option = choice.selected(environ=environ)
    if not path:
        if not option:
            return None
        placement = {"policy": "all"}
        if option in choice.STATIC:
            fraction = choice.hbm_budget_fraction(environ.get("HBFSIM_FAST_PROFILE"))
            placement = {"policy": "static_hot", "hbm_budget_fraction": fraction}
        config = {"schema_version": 1, "arch": choice.PROFILES[option],
                  "placement": placement, "routing_hook": "none"}
        path = "HBFSIM_PLACEMENT"
    else:
        config = json.loads(pathlib.Path(path).read_text())
        if option and config.get("arch") != choice.PROFILES[option]:
            raise ValueError("HBFSIM_ARCH_CONFIG does not match the requested placement")
    if config.get("schema_version") != 1:
        raise ValueError("arch config schema_version must be 1")
    placement = config.setdefault("placement", {"policy": "all"})
    if placement.get("policy") not in PLACEMENTS:
        raise ValueError(f"placement.policy must be one of {PLACEMENTS}")
    prefetch = config.setdefault("prefetch", {"policy": "none"})
    if prefetch.get("policy") not in PREFETCH_POLICIES:
        raise ValueError(f"prefetch.policy must be one of {PREFETCH_POLICIES}")
    if config.setdefault("routing_hook", "auto") not in ROUTING_HOOKS:
        raise ValueError(f"routing_hook must be one of {ROUTING_HOOKS}")
    config.setdefault("record_routing", False)
    config["_path"] = str(path)
    return config


def expert_slices(storages: Iterable[Any]) -> list[Slice]:
    """Per-(layer, expert) byte slices of stacked FusedMoE weights."""
    result = []
    for storage in storages:
        for tensor in storage.tensors:
            match = _EXPERT_ALIAS.search(tensor["name"])
            shape, stride = tensor.get("shape") or [], tensor.get("stride") or []
            if not match or len(shape) < 2 or not stride:
                continue
            element = int(tensor.get("element_size") or 0)
            if element <= 0:
                continue
            step = int(stride[0]) * element
            start = storage.address + int(tensor.get("storage_offset", 0)) * element
            for expert in range(int(shape[0])):
                address = start + expert * step
                if address + step > storage.address + storage.size:
                    raise ValueError(f"expert slice outside storage: {tensor['name']}")
                result.append(Slice(int(match.group(1)), expert, match.group(2), address, step))
    return sorted(result, key=lambda s: (s.layer, s.kind, s.expert))


def prefetch_table(slices: Iterable[Slice]) -> dict[tuple[int, int], list[tuple[int, int]]]:
    table: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for item in slices:
        table.setdefault((item.layer, item.expert), []).append((item.address, item.size))
    return table


def _merge(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for address, size in sorted(r for r in ranges if r[1] > 0):
        if merged and address <= merged[-1][0] + merged[-1][1]:
            end = max(merged[-1][0] + merged[-1][1], address + size)
            merged[-1][1] = end - merged[-1][0]
        else:
            merged.append([address, size])
    return [(a, s) for a, s in merged]


def _subtract_merged(base: tuple[int, int], holes: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    start, end = base[0], base[0] + base[1]
    cursor, result = start, []
    for address, size in holes:
        if address + size <= cursor or address >= end:
            continue
        if address > cursor:
            result.append((cursor, address - cursor))
        cursor = max(cursor, address + size)
    if cursor < end:
        result.append((cursor, end - cursor))
    return result


def _routing_counts(path: str | None) -> dict[tuple[int, int], int] | None:
    if not path:
        return None
    raw = json.loads(pathlib.Path(path).read_text())
    counts = raw.get("counts", raw)
    return {(int(layer), int(expert)): int(value)
            for layer, experts in counts.items() for expert, value in experts.items()}


def plan_static_hot(storages: list[Any], selected: list[tuple[int, int]], budget: int,
                    counts: dict[tuple[int, int], int] | None) -> tuple[list[tuple[int, int]], dict]:
    # The loader can select only a prefix of each storage. Charge the same
    # bytes that would otherwise be registered, even for a partial expert.
    prefixes = dict(selected)
    ordinary = []
    units: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for storage in storages:
        size = prefixes.get(storage.address, 0)
        if not size:
            continue
        if not any(_EXPERT_ALIAS.search(t["name"]) for t in storage.tensors):
            ordinary.append((size, storage.address))
            continue
        end = storage.address + size
        for item in expert_slices([storage]):
            length = min(item.size, end - item.address)
            if length > 0:
                units.setdefault((item.layer, item.expert), []).append((item.address, length))
    left = budget
    resident_ranges: list[tuple[int, int]] = []
    for size, address in sorted(ordinary):
        if size <= left:
            resident_ranges.append((address, size))
            left -= size
    order = sorted(units, key=lambda key: (-(counts or {}).get(key, 0), key))
    resident_experts = []
    for key in order:
        nbytes = sum(size for _, size in units[key])
        if nbytes <= left:
            resident_experts.append(list(key))
            resident_ranges.extend(units[key])
            left -= nbytes
    ranges: list[tuple[int, int]] = []
    merged = _merge(resident_ranges)
    for range_ in selected:
        ranges.extend(_subtract_merged(range_, merged))
    record = {"budget_bytes": budget, "resident_bytes": budget - left,
              "resident_experts": sorted(resident_experts),
              "expert_units": len(units)}
    # cuMemGetAddressRange validates one allocation per registration.
    # _subtract_merged already joins contiguous bytes within each storage.
    return sorted(ranges), record


def _default_prefetch_api() -> Callable[[int, int, int], int] | None:
    libraries: list[Any] = []
    try:
        libraries.append(ctypes.CDLL(None))
    except OSError:
        pass
    extension = os.environ.get("HBFSIM_VLLM_EXTENSION")
    if extension:
        try:
            libraries.append(ctypes.CDLL(extension))
        except OSError:
            pass
    return find_prefetch_api(libraries)


def find_prefetch_api(libraries: Iterable[Any]) -> Callable[[int, int, int], int] | None:
    """Feature detection for the runtime prefetch API hbfsim_prefetch_async."""
    for library in libraries:
        function = getattr(library, "hbfsim_prefetch_async", None)
        if function is None:
            continue
        if hasattr(function, "argtypes"):
            function.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
            function.restype = ctypes.c_int
        return function
    return None


def _ids(value: Any) -> list[int]:
    if hasattr(value, "flatten"):
        value = value.flatten()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [int(v) for v in value]


class PrefetchEngine:
    def __init__(self, table: dict, policy: str, api: Callable | None,
                 stream_getter: Callable[[], int] | None = None):
        if policy not in HOST_POLICIES:
            raise ValueError(f"unknown prefetch policy {policy}")
        self.policy, self.api = policy, api
        self.by_layer: dict[int, dict[int, list[tuple[int, int]]]] = {}
        for (layer, expert), slices in table.items():
            self.by_layer.setdefault(layer, {})[expert] = slices
        self.stream_getter = stream_getter or _current_stream
        self.stats = {"policy": policy, "api_status": "AVAILABLE" if api else "API_UNAVAILABLE",
                      "route_calls": 0, "prefetch_calls": 0, "prefetch_bytes": 0,
                      "api_errors": 0, "skipped_no_api": 0, "missing_slices": 0}

    def on_route(self, layer: int, expert_ids: Any) -> None:
        self.stats["route_calls"] += 1
        if self.policy == "none":
            return
        target = layer if self.policy == "same_layer" else layer + 1
        entries = self.by_layer.get(target)
        if entries is None:
            return
        if self.api is None:
            self.stats["skipped_no_api"] += 1
            return
        stream = self.stream_getter()
        for expert in sorted(set(_ids(expert_ids))):
            slices = entries.get(expert)
            if not slices:
                self.stats["missing_slices"] += 1
                continue
            for address, size in slices:
                status = self.api(address, size, stream)
                self.stats["prefetch_calls"] += 1
                self.stats["prefetch_bytes"] += size
                if status:
                    self.stats["api_errors"] += 1


class RoutedW2:
    """Issue W2 service on the router stream after min_routes input IDs.

    The device deduplicates valid expert IDs and accounts for page fills
    in arch-pool-report.json. The host counts launches without reading IDs.
    """

    def __init__(self, slices: Iterable[Slice], api=None, stream_getter=None, *, min_routes=1):
        if type(min_routes) is not int or min_routes < 1:
            raise ValueError("min_routes must be a positive integer")
        self.min_routes = min_routes
        if api is None:
            api = ctypes.CDLL(None).hbfsim_prefetch_routed_async
            api.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint,
                            ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p]
            api.restype = ctypes.c_int
        self.api = api
        self.stream_getter = stream_getter or _current_stream
        self.rows = _row_matrices(slices, "w2_weight")
        self.stats = {"policy": "routed_w2", "api_status": "AVAILABLE",
                      "min_routes": self.min_routes, "route_calls": 0, "prefetch_calls": 0,
                      "missing_slices": 0, "api_errors": 0, "skipped_no_api": 0}

    def on_route(self, layer: int, ids: Any) -> None:
        self.stats["route_calls"] += 1
        if layer not in self.rows:
            self.stats["missing_slices"] += 1
            return
        if not ids.is_cuda or str(ids.dtype) != "torch.int32" or not ids.is_contiguous():
            raise ValueError("routed_w2 requires contiguous CUDA int32 indices")
        n = ids.numel()
        if n < self.min_routes:
            return
        if n > 0xffffffff:
            raise ValueError("too many route indices")
        status = self.api(*self.rows[layer], ids.data_ptr(), n, self.stream_getter())
        if status:
            self.stats["api_errors"] += 1
            raise RuntimeError(f"routed_w2 launch failed ({status})")
        self.stats["prefetch_calls"] += 1


def _row_matrices(slices: Iterable[Slice], kind: str) -> dict[int, tuple[int, int, int]]:
    """(address, bytes per expert, experts) of each layer's stacked weight."""
    rows: dict[int, tuple[int, int, int]] = {}
    for item in slices:
        if item.kind != kind:
            continue
        base, size, n = rows.get(item.layer, (item.address, item.size, 0))
        if item.expert != n or item.address != base + n * size or item.size != size:
            raise ValueError("prefetch by rows requires contiguous expert weights")
        rows[item.layer] = (base, size, n + 1)
    return rows


class EarlyExperts:
    """Prefetch the experts a layer will probably route to, before its attention.

    The router of layer l reads post_norm(x + attention(x)), where x is the
    hidden state that enters the layer. x alone already decides most of it, so
    router(post_norm(x)) predicts the experts one attention earlier. The norm
    divides each token by one number (RMS), which cannot reorder its scores:
    the scores are x times the router weight scaled by the norm's weight, one
    matrix product. The kernel behind the prefetch ranks the scores of a few
    tokens itself; a long prefill takes torch.topk.
    """

    MAX_RANKED = 64  # tokens the prefetch kernel ranks itself

    def __init__(self, slices: Iterable[Slice], library=None, stream_getter=None, *,
                 lookahead: int = 0, routed_w2: bool = True, measure_recall: bool = False):
        if lookahead not in (0, 1):
            raise ValueError("lookahead must be 0 or 1")
        slices = list(slices)
        self.w13 = _row_matrices(slices, "w13_weight")
        self.w2 = _row_matrices(slices, "w2_weight")
        library = library or ctypes.CDLL(None)
        rows = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint,
                ctypes.c_void_p, ctypes.c_uint]
        self.by_ids = library.hbfsim_prefetch_rows_async
        self.by_ids.argtypes = [*rows, ctypes.c_void_p]
        self.by_scores = library.hbfsim_prefetch_best_rows_async
        self.by_scores.argtypes = [*rows, ctypes.c_uint, ctypes.c_void_p]
        for function in (self.by_ids, self.by_scores):
            function.restype = ctypes.c_int
        self.stream_getter = stream_getter or _current_stream
        self.lookahead, self.routed_w2, self.measure = lookahead, routed_w2, measure_recall
        self.routers: dict[int, tuple[Any, int]] = {}
        self.predicted: dict[int, Any] = {}
        self.recall: dict[tuple[str, int], Any] = {}
        self.stats = {"policy": "early", "api_status": "AVAILABLE", "lookahead": lookahead,
                      "routed_w2": routed_w2, "route_calls": 0, "predict_calls": 0,
                      "prefetch_calls": 0, "api_errors": 0, "skipped_no_api": 0}

    def install(self, model: Any) -> int:
        """Hooks the first norm of every MoE layer; returns the hooked layers."""
        import torch

        layers: dict[int, Any] = {}
        for name, module in model.named_modules():
            match = re.fullmatch(r"(?:.*\.)?layers\.(\d+)", name)
            if match and hasattr(module, "input_layernorm"):
                layers[int(match.group(1))] = module
        for number, layer in layers.items():
            gate = getattr(getattr(layer, "mlp", None), "gate", None)
            if gate is None or number not in self.w13 or number not in self.w2:
                continue
            best = getattr(layer.mlp, "top_k", None) or getattr(layer.mlp.experts, "top_k")
            scale = layer.post_attention_layernorm.weight.float()
            weight = (gate.weight.float() * scale).to(torch.bfloat16).t().contiguous()
            self.routers[number] = (weight, int(best))
        hooked = 0
        for number, layer in layers.items():
            target = number + self.lookahead
            if target not in self.routers:
                continue

            def hook(_module, inputs, output, _target=target):
                # The hidden state that enters the layer: vLLM's paired norm
                # returns it as the residual, a plain norm receives it.
                hidden = output[1] if isinstance(output, tuple) else inputs[0]
                self.predict(_target, hidden)

            layer.input_layernorm.register_forward_hook(hook)
            hooked += 1
        return hooked

    def predict(self, layer: int, hidden: Any) -> None:
        import torch

        weight, best = self.routers[layer]
        scores = torch.matmul(hidden.reshape(-1, weight.shape[0]).to(weight.dtype), weight)
        tokens = scores.shape[0]
        self.stats["predict_calls"] += 1
        if self.measure:
            self.predicted[layer] = scores.topk(best, dim=-1).indices
        matrices = (*self.w13[layer][:2], *self.w2[layer][:2], self.w13[layer][2])
        if tokens <= self.MAX_RANKED:
            status = self.by_scores(*matrices, scores.data_ptr(), tokens, best, self.stream_getter())
        else:
            ids = scores.topk(best, dim=-1, sorted=False).indices.to(torch.int32).contiguous()
            status = self.by_ids(*matrices, ids.data_ptr(), ids.numel(), self.stream_getter())
        self._launched(status)

    def _launched(self, status: int) -> None:
        self.stats["prefetch_calls"] += 1
        if status:
            self.stats["api_errors"] += 1
            raise RuntimeError(f"early prefetch launch failed ({status})")

    def on_route(self, layer: int, ids: Any) -> None:
        self.stats["route_calls"] += 1
        if self.measure and layer in self.predicted:
            self._count(layer, ids)
        if self.routed_w2 and layer in self.w2:
            base, size, rows = self.w2[layer]
            self._launched(self.by_ids(base, size, None, 0, rows, ids.data_ptr(), ids.numel(),
                                       self.stream_getter()))

    def _count(self, layer: int, ids: Any) -> None:
        """Per layer and phase: routes, predicted routes; and, over the distinct
        experts of the step, routed, predicted and both (their pages)."""
        import torch

        guess = self.predicted.pop(layer)
        real = ids.reshape(guess.shape).long()
        rows = self.w13[layer][2]
        found = (real[:, :, None] == guess[:, None, :]).any(-1).sum()
        used, wanted = (torch.zeros(rows, dtype=torch.bool, device=real.device).index_fill_(
            0, x.reshape(-1), True) for x in (real, guess))
        counts = torch.stack([torch.tensor(real.numel(), device=real.device), found, used.sum(),
                              wanted.sum(), (used & wanted).sum()])
        key = ("prefill" if real.shape[0] > self.MAX_RANKED else "decode", layer)
        self.recall[key] = self.recall.get(key, 0) + counts

    def summary(self) -> dict:
        stats = dict(self.stats)
        if self.measure:
            names = ("routes", "routes_predicted", "experts", "experts_prefetched",
                     "experts_predicted")
            stats["recall"] = [dict(phase=phase, layer=layer,
                                    **dict(zip(names, map(int, counts.tolist()))))
                               for (phase, layer), counts in sorted(self.recall.items())]
        return stats


def _current_stream() -> int:
    import torch  # deferred: only reached on a GPU worker

    return int(torch.cuda.current_stream().cuda_stream)


def install_select_experts_hook(model: Any, callback: Callable[[int, Any], None]) -> int:
    """Wrap select_experts on every MoE layer instance; returns wrapped count."""
    wrapped = 0
    for name, module in model.named_modules():
        match = _LAYER_MODULE.search(name)
        if match is None:
            continue
        target = module
        original = getattr(target, "select_experts", None)
        if not callable(original):
            # vLLM 0.15.1 dispatches through a router outside named_modules().
            target = getattr(module, "router", None)
            original = getattr(target, "select_experts", None)
        if not callable(original) or getattr(original, "_hbfsim_arch", False):
            continue
        layer = int(match.group(1))

        def hook(*args, _original=original, _layer=layer, **kwargs):
            result = _original(*args, **kwargs)
            if isinstance(result, tuple) and len(result) >= 2:
                callback(_layer, result[1])
            return result

        hook._hbfsim_arch = True  # type: ignore[attr-defined]
        target.select_experts = hook
        wrapped += 1
    return wrapped


class CapturerTap:
    """Wrap RoutedExpertsCapturer.get_instance (vLLM 0.15.1) with a forwarding tap."""

    def __init__(self, callback: Callable[[int, Any], None], cls: type):
        self.callback, self.cls = callback, cls
        self.original_get_instance = cls.get_instance
        self.original_was_local = "get_instance" in cls.__dict__
        self.original_descriptor = cls.__dict__.get("get_instance")
        tap = self

        class _Tap:
            def __init__(self, real: Any):
                self._real = real

            def capture(self, layer_id: int, topk_ids: Any) -> Any:
                tap.callback(int(layer_id), topk_ids)
                if self._real is not None:
                    return self._real.capture(layer_id, topk_ids)
                return None

            def __getattr__(self, name: str) -> Any:
                if self._real is None:
                    raise AttributeError(name)
                return getattr(self._real, name)

        def get_instance():
            return _Tap(tap.original_get_instance())

        self.getter = get_instance
        cls.get_instance = staticmethod(get_instance)

    def close(self) -> None:
        if self.cls.__dict__.get("get_instance") is not None and \
                self.cls.get_instance is self.getter:
            if self.original_was_local:
                self.cls.get_instance = self.original_descriptor
            else:
                delattr(self.cls, "get_instance")


def install_capturer_tap(callback: Callable[[int, Any], None], cls: type | None = None) -> CapturerTap:
    if cls is None:
        from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (  # noqa: E501
            RoutedExpertsCapturer)
        cls = RoutedExpertsCapturer
    return CapturerTap(callback, cls)


class ArchSession:
    def __init__(self, config: dict):
        self.config = config
        self.storages: list[Any] = []
        self.placement: dict | None = None
        self.output_dir: pathlib.Path | None = None
        self.engine: PrefetchEngine | RoutedW2 | EarlyExperts | None = None
        self.counts: dict[int, dict[int, int]] = {}
        self.hook = {"kind": config["routing_hook"], "wrapped_modules": 0, "calls": 0}
        self.tap: CapturerTap | None = None
        self.finalized = False

    def _out(self, report_dir: str) -> pathlib.Path:
        if self.output_dir is None:
            self.output_dir = pathlib.Path(self.config.get("output_dir") or report_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir

    def plan(self, registered: list[tuple[Any, int]], report_dir: str,
             default: list[tuple[int, int]] | None) -> tuple[list[tuple[int, int]], dict]:
        self.storages = [storage for storage, _ in registered]
        selected = default if default is not None else [(s.address, n) for s, n in registered]
        placement = self.config["placement"]
        selected_bytes = sum(size for _, size in selected)
        record = {"arch": self.config.get("arch"), "policy": placement["policy"],
                  "config_path": self.config["_path"], "selected_bytes": selected_bytes}
        if placement["policy"] == "all":
            ranges = list(selected)
            record.update({"budget_bytes": 0, "resident_bytes": 0, "resident_experts": [],
                           "routing_source": None})
        else:
            budget = placement.get("hbm_budget_bytes")
            if budget is None:
                fraction = placement.get("hbm_budget_fraction")
                if fraction is None:
                    raise ValueError("static_hot needs hbm_budget_bytes or hbm_budget_fraction")
                budget = int(selected_bytes * float(fraction))
            counts_path = placement.get("routing_counts_path")
            ranges, detail = plan_static_hot(self.storages, selected, int(budget),
                                             _routing_counts(counts_path))
            record.update(detail)
            record["routing_source"] = counts_path or "uniform_order_assumed"
        record["registered_bytes"] = sum(size for _, size in ranges)
        record["registered_ranges"] = len(ranges)
        self.placement = record
        out = self._out(report_dir)
        (out / "arch-placement.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        return ranges, record

    def on_route(self, layer: int, ids: Any) -> None:
        self.hook["calls"] += 1
        if self.config.get("record_routing"):
            per_layer = self.counts.setdefault(int(layer), {})
            for expert in _ids(ids):
                per_layer[expert] = per_layer.get(expert, 0) + 1
        if self.engine is not None:
            self.engine.on_route(int(layer), ids)

    def before_model_load(self) -> None:
        if self.config["routing_hook"] == "capturer" and self.tap is None:
            self.tap = install_capturer_tap(self.on_route)

    def after_model_load(self, model: Any, report_dir: str, storages: list[Any] | None,
                         register_atexit: bool) -> None:
        self._out(report_dir)
        if storages is not None:
            self.storages = list(storages)
        policy = self.config["prefetch"]["policy"]
        slices = expert_slices(self.storages)
        options = self.config["prefetch"]
        if policy == "routed_w2":
            self.engine = RoutedW2(slices, min_routes=options.get("min_routes", 1))
        elif policy == "early":
            self.engine = EarlyExperts(slices, lookahead=options.get("lookahead", 0),
                                       routed_w2=options.get("routed_w2", True),
                                       measure_recall=options.get("measure_recall", False))
            self.engine.stats["hooked_layers"] = self.engine.install(model)
        else:
            self.engine = PrefetchEngine(prefetch_table(slices), policy,
                                         _default_prefetch_api() if policy != "none" else None)
        if self.config["routing_hook"] in ("auto", "select_experts"):
            self.hook["wrapped_modules"] = install_select_experts_hook(model, self.on_route)
            if self.hook["wrapped_modules"] and self.config["routing_hook"] == "auto":
                self.hook["kind"] = "select_experts"
        if register_atexit:
            atexit.register(self.finalize)

    def finalize(self) -> dict:
        summary = {"arch": self.config.get("arch"), "config_path": self.config["_path"],
                   "placement": self.placement, "routing_hook": dict(self.hook),
                   "prefetch": self.engine.summary() if isinstance(self.engine, EarlyExperts)
                   else dict(self.engine.stats) if self.engine else
                   {"policy": self.config["prefetch"]["policy"], "api_status": "NOT_INSTALLED"},
                   "record_routing": bool(self.config.get("record_routing"))}
        if self.output_dir is not None and not self.finalized:
            if self.config.get("record_routing"):
                counts = {str(layer): {str(e): n for e, n in sorted(experts.items())}
                          for layer, experts in sorted(self.counts.items())}
                (self.output_dir / "routing-counts.json").write_text(
                    json.dumps({"counts": counts, "arch": self.config.get("arch")},
                               indent=2, sort_keys=True) + "\n")
            (self.output_dir / "arch-runtime.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n")
        self.finalized = True
        if self.tap is not None:
            self.tap.close()
        return summary


def session() -> ArchSession | None:
    global _SESSION
    if _SESSION is None:
        config = load_config()
        if config is None:
            return None
        _SESSION = ArchSession(config)
    return _SESSION


def reset_session() -> None:
    global _SESSION
    _SESSION = None


def plan_ranges(registered: list[tuple[Any, int]], report_dir: str,
                default: list[tuple[int, int]] | None = None):
    """Logical HBF intervals. For CUDA registration use plan_registrations."""
    ranges, record = plan_registrations(registered, report_dir, default)
    if record and record["policy"] == "static_hot":
        return _merge(ranges), record
    return ranges, record


def plan_registrations(registered: list[tuple[Any, int]], report_dir: str,
                       default: list[tuple[int, int]] | None = None):
    """Keep each registration within its CUDA storage, including adjacent ones."""
    current = session()
    if current is None:
        fallback = default if default is not None else [(s.address, n) for s, n in registered]
        return fallback, None
    return current.plan(registered, report_dir, default)


def before_model_load() -> None:
    current = session()
    if current is not None:
        current.before_model_load()


def after_model_load(model: Any, report_dir: str, storages: list[Any] | None = None,
                     register_atexit: bool = True) -> ArchSession | None:
    current = session()
    if current is None:
        return None
    current.after_model_load(model, report_dir, storages, register_atexit)
    return current


def finalize() -> dict | None:
    current = session()
    return None if current is None else current.finalize()
