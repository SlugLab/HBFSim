"""Tests for adapters/vllm/arch_placement.py (placement and prefetch hooks).

Requirements under test:
- without HBFSIM_ARCH_CONFIG the loader registers exactly what it did before;
- A3 / cache architectures register every selected weight byte;
- A2 static placement keeps non-expert weights and the most-routed experts in
  HBM up to the budget and registers the rest as HBF ranges;
- prefetch policies issue hbfsim_prefetch_async for the routed (same_layer) or
  predicted next-layer (next_layer) expert slices, and degrade to a recorded
  no-op when the runtime does not export the API.
"""
from __future__ import annotations

import json
import pathlib
import sys
import types

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ADAPTER = HERE.parents[3] / "adapters" / "vllm"
sys.path.insert(0, str(ADAPTER))

import arch_placement as ap  # noqa: E402

E, LAYERS = 4, 2
SLICE_W13, SLICE_W2 = 0x400, 0x200


class Storage:
    def __init__(self, address, size, aliases, tensors):
        self.address, self.size, self.aliases, self.tensors = address, size, aliases, tensors


def tensor(name, shape, stride, element_size=2, offset=0):
    return {"name": name, "shape": list(shape), "stride": list(stride),
            "element_size": element_size, "storage_offset": offset, "dtype": "torch.bfloat16"}


def moe_storages():
    """2 layers x (w13 [E, 2, 0x100], w2 [E, 1, 0x100]) + embed + norm (bf16)."""
    storages = []
    base = 0x10_0000
    for layer in range(LAYERS):
        name13 = f"model.layers.{layer}.mlp.experts.w13_weight"
        storages.append(Storage(base, E * SLICE_W13, [name13],
                                [tensor(name13, (E, 2, 0x100), (0x200, 0x100, 1))]))
        base += E * SLICE_W13
        name2 = f"model.layers.{layer}.mlp.experts.w2_weight"
        storages.append(Storage(base, E * SLICE_W2, [name2],
                                [tensor(name2, (E, 1, 0x100), (0x100, 0x100, 1))]))
        base += E * SLICE_W2 + 0x1000
    storages.append(Storage(0x1000, 0x800, ["model.embed_tokens.weight"],
                            [tensor("model.embed_tokens.weight", (0x400,), (1,))]))
    storages.append(Storage(0x2000, 0x100, ["model.norm.weight"],
                            [tensor("model.norm.weight", (0x80,), (1,))]))
    return storages


def registered(storages):
    return [(s, s.size) for s in storages]


def write_config(tmp_path, monkeypatch, **fields):
    config = {"schema_version": 1, "arch": "a2",
              "placement": {"policy": "all"}, "prefetch": {"policy": "none"},
              "routing_hook": "none", "record_routing": False}
    config.update(fields)
    path = tmp_path / "arch-config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setenv(ap.ENV, str(path))
    ap.reset_session()
    return path


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv(ap.ENV, raising=False)
    ap.reset_session()
    yield
    ap.reset_session()


def total(ranges):
    return sum(size for _, size in ranges)


def test_without_config_ranges_are_unchanged(tmp_path):
    storages = moe_storages()
    default = [(s.address, s.size) for s in storages]
    ranges, record = ap.plan_ranges(registered(storages), str(tmp_path), default)
    assert ranges == default and record is None
    assert not (tmp_path / "arch-placement.json").exists()


def test_expert_slices_follow_the_stacked_tensor_layout():
    slices = ap.expert_slices(moe_storages())
    assert len(slices) == LAYERS * E * 2
    w13 = [s for s in slices if s.layer == 1 and s.kind == "w13_weight"]
    assert [s.expert for s in w13] == list(range(E))
    assert all(s.size == SLICE_W13 for s in w13)
    assert w13[1].address == w13[0].address + SLICE_W13


def test_all_policy_registers_every_selected_byte(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, arch="a3", placement={"policy": "all"})
    storages = moe_storages()
    ranges, record = ap.plan_ranges(registered(storages), str(tmp_path))
    assert total(ranges) == sum(s.size for s in storages)
    assert record["policy"] == "all" and record["resident_bytes"] == 0
    assert json.loads((tmp_path / "arch-placement.json").read_text())["arch"] == "a3"


def test_static_hot_keeps_nonexpert_and_hottest_experts_within_budget(tmp_path, monkeypatch):
    counts = tmp_path / "routing-counts.json"
    # layer 0 expert 3 and layer 1 expert 2 are the hottest
    counts.write_text(json.dumps({"counts": {"0": {"3": 50, "1": 2}, "1": {"2": 40}}}))
    unit = SLICE_W13 + SLICE_W2
    budget = 0x800 + 0x100 + 2 * unit  # all non-expert + exactly two experts
    write_config(tmp_path, monkeypatch, placement={
        "policy": "static_hot", "hbm_budget_bytes": budget, "routing_counts_path": str(counts)})
    storages = moe_storages()
    ranges, record = ap.plan_ranges(registered(storages), str(tmp_path))
    everything = sum(s.size for s in storages)
    assert record["resident_bytes"] == budget
    assert total(ranges) == everything - budget
    assert record["resident_experts"] == [[0, 3], [1, 2]]
    assert record["routing_source"] == str(counts)
    # no registered range may overlap a resident expert slice or non-expert storage
    resident = [s for s in ap.expert_slices(storages) if (s.layer, s.expert) in {(0, 3), (1, 2)}]
    resident += [types.SimpleNamespace(address=0x1000, size=0x800), types.SimpleNamespace(address=0x2000, size=0x100)]
    for address, size in ranges:
        for r in resident:
            assert address + size <= r.address or r.address + r.size <= address


def test_static_hot_preserves_adjacent_cuda_allocations(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, placement={"policy": "static_hot", "hbm_budget_bytes": 0x900})
    storages = moe_storages()
    ranges, record = ap.plan_registrations(registered(storages), str(tmp_path))
    # Adjacent w13 and w2 allocations must each be registered separately.
    assert record["resident_experts"] == []
    assert ranges == [(s.address, s.size) for s in storages[:2 * LAYERS]]
    assert record["routing_source"] == "uniform_order_assumed"


def test_budget_fraction_is_relative_to_selected_bytes(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, placement={"policy": "static_hot", "hbm_budget_fraction": 0.5})
    storages = moe_storages()
    _, record = ap.plan_ranges(registered(storages), str(tmp_path))
    assert record["budget_bytes"] == sum(s.size for s in storages) // 2
    assert record["resident_bytes"] <= record["budget_bytes"]


def test_unknown_policy_is_rejected(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, placement={"policy": "magic"})
    with pytest.raises(ValueError):
        ap.plan_ranges(registered(moe_storages()), str(tmp_path))


class Api:
    def __init__(self, status=0):
        self.calls, self.status = [], status

    def __call__(self, ptr, nbytes, stream):
        self.calls.append((ptr, nbytes, stream))
        return self.status


def engine(policy, api):
    table = ap.prefetch_table(ap.expert_slices(moe_storages()))
    return ap.PrefetchEngine(table, policy, api, stream_getter=lambda: 7)


def test_same_layer_prefetch_targets_routed_experts_of_that_layer():
    api = Api()
    eng = engine("same_layer", api)
    eng.on_route(1, [2, 2, 0])
    slices = {(s.layer, s.expert, s.kind): s for s in ap.expert_slices(moe_storages())}
    expected = {(slices[(1, e, k)].address, slices[(1, e, k)].size, 7)
                for e in (0, 2) for k in ("w13_weight", "w2_weight")}
    assert set(api.calls) == expected and len(api.calls) == 4
    assert eng.stats["prefetch_bytes"] == 2 * (SLICE_W13 + SLICE_W2)


def test_next_layer_prefetch_predicts_the_same_ids_one_layer_ahead():
    api = Api()
    eng = engine("next_layer", api)
    eng.on_route(0, [1])
    slices = {(s.layer, s.expert, s.kind): s for s in ap.expert_slices(moe_storages())}
    assert {c[0] for c in api.calls} == {slices[(1, 1, "w13_weight")].address,
                                         slices[(1, 1, "w2_weight")].address}
    api.calls.clear()
    eng.on_route(LAYERS - 1, [1])  # no layer after the last one
    assert api.calls == []


def test_none_policy_issues_nothing():
    api = Api()
    eng = engine("none", api)
    eng.on_route(0, [0, 1])
    assert api.calls == [] and eng.stats["route_calls"] == 1


def test_missing_prefetch_api_degrades_to_recorded_noop():
    eng = engine("same_layer", None)
    eng.on_route(0, [0])
    assert eng.stats["api_status"] == "API_UNAVAILABLE"
    assert eng.stats["prefetch_calls"] == 0 and eng.stats["skipped_no_api"] == 1


def test_prefetch_api_errors_are_counted():
    eng = engine("same_layer", Api(status=5))
    eng.on_route(0, [0])
    assert eng.stats["api_errors"] == 2


def test_find_prefetch_api_uses_feature_detection():
    class Lib:
        pass

    assert ap.find_prefetch_api([Lib()]) is None
    lib = Lib()
    lib.hbfsim_prefetch_async = lambda ptr, n, s: 0
    assert ap.find_prefetch_api([Lib(), lib]) is not None


class FakeMoE:
    def __init__(self):
        self.seen = 0

    def select_experts(self, hidden, logits):
        self.seen += 1
        return ("weights", logits)


class FakeModel:
    def __init__(self):
        self.layers = [FakeMoE(), FakeMoE()]

    def named_modules(self):
        yield "model", self
        for index, layer in enumerate(self.layers):
            yield f"model.layers.{index}.mlp.experts", layer


def test_select_experts_hook_reports_layer_and_ids():
    model, seen = FakeModel(), []
    wrapped = ap.install_select_experts_hook(model, lambda layer, ids: seen.append((layer, ids)))
    assert wrapped == 2
    assert model.layers[1].select_experts(None, [3, 1]) == ("weights", [3, 1])
    assert seen == [(1, [3, 1])] and model.layers[1].seen == 1


def test_capturer_tap_forwards_to_the_real_instance():
    events = []

    class Real:
        def capture(self, layer_id, topk_ids):
            events.append(("real", layer_id))
            return "ok"

    class Capturer:
        instance = None

        @staticmethod
        def get_instance():
            return Capturer.instance

    tap = ap.install_capturer_tap(lambda layer, ids: events.append(("tap", layer, ids)), Capturer)
    Capturer.get_instance().capture(0, [1])  # before init: tap only
    Capturer.instance = Real()
    assert Capturer.get_instance().capture(2, [5]) == "ok"
    assert events == [("tap", 0, [1]), ("tap", 2, [5]), ("real", 2)]
    tap.close()
    assert Capturer.get_instance() is Capturer.instance


def test_session_records_routing_counts_and_runtime_summary(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, arch="a3", record_routing=True,
                 routing_hook="select_experts", prefetch={"policy": "same_layer"})
    monkeypatch.setattr(ap, "_default_prefetch_api", lambda: None)
    storages = moe_storages()
    ap.plan_ranges(registered(storages), str(tmp_path))
    model = FakeModel()
    ap.after_model_load(model, str(tmp_path), storages=storages, register_atexit=False)
    model.layers[0].select_experts(None, [1, 1, 3])
    summary = ap.finalize()
    counts = json.loads((tmp_path / "routing-counts.json").read_text())
    assert counts["counts"] == {"0": {"1": 2, "3": 1}}
    runtime = json.loads((tmp_path / "arch-runtime.json").read_text())
    assert runtime["routing_hook"] == {"kind": "select_experts", "wrapped_modules": 2, "calls": 1}
    assert runtime["prefetch"]["api_status"] == "API_UNAVAILABLE"
    assert summary["prefetch"]["policy"] == "same_layer"


def test_after_model_load_without_config_is_a_noop(tmp_path):
    assert ap.after_model_load(FakeModel(), str(tmp_path), register_atexit=False) is None
    assert not (tmp_path / "arch-runtime.json").exists()


def test_routed_w2_one_device_call_for_the_current_layer():
    calls = []
    def submit(*args):
        calls.append(args)
        return 0
    slices = ap.expert_slices(moe_storages())
    routed = ap.RoutedW2(slices, submit, stream_getter=lambda: 7)
    ids = types.SimpleNamespace(is_cuda=True, dtype="torch.int32", is_contiguous=lambda: True,
                                numel=lambda: 3, data_ptr=lambda: 0x4000)
    routed.on_route(1, ids)
    first = next(s for s in slices if s.kind == "w2_weight" and s.layer == 1)
    assert calls == [(first.address, SLICE_W2, E, 0x4000, 3, 7)]
    gated = ap.RoutedW2(slices, submit, stream_getter=lambda: 7, min_routes=4)
    gated.on_route(1, ids)
    assert len(calls) == 1 and gated.stats["route_calls"] == 1
    ids.numel = lambda: 4
    gated.on_route(1, ids)
    assert len(calls) == 2
    assert gated.stats["api_status"] == "AVAILABLE"
    with pytest.raises(ValueError):
        ap.PrefetchEngine({}, "routed_w2", None)


class RowsLibrary:
    """Stands in for the launch gate: records the row prefetches."""
    def __init__(self):
        self.calls = []
        library = self

        class Entry:
            def __init__(self, name):
                self.name = name

            def __call__(self, *args):
                library.calls.append((self.name, args))
                return 0

        self.hbfsim_prefetch_rows_async = Entry("ids")
        self.hbfsim_prefetch_best_rows_async = Entry("scores")


def early_model(torch, hidden=16):
    class Norm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.rand(hidden) + 0.5)

        def forward(self, x, residual=None):
            if residual is not None:
                x = x + residual
            scaled = x / x.pow(2).mean(-1, keepdim=True).sqrt() * self.weight
            return scaled if residual is None else (scaled, x)

    class Moe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(hidden, E, bias=False)
            self.top_k = 2

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm, self.post_attention_layernorm, self.mlp = Norm(), Norm(), Moe()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(Layer() for _ in range(LAYERS))

    torch.manual_seed(1)
    return Model()


def test_early_policy_routes_the_hidden_state_that_enters_the_layer():
    torch = pytest.importorskip("torch")
    slices = ap.expert_slices(moe_storages())
    library, model = RowsLibrary(), early_model(torch)
    early = ap.EarlyExperts(slices, library, stream_getter=lambda: 7, measure_recall=True)
    assert early.install(model) == LAYERS
    x, residual = torch.randn(3, 16), torch.randn(3, 16)
    layer = model.layers[1]
    layer.input_layernorm(x, residual)
    # The scaled router ranks as router(post_norm(entering hidden state)).
    expected = layer.mlp.gate(layer.post_attention_layernorm(x + residual)).topk(2).indices
    assert torch.equal(early.predicted[1], expected)
    name, args = library.calls[0]
    row = {k: next(s for s in slices if s.kind == k and s.layer == 1) for k in ("w13_weight", "w2_weight")}
    assert name == "scores"
    assert args[:5] == (row["w13_weight"].address, SLICE_W13, row["w2_weight"].address, SLICE_W2, E)
    assert args[6:] == (3, 2, 7)
    # One launch before attention, one for the W2 the prediction missed.
    real = expected.clone()
    real[0, 0] = next(e for e in range(E) if e not in expected[0].tolist())
    early.on_route(1, real.to(torch.int32))
    assert [c[0] for c in library.calls] == ["scores", "ids"]
    assert library.calls[1][1][:5] == (row["w2_weight"].address, SLICE_W2, None, 0, E)
    recall = early.summary()["recall"]
    assert [(r["phase"], r["layer"], r["routes"], r["routes_predicted"]) for r in recall] == \
        [("decode", 1, 6, 5)]


def test_early_policy_long_prefill_and_lookahead():
    torch = pytest.importorskip("torch")
    library, model = RowsLibrary(), early_model(torch)
    early = ap.EarlyExperts(ap.expert_slices(moe_storages()), library, stream_getter=lambda: 7,
                            lookahead=1, routed_w2=False)
    assert early.install(model) == LAYERS - 1  # no layer enters before the first
    hidden = torch.randn(ap.EarlyExperts.MAX_RANKED + 1, 16)
    model.layers[0].input_layernorm(hidden)
    name, args = library.calls[0]
    w13 = next(s for s in ap.expert_slices(moe_storages()) if s.kind == "w13_weight" and s.layer == 1)
    assert name == "ids" and args[0] == w13.address and args[6] == 2 * (ap.EarlyExperts.MAX_RANKED + 1)
    early.on_route(1, None)
    assert len(library.calls) == 1
    with pytest.raises(ValueError):
        ap.EarlyExperts([], library, lookahead=2)
