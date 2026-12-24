"""Loader integration of arch_placement (the hook lines in hbfsim_loader.py).

vLLM is not installed on the CPU host, so minimal stand-ins for the four vLLM
names hbfsim_loader imports are installed when the real package is missing.
"""
from __future__ import annotations

import importlib
import json
import pathlib
import sys
import types

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ADAPTER = HERE.parents[3] / "adapters" / "vllm"
sys.path.insert(0, str(ADAPTER))
sys.path.insert(0, str(HERE))


def _stub_vllm():
    try:
        importlib.import_module("vllm.model_executor.model_loader")
        return
    except Exception:
        pass

    class LoadConfig:
        def __init__(self, load_format="auto", model_loader_extra_config=None):
            self.load_format = load_format
            self.model_loader_extra_config = model_loader_extra_config or {}

    class BaseModelLoader:
        def __init__(self, load_config):
            self.load_config = load_config

    class DefaultModelLoader(BaseModelLoader):
        pass

    names = {
        "vllm": {}, "vllm.config": {}, "vllm.config.load": {"LoadConfig": LoadConfig},
        "vllm.model_executor": {},
        "vllm.model_executor.model_loader": {"register_model_loader": lambda name: (lambda cls: cls)},
        "vllm.model_executor.model_loader.base_loader": {"BaseModelLoader": BaseModelLoader},
        "vllm.model_executor.model_loader.default_loader": {"DefaultModelLoader": DefaultModelLoader},
    }
    for name, attrs in names.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module


_stub_vllm()
import arch_placement as ap  # noqa: E402
import hbfsim_loader as loader  # noqa: E402
from test_arch_placement import E, LAYERS, SLICE_W13, SLICE_W2  # noqa: E402


class Device:
    type, index = "cuda", 0


class Store:
    def __init__(self, address, size):
        self.address, self.size = address, size

    def data_ptr(self):
        return self.address

    def nbytes(self):
        return self.size


class Param:
    def __init__(self, storage, shape, stride):
        self._storage, self.shape, self._stride = storage, shape, stride
        self.device, self.dtype, self.requires_grad = Device(), "torch.bfloat16", False

    def untyped_storage(self):
        return self._storage

    def stride(self):
        return self._stride

    def storage_offset(self):
        return 0

    def element_size(self):
        return 2


class Model:
    def __init__(self):
        self.params = []
        base = 0x10_0000
        for layer in range(LAYERS):
            self.params.append((f"model.layers.{layer}.mlp.experts.w13_weight",
                                Param(Store(base, E * SLICE_W13), (E, 2, 0x100), (0x200, 0x100, 1))))
            base += E * SLICE_W13
            self.params.append((f"model.layers.{layer}.mlp.experts.w2_weight",
                                Param(Store(base, E * SLICE_W2), (E, 1, 0x100), (0x100, 0x100, 1))))
            base += E * SLICE_W2 + 0x1000
        self.params.append(("model.embed_tokens.weight", Param(Store(0x1000, 0x800), (0x400,), (1,))))

    def named_parameters(self, recurse=True, remove_duplicate=True):
        return iter(self.params)

    def named_modules(self):
        return iter([("model", self)])


class Session:
    def __init__(self):
        self.registered = []

    def register_storage(self, address, size):
        self.registered.append((address, size))

    def close(self):
        pass


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(ap.ENV, raising=False)
    monkeypatch.delenv("HBFSIM_INSTRUMENTATION_POLICY", raising=False)
    monkeypatch.setattr(loader, "_require_strict_runtime_capabilities", lambda: None)
    ap.reset_session()
    yield
    ap.reset_session()


def config(tmp_path):
    return loader.TimingConfig.from_mapping({
        "profile_path": "/profiles/a2.json", "report_dir": str(tmp_path),
        "ring_capacity": 8, "request_timeout_ns": 1_000_000_000})


def test_loader_without_arch_config_registers_whole_storages(tmp_path):
    session = Session()
    manifest = loader.register_model_storages(Model(), config(tmp_path), session_factory=lambda _: session)
    assert sorted(session.registered) == sorted((p._storage.address, p._storage.size) for _, p in Model().params)
    assert "arch_placement" not in manifest


def test_loader_registers_static_hot_ranges_and_records_them(tmp_path, monkeypatch):
    path = tmp_path / "arch.json"
    path.write_text(json.dumps({"schema_version": 1, "arch": "a2",
                                "placement": {"policy": "static_hot", "hbm_budget_bytes": 0x800},
                                "prefetch": {"policy": "none"}, "routing_hook": "none"}))
    monkeypatch.setenv(ap.ENV, str(path))
    session = Session()
    manifest = loader.register_model_storages(Model(), config(tmp_path), session_factory=lambda _: session)
    expert_bytes = LAYERS * E * (SLICE_W13 + SLICE_W2)
    assert sum(size for _, size in session.registered) == expert_bytes  # embed stayed in HBM
    assert manifest["arch_placement"]["resident_bytes"] == 0x800
    persisted = json.loads((tmp_path / "registration.json").read_text())
    assert persisted["arch_placement"]["policy"] == "static_hot"
    assert persisted["registered_bytes"] == expert_bytes


def test_load_model_calls_arch_hooks_around_registration(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(ap, "before_model_load", lambda: events.append("before"))
    monkeypatch.setattr(ap, "after_model_load", lambda model, report_dir: events.append("after"))
    model = Model()

    class Delegate:
        def load_model(self, **kwargs):
            events.append("delegate")
            return model

    monkeypatch.setattr(loader, "register_model_storages", lambda m, c: events.append("register"))
    instance = object.__new__(loader.HbfSimModelLoader)
    instance._delegate = Delegate()
    instance._timing_config = config(tmp_path)
    assert instance.load_model(vllm_config=None, model_config=None) is model
    assert events == ["before", "delegate", "register", "after"]


def test_direct_b_uses_profile_budget_and_reports_registered_bytes(tmp_path, monkeypatch):
    path = tmp_path / "custom.json"
    path.write_text(json.dumps({"hbfsim_arch": {"id": "a2", "hbm_budget_fraction": 0.25}}))
    monkeypatch.setenv("HBFSIM_PLACEMENT", "s")
    monkeypatch.setenv("HBFSIM_FAST_PROFILE", "")
    timing = loader.TimingConfig.from_mapping({"profile_path": str(path),
                                               "report_dir": str(tmp_path)})
    session = Session()
    record = loader.register_model_storages(Model(), timing, session_factory=lambda _: session)
    selected = 0x800 + LAYERS * E * (SLICE_W13 + SLICE_W2)
    assert record["arch_placement"]["budget_bytes"] == selected // 4
    assert record["selected_bytes"] == selected
    assert record["registered_bytes"] == sum(n for _, n in session.registered) < selected
