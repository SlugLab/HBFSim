import dataclasses
import json
import pathlib
import sys
import types

import pytest


ADAPTER = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADAPTER))

import hbfsim_loader as loader_module  # noqa: E402


@pytest.fixture(autouse=True)
def clean_instrumentation_policy(monkeypatch):
    monkeypatch.delenv("HBFSIM_INSTRUMENTATION_POLICY", raising=False)
    monkeypatch.setattr(
        loader_module, "_require_strict_runtime_capabilities", lambda: None)


class FakeDevice:
    def __init__(self, index=0, kind="cuda"):
        self.type = kind
        self.index = index


class FakeStorage:
    def __init__(self, address, size):
        self._address = address
        self._size = size

    def data_ptr(self):
        return self._address

    def nbytes(self):
        return self._size


class FakeParameter:
    def __init__(self, storage, device=0):
        self._storage = storage
        self.device = FakeDevice(device)
        self.shape = (storage.nbytes() // 2,)
        self.dtype = "torch.bfloat16"
        self.requires_grad = False

    def untyped_storage(self):
        return self._storage

    def stride(self):
        return (1,)

    def storage_offset(self):
        return 0

    def element_size(self):
        return 2


class FakeModel:
    def __init__(self, parameters):
        self._parameters = parameters

    def named_parameters(self, recurse=True, remove_duplicate=True):
        assert recurse
        del remove_duplicate
        return iter(self._parameters)


class FakeSession:
    def __init__(self, fail_address=None):
        self.fail_address = fail_address
        self.registered = []
        self.closed = False

    def register_storage(self, address, size):
        if address == self.fail_address:
            raise loader_module.HbfSimError("injected registration failure")
        self.registered.append((address, size))

    def close(self):
        self.closed = True


def config(tmp_path, **overrides):
    values = {
        "profile_path": "/profiles/nominal.json",
        "report_dir": str(tmp_path),
        "ring_capacity": 8,
        "request_timeout_ns": 1_000_000_000,
    }
    values.update(overrides)
    return loader_module.TimingConfig.from_mapping(values)


def test_timing_model_is_explicit_and_validated(tmp_path):
    assert config(tmp_path).timing_model == "hybrid"
    assert config(tmp_path, timing_model="fast").timing_model == "fast"
    assert config(tmp_path, timing_model="reference").timing_model == "reference"
    assert config(tmp_path, timing_model="comprehensive").timing_model == "reference"
    with pytest.raises(ValueError, match="timing_model"):
        config(tmp_path, timing_model="unknown")


def test_discovers_full_storages_and_deduplicates_aliases(tmp_path):
    shared = FakeStorage(0x1000, 0x1000)
    model = FakeModel([
        ("embed.weight", FakeParameter(shared)),
        ("lm_head.weight", FakeParameter(shared)),
        ("layer.weight", FakeParameter(FakeStorage(0x4000, 0x2000))),
    ])
    session = FakeSession()

    manifest = loader_module.register_model_storages(
        model, config(tmp_path), session_factory=lambda _: session)

    assert session.registered == [(0x1000, 0x1000), (0x4000, 0x2000)]
    assert manifest["parameter_count"] == 3
    assert manifest["unique_storage_count"] == 2
    assert manifest["registered_bytes"] == 0x3000
    assert manifest["storages"][0]["aliases"] == [
        "embed.weight", "lm_head.weight"
    ]
    assert model._hbfsim_timing_session is session
    persisted = json.loads((tmp_path / "registration.json").read_text())
    assert persisted == manifest


def test_registers_explicit_parameter_subset_and_range_prefix(tmp_path):
    model = FakeModel([
        ("model.layers.0.mlp.experts.w13_weight",
         FakeParameter(FakeStorage(0x1000, 0x20000))),
        ("model.layers.1.mlp.experts.w13_weight",
         FakeParameter(FakeStorage(0x40000, 0x20000))),
        ("lm_head.weight", FakeParameter(FakeStorage(0x80000, 0x10000))),
    ])
    session = FakeSession()

    manifest = loader_module.register_model_storages(
        model,
        config(
            tmp_path,
            parameter_regex=r"^model\.layers\.0\.mlp\.experts\.w13_weight$",
            max_bytes_per_storage=16384,
        ),
        session_factory=lambda _: session,
    )

    assert session.registered == [(0x1000, 16384)]
    assert manifest["discovered_storage_count"] == 3
    assert manifest["unique_storage_count"] == 1
    assert manifest["registered_bytes"] == 16384
    assert manifest["selection"] == {
        "mode": "include",
        "include_patterns": [
            r"^model\.layers\.0\.mlp\.experts\.w13_weight$"
        ],
        "exclude_patterns": [],
        "accept_storage_closure": False,
        "storage_closure_aliases": [],
        "instrumentation_policy": "partial",
        "parameter_regex": r"^model\.layers\.0\.mlp\.experts\.w13_weight$",
        "max_bytes_per_storage": 16384,
    }
    assert manifest["storages"][0]["address"] == 0x1000
    assert manifest["storages"][0]["bytes"] == 16384
    assert manifest["storages"][0]["tensors"][0]["dtype"] == "torch.bfloat16"


def test_rejects_empty_explicit_parameter_selection(tmp_path):
    model = FakeModel([
        ("lm_head.weight", FakeParameter(FakeStorage(0x1000, 0x1000))),
    ])
    session = FakeSession()

    with pytest.raises(loader_module.HbfSimError,
                       match="weight selection matched no CUDA storages"):
        loader_module.register_model_storages(
            model, config(tmp_path, parameter_regex=r"^model\.layers\.0\."),
            session_factory=lambda _: session,
        )

    assert not session.closed


def test_rejects_invalid_parameter_selection_configuration(tmp_path):
    with pytest.raises(ValueError, match="invalid weight selection pattern"):
        config(tmp_path, parameter_regex="[")
    with pytest.raises(ValueError, match="max_bytes_per_storage"):
        config(tmp_path, max_bytes_per_storage=-1)


def test_off_does_not_discover_or_create_session(tmp_path):
    class NativeOnlyModel:
        def named_parameters(self, **_kwargs):
            raise AssertionError("off must not discover parameters")

    def forbidden_factory(_config):
        raise AssertionError("off must not create a timing session")

    manifest = loader_module.register_model_storages(
        NativeOnlyModel(), config(tmp_path, weight_selection="off"),
        session_factory=forbidden_factory)
    assert manifest["status"] == "DISABLED"
    assert manifest["mode"] == "native"
    assert "HBFSIM_INSTRUMENTATION_POLICY" not in loader_module.os.environ


def test_direct_loader_activates_and_conflict_checks_policy(tmp_path):
    model = FakeModel([
        ("weight", FakeParameter(FakeStorage(0x1000, 0x1000))),
    ])
    loader_module.register_model_storages(
        model, config(tmp_path), session_factory=lambda _: FakeSession())
    assert loader_module.os.environ["HBFSIM_INSTRUMENTATION_POLICY"] == "strict"
    conflicting = config(
        tmp_path, instrumentation_policy="partial",
        parameter_regex=r"^weight$")
    with pytest.raises(loader_module.HbfSimError,
                       match="conflicting process-global"):
        loader_module.register_model_storages(
            model, conflicting, session_factory=lambda _: FakeSession())


def test_strict_runtime_capability_is_required_before_session(monkeypatch,
                                                              tmp_path):
    monkeypatch.undo()
    monkeypatch.delenv("HBFSIM_INSTRUMENTATION_POLICY", raising=False)
    monkeypatch.setattr(loader_module.ctypes, "CDLL", lambda _name: object())
    created = False

    def factory(_config):
        nonlocal created
        created = True
        return FakeSession()

    model = FakeModel([
        ("weight", FakeParameter(FakeStorage(0x1000, 0x1000))),
    ])
    with pytest.raises(loader_module.HbfSimError,
                       match="runtime capability missing"):
        loader_module.register_model_storages(
            model, config(tmp_path), session_factory=factory)
    assert created is False


def test_all_selection_can_exclude_a_whole_storage(tmp_path):
    model = FakeModel([
        ("keep.weight", FakeParameter(FakeStorage(0x1000, 0x1000))),
        ("drop.weight", FakeParameter(FakeStorage(0x4000, 0x1000))),
    ])
    session = FakeSession()
    manifest = loader_module.register_model_storages(
        model, config(tmp_path, exclude_patterns=[r"^drop\."]),
        session_factory=lambda _: session)
    assert session.registered == [(0x1000, 0x1000)]
    assert manifest["storages"][0]["aliases"] == ["keep.weight"]


def test_explicit_exclude_cannot_be_overridden_by_storage_closure(tmp_path):
    shared = FakeStorage(0x1000, 0x1000)
    model = FakeModel([
        ("keep.weight", FakeParameter(shared)),
        ("drop.weight", FakeParameter(shared)),
    ])
    with pytest.raises(loader_module.HbfSimError,
                       match="explicitly excluded aliases"):
        loader_module.register_model_storages(
            model, config(tmp_path, exclude_patterns=[r"^drop\."],
                          accept_storage_closure=True),
            session_factory=lambda _: FakeSession())


def test_direct_legacy_config_normalizes_without_expanding_scope(tmp_path):
    direct = loader_module.TimingConfig(
        profile_path="/profiles/nominal.json", report_dir=str(tmp_path),
        parameter_regex=r"^only\.", max_bytes_per_storage=16)
    assert direct.weight_selection == "include"
    assert direct.include_patterns == (r"^only\.",)
    assert direct.instrumentation_policy == "partial"


def test_explicit_strict_legacy_config_is_not_silently_downgraded(tmp_path):
    direct = loader_module.TimingConfig(
        profile_path="/profiles/nominal.json", report_dir=str(tmp_path),
        parameter_regex=r"^only\.", instrumentation_policy="strict")
    assert direct.instrumentation_policy == "strict"
    model = FakeModel([
        ("only.weight", FakeParameter(FakeStorage(0x1000, 0x1000))),
    ])
    with pytest.raises(loader_module.HbfSimError,
                       match="forbids truncated storage"):
        loader_module.register_model_storages(
            model, dataclasses.replace(direct, max_bytes_per_storage=16),
            session_factory=lambda _: FakeSession())


@pytest.mark.parametrize("key,value", [
    ("include_patterns", "not-a-list"),
    ("exclude_patterns", [1]),
    ("accept_storage_closure", "false"),
])
def test_new_selection_fields_have_strict_types(tmp_path, key, value):
    with pytest.raises(ValueError):
        config(tmp_path, **{key: value})


@pytest.mark.parametrize(
    "parameters, message",
    [
        ([
            ("a", FakeParameter(FakeStorage(0x1000, 0x1000), 0)),
            ("b", FakeParameter(FakeStorage(0x1800, 0x1000), 0)),
        ], "overlapping CUDA storages"),
        ([
            ("a", FakeParameter(FakeStorage(0x1000, 0x1000), 0)),
            ("b", FakeParameter(FakeStorage(0x4000, 0x1000), 1)),
        ], "mixed CUDA devices"),
    ],
)
def test_rejects_unsafe_storage_sets(tmp_path, parameters, message):
    with pytest.raises(loader_module.HbfSimError, match=message):
        loader_module.register_model_storages(
            FakeModel(parameters), config(tmp_path),
            session_factory=lambda _: FakeSession())


def test_partial_registration_failure_closes_session(tmp_path):
    model = FakeModel([
        ("a", FakeParameter(FakeStorage(0x1000, 0x1000))),
        ("b", FakeParameter(FakeStorage(0x4000, 0x1000))),
    ])
    session = FakeSession(fail_address=0x4000)

    with pytest.raises(loader_module.HbfSimError,
                       match="injected registration failure"):
        loader_module.register_model_storages(
            model, config(tmp_path), session_factory=lambda _: session)

    assert session.closed
    assert not hasattr(model, "_hbfsim_timing_session")
    assert not (tmp_path / "registration.json").exists()


def test_explicit_model_close_is_idempotent(tmp_path):
    model = FakeModel([
        ("weight", FakeParameter(FakeStorage(0x1000, 0x1000))),
    ])
    session = FakeSession()
    loader_module.register_model_storages(
        model, config(tmp_path), session_factory=lambda _: session)

    loader_module.close_model_session(model)
    loader_module.close_model_session(model)

    assert session.closed
    assert not hasattr(model, "_hbfsim_timing_session")


def test_loader_delegates_then_registers_finalized_model(monkeypatch, tmp_path):
    from vllm.config.load import LoadConfig

    load_config = LoadConfig(
        load_format="hbfsim",
        model_loader_extra_config={
            "profile_path": "/profiles/nominal.json",
            "report_dir": str(tmp_path),
            "underlying_load_format": "safetensors",
        },
    )
    loader = loader_module.HbfSimModelLoader(load_config)
    model = FakeModel([])
    events = []

    class Delegate:
        def load_model(self, **kwargs):
            events.append("delegate")
            return model

        def download_model(self, model_config):
            return None

        def load_weights(self, model, model_config):
            return None

    loader._delegate = Delegate()

    def register(finalized, timing_config):
        assert finalized is model
        events.append("register")
        return {"unique_storage_count": 1}

    monkeypatch.setattr(loader_module, "register_model_storages", register)
    assert loader.load_model(vllm_config=object(), model_config=object()) is model
    assert events == ["delegate", "register"]
    assert loader._delegate_config.load_format == "safetensors"


def test_plugin_registration_is_idempotent(tmp_path):
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader import get_model_loader

    loader_module.register()
    loader_module.register()
    instance = get_model_loader(LoadConfig(
        load_format="hbfsim",
        model_loader_extra_config={
            "profile_path": "/profiles/nominal.json",
            "report_dir": str(tmp_path),
        },
    ))
    assert isinstance(instance, loader_module.HbfSimModelLoader)


class _OpenSession:
    def __init__(self, stats):
        self._stats = stats

    def is_open(self):
        return True

    def wait_stats(self):
        return self._stats


def _wait(critical, events=1):
    return {"status": "AVAILABLE", "wait_events": events, "charged_wait_ns": 2 * critical,
            "realized_wait_ns": 2 * critical, "critical_wait_ns": critical}


def test_wait_stats_snapshot_sums_open_sessions(monkeypatch):
    sessions = loader_module.weakref.WeakSet()
    monkeypatch.setattr(loader_module, "_OPEN_SESSIONS", sessions)
    assert loader_module.wait_stats_snapshot()["status"] == "UNAVAILABLE"
    first, second = _OpenSession(_wait(10)), _OpenSession(_wait(5, events=2))
    sessions.add(first)
    sessions.add(second)
    assert loader_module.wait_stats_snapshot() == _wait(15, events=3)
    broken = _OpenSession({"status": "UNAVAILABLE", "reason": "unsupported (5)"})
    sessions.add(broken)
    assert loader_module.wait_stats_snapshot()["reason"] == "unsupported (5)"


def test_native_session_reads_the_extension_wait_counters():
    class Library:
        def hbfsim_vllm_session_wait_stats(self, handle, out):
            assert handle.value == 0x1234
            out._obj.wait_events = 3
            out._obj.critical_wait_ns = 700
            return loader_module.HBFSIM_OK

    session = object.__new__(loader_module.NativeTimingSession)
    session._library = Library()
    session._handle = loader_module.ctypes.c_void_p(0x1234)
    stats = session.wait_stats()
    assert stats["status"] == "AVAILABLE"
    assert stats["wait_events"] == 3 and stats["critical_wait_ns"] == 700
    session._library = object()
    assert session.wait_stats()["status"] == "UNAVAILABLE"
    session._handle = loader_module.ctypes.c_void_p()



# --- registration deferred until after the warm-up (run.py --warmup-native) ---

def _deferred_loader(tmp_path, **extra):
    from vllm.config.load import LoadConfig

    config = {
        "profile_path": "/profiles/nominal.json",
        "report_dir": str(tmp_path),
        "underlying_load_format": "safetensors",
        "instrumentation_policy": "partial",
        **extra,
    }
    return loader_module.HbfSimModelLoader(
        LoadConfig(load_format="hbfsim", model_loader_extra_config=config))


class _RecordingDelegate:
    def __init__(self, model, events):
        self.model, self.events = model, events

    def load_model(self, **kwargs):
        self.events.append("delegate")
        return self.model

    def download_model(self, model_config):
        return None

    def load_weights(self, model, model_config):
        return None


class _RecordingArch:
    def __init__(self, events):
        self.events = events

    def before_model_load(self):
        self.events.append("arch-before")

    def after_model_load(self, model, report_dir):
        self.events.append("arch-after")


def test_deferred_loader_registers_only_when_armed(monkeypatch, tmp_path):
    loader = _deferred_loader(tmp_path, defer_registration=True)
    model = FakeModel([])
    events = []
    loader._delegate = _RecordingDelegate(model, events)
    monkeypatch.setattr(loader_module, "_arch_placement", _RecordingArch(events))
    monkeypatch.setattr(loader_module, "_DEFERRED_REGISTRATIONS", [])

    def register(finalized, timing_config):
        assert finalized is model
        assert timing_config.defer_registration
        events.append("register")
        return {"unique_storage_count": 1}

    monkeypatch.setattr(loader_module, "register_model_storages", register)
    assert loader.load_model(vllm_config=object(), model_config=object()) is model
    # Loading leaves the model unregistered: its launches run the original kernels.
    assert events == ["arch-before", "delegate"]
    assert loader_module.arm_deferred_registration() == 1
    assert events == ["arch-before", "delegate", "register", "arch-after"]
    # Arming twice registers nothing again.
    assert loader_module.arm_deferred_registration() == 0
    assert events.count("register") == 1


def test_loader_without_deferral_registers_while_loading(monkeypatch, tmp_path):
    loader = _deferred_loader(tmp_path)
    model = FakeModel([])
    events = []
    loader._delegate = _RecordingDelegate(model, events)
    monkeypatch.setattr(loader_module, "_arch_placement", _RecordingArch(events))
    monkeypatch.setattr(loader_module, "_DEFERRED_REGISTRATIONS", [])
    monkeypatch.setattr(loader_module, "register_model_storages",
                        lambda model, config: events.append("register"))
    loader.load_model(vllm_config=object(), model_config=object())
    assert events == ["arch-before", "delegate", "register", "arch-after"]
    assert loader_module.arm_deferred_registration() == 0


def test_deferred_registration_must_be_boolean(tmp_path):
    with pytest.raises(ValueError, match="defer_registration must be boolean"):
        _deferred_loader(tmp_path, defer_registration="yes")


def test_deferred_registration_refuses_the_strict_policy(tmp_path):
    # Strict policy runs every launch of a rewritten kernel instrumented,
    # including those before registration, so there is nothing to defer.
    with pytest.raises(ValueError, match="defer_registration requires"):
        _deferred_loader(tmp_path, defer_registration=True,
                         instrumentation_policy="strict")


def test_placement_selects_profile_and_fast_timing(tmp_path, monkeypatch):
    monkeypatch.setenv("HBFSIM_PLACEMENT", "i")
    monkeypatch.setenv("HBFSIM_FAST_PROFILE", "")
    chosen = loader_module.TimingConfig.from_mapping({"report_dir": str(tmp_path)})
    assert pathlib.Path(chosen.profile_path).name == "a4-interleaved.json"
    assert loader_module.os.environ["HBFSIM_PLACEMENT"] == "interleaved"
    assert chosen.timing_model == "fast"
    assert loader_module.os.environ["HBFSIM_FAST_PROFILE"] == chosen.profile_path


def test_side_by_side_keeps_registration_boundaries(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import arch_placement as ap
    cfg = tmp_path / "placement.json"
    cfg.write_text(json.dumps({"schema_version": 1, "arch": "a2",
                               "placement": {"policy": "static_hot", "hbm_budget_bytes": 0}}))
    monkeypatch.setenv(ap.ENV, str(cfg))
    monkeypatch.setattr(ap, "_SESSION", None)
    rows = [(SimpleNamespace(address=a, size=4096, tensors=[]), 4096) for a in (4096, 8192)]
    assert ap.plan_ranges(rows, str(tmp_path))[0] == [(4096, 8192)]
    assert ap.plan_registrations(rows, str(tmp_path))[0] == [(4096, 4096), (8192, 4096)]


def test_static_hot_charges_only_selected_prefixes():
    from types import SimpleNamespace
    import arch_placement as ap
    layers = [SimpleNamespace(address=i * 16384, size=16384, tensors=[{
        "name": f"layers.{i}.experts.w2_weight", "shape": [4, 2048],
        "stride": [2048, 1], "element_size": 2}]) for i in range(4)]
    selected = [(layer.address, 8192) for layer in layers]
    cold, record = ap.plan_static_hot(layers, selected, 16384, None)
    assert cold == selected[2:]
    assert record["resident_bytes"] == 16384


def test_nested_router_select_experts_reports_once():
    from types import SimpleNamespace
    import arch_placement as ap
    events = []
    router = SimpleNamespace(select_experts=lambda hidden_states, router_logits: (None, router_logits))
    layer = SimpleNamespace(router=router)
    model = SimpleNamespace(named_modules=lambda: [("model.layers.7.mlp.experts", layer)])
    callback = lambda layer, ids: events.append((layer, ids))
    assert ap.install_select_experts_hook(model, callback) == 1
    assert ap.install_select_experts_hook(model, callback) == 0
    assert router.select_experts(hidden_states=None, router_logits=[2, 5]) == (None, [2, 5])
    assert events == [(7, [2, 5])]


class FakeAllocator:
    """PyTorch's allocator: a request takes the free block with exactly its size, else new memory."""

    class OutOfMemoryError(RuntimeError):
        pass

    def __init__(self, blocks):
        self.blocks = [dict(address=a, size=s, state=state) for a, s, state in blocks]
        self.reserved = 0
        self.grown = 0x100000

    def memory_snapshot(self):
        return [{"segment_pool_id": (0, 0), "blocks": self.blocks},
                {"segment_pool_id": (0, 7), "blocks": [dict(address=0x2000, size=64, state="inactive")]}]

    def memory_reserved(self):
        return self.reserved

    def empty(self, size, dtype=None, device=None):
        block = next((b for b in self.blocks if b["state"] == "inactive" and b["size"] == size), None)
        if block is None:
            self.reserved += size
            self.grown += size
            block = dict(address=self.grown, size=size, state="inactive")
            self.blocks.append(block)
        block["state"] = "active_allocated"
        return FakeTensor(block)


class FakeTensor:
    def __init__(self, block):
        self.block = block

    def data_ptr(self):
        return self.block["address"]

    def numel(self):
        return self.block["size"]

    def __del__(self):
        self.block["state"] = "inactive"


def fake_torch(monkeypatch, blocks):
    allocator = FakeAllocator(blocks)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=allocator, empty=allocator.empty, uint8="uint8"))
    return allocator


def test_occupies_only_free_blocks_between_the_ranges(monkeypatch):
    allocator = fake_torch(monkeypatch, [
        (0x0800, 512, "inactive"),           # below the ranges, found first
        (0x1000, 4096, "active_allocated"),  # a weight
        (0x2000, 512, "inactive"), (0x2400, 2048, "inactive"),
        (0x3000, 4096, "active_allocated"),
        (0x4000, 2048, "inactive")])         # above
    kept, left = loader_module.occupy_gaps(0x1000, 0x4000)
    assert sorted(t.data_ptr() for t in kept) == [0x2000, 0x2400]
    assert left == 0 and allocator.reserved == 0
    states = {b["address"]: b["state"] for b in allocator.blocks}
    assert states[0x0800] == states[0x4000] == "inactive"
    kept.clear()
    assert {b["state"] for b in allocator.blocks if b["address"] in (0x2000, 0x2400)} == {"inactive"}


def test_gap_memory_is_bounded(monkeypatch):
    fake_torch(monkeypatch, [(0x2000, 512, "inactive"), (0x2400, 2048, "inactive")])
    kept, left = loader_module.occupy_gaps(0x1000, 0x4000, limit=1024)
    assert [t.numel() for t in kept] == [512] and left == 2048


def test_session_holds_the_gaps_until_it_closes(monkeypatch):
    allocator = fake_torch(monkeypatch, [(0x2000, 512, "inactive")])
    session = object.__new__(loader_module.NativeTimingSession)
    session._handle, session._ranges, session._gap_tensors = None, [(0x1000, 0x1000), (0x3000, 0x1000)], []
    monkeypatch.setenv("HBFSIM_OCCUPY_GAPS", "0")
    assert session.occupy_gaps() == {"occupied_bytes": 0, "left_bytes": 0}
    monkeypatch.delenv("HBFSIM_OCCUPY_GAPS")
    assert session.occupy_gaps() == {"occupied_bytes": 512, "left_bytes": 0}
    assert allocator.blocks[0]["state"] == "active_allocated"
    session.close()
    assert allocator.blocks[0]["state"] == "inactive"
