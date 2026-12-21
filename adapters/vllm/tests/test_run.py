import os
import pathlib
import sys
from types import SimpleNamespace


ADAPTER = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADAPTER))

import run as run_module  # noqa: E402
from run import configure_environment, suppress_static_fatbin_scan  # noqa: E402


def test_suppression_is_scoped(monkeypatch):
    monkeypatch.delenv("BPFTIME_CUDA_DISABLE_CUOBJDUMP", raising=False)

    with suppress_static_fatbin_scan(enabled=True):
        assert os.environ["BPFTIME_CUDA_DISABLE_CUOBJDUMP"] == "1"

    assert "BPFTIME_CUDA_DISABLE_CUOBJDUMP" not in os.environ


def test_suppression_restores_existing_value(monkeypatch):
    monkeypatch.setenv("BPFTIME_CUDA_DISABLE_CUOBJDUMP", "custom")

    with suppress_static_fatbin_scan(enabled=True):
        assert os.environ["BPFTIME_CUDA_DISABLE_CUOBJDUMP"] == "1"

    assert os.environ["BPFTIME_CUDA_DISABLE_CUOBJDUMP"] == "custom"


def test_runner_forces_single_process_v1(monkeypatch, tmp_path):
    monkeypatch.setenv("HBFSIM_VLLM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("HBFSIM_BUILD_DIR", str(tmp_path / "build"))
    monkeypatch.delenv("HBFSIM_DAEMON_PATH", raising=False)

    configure_environment(tmp_path / "report")

    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert os.environ["VLLM_NO_USAGE_STATS"] == "1"
    assert os.environ["HBFSIM_DAEMON_PATH"] == str(
        tmp_path / "build" / "hbfsimd"
    )


def test_repository_commit_ignores_preload_logs(monkeypatch):
    commit = "a" * 40
    monkeypatch.setattr(
        run_module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            stdout=f"bpftime preload log\n{commit}\n"
        ),
    )

    assert run_module.repository_commit() == commit


def test_timing_model_defaults_to_hybrid(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--mode", "timing", "--model", "/model",
                      "--profile", "/profile.json", "--report-dir", "/report"]
    )
    assert run_module.parse_args().hbf_timing_model == "hybrid"


def test_explicit_request_timeout_reaches_loader_config(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys, "argv", [
            "run.py", "--mode", "timing", "--model", "/model",
            "--profile", "/profile.json", "--report-dir", "/report",
            "--request-timeout-ns", "300000000000",
        ],
    )
    args = run_module.parse_args()
    run_module.validate_args(args)
    policy = run_module.resolve_weight_policy(args)
    extra = run_module.timing_loader_extra(args, tmp_path / "report", policy)
    assert args.request_timeout_ns == 300_000_000_000
    assert extra["request_timeout_ns"] == 300_000_000_000
    assert extra["ring_capacity"] == 64


def test_request_timeout_must_be_positive(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", [
            "run.py", "--mode", "timing", "--model", "/model",
            "--profile", "/profile.json", "--report-dir", "/report",
            "--request-timeout-ns", "0",
        ],
    )
    args = run_module.parse_args()
    try:
        run_module.validate_args(args)
    except SystemExit as error:
        assert "request-timeout-ns must be positive" in str(error)
    else:
        raise AssertionError("zero request timeout was accepted")


def _stats(critical, charged=0, realized=0, events=0):
    return {"status": "AVAILABLE", "wait_events": events, "charged_wait_ns": charged,
            "realized_wait_ns": realized, "critical_wait_ns": critical}


def test_wait_stats_of_a_generation_are_the_counter_difference():
    delta = run_module.wait_stats_delta(_stats(100, 300, 280, 3), _stats(1100, 2300, 2280, 13))
    assert delta == _stats(1000, 2000, 2000, 10)


def test_wait_stats_unavailable_when_either_snapshot_is():
    missing = {"status": "UNAVAILABLE", "reason": "unsupported (5)"}
    assert run_module.wait_stats_delta(missing, _stats(1))["status"] == "UNAVAILABLE"
    assert run_module.wait_stats_delta(_stats(1), missing) == missing
    assert run_module.wait_stats_delta(None, None)["status"] == "UNAVAILABLE"


def test_wait_stats_snapshot_reads_the_loaded_timing_sessions(monkeypatch):
    fake = SimpleNamespace(wait_stats_snapshot=lambda: _stats(42))
    monkeypatch.setitem(sys.modules, "hbfsim_loader", fake)
    assert run_module.timing_wait_stats() == _stats(42)
    monkeypatch.delitem(sys.modules, "hbfsim_loader")
    assert run_module.timing_wait_stats()["status"] == "UNAVAILABLE"


class _FakeGate:
    """Launch-gate stand-in with the gate's rule: a separate access begin is
    refused while an eval-delay session is active outside a joint begin."""

    def __init__(self):
        self.calls = []
        self.eval_active = False
        self.access_active = False
        lib = self

        def fn(name, body):
            def call(*args):
                lib.calls.append(name)
                return body(*args)
            setattr(self, name, call)

        def eval_begin(delay, epoch, capacity):
            self.eval_active = True
            return 0

        def access_begin(epoch):
            if self.eval_active:
                return -1
            self.access_active = True
            return 0

        def joint_begin(delay, epoch, capacity):
            self.eval_active = self.access_active = True
            return 0

        def joint_snapshot(buffer, capacity):
            import json
            text = json.dumps({"status": "COMPLETE", "epoch": 1,
                               "access": {"status": "COMPLETE", "modeled_admitted_accesses": 7},
                               "eval_delay": {"status": "COMPLETE"}}).encode()
            if buffer is not None:
                buffer.value = text
            return len(text) + 1

        def access_snapshot(buffer, capacity):
            import json
            text = json.dumps({"status": "COMPLETE", "modeled_admitted_accesses": 7}).encode()
            if buffer is not None:
                buffer.value = text
            return len(text) + 1

        fn("hbfsim_eval_delay_begin_v1", eval_begin)
        fn("hbfsim_eval_delay_snapshot_v1", lambda b, c: -1)
        fn("hbfsim_eval_delay_abort_v1", lambda: 0)
        fn("hbfsim_access_accounting_begin_v2", access_begin)
        fn("hbfsim_access_accounting_snapshot_v2", access_snapshot)
        fn("hbfsim_access_accounting_abort_v2", lambda: 0)
        fn("hbfsim_request_accounting_begin_v1", joint_begin)
        fn("hbfsim_request_accounting_snapshot_v1", joint_snapshot)
        fn("hbfsim_request_accounting_abort_v1", lambda: 0)


def test_eval_delay_and_access_accounting_begin_as_one_joint_session():
    gate = _FakeGate()
    accounting = run_module.GateRequestAccounting(0, 1000, library=gate)
    accounting.begin(1)
    snapshot = accounting.snapshot()
    assert "hbfsim_request_accounting_begin_v1" in gate.calls
    assert "hbfsim_eval_delay_begin_v1" not in gate.calls
    assert "hbfsim_access_accounting_begin_v2" not in gate.calls
    assert snapshot["access"]["status"] == "COMPLETE"
    assert snapshot["eval_delay"]["status"] == "COMPLETE"


def test_access_accounting_alone_uses_the_access_session():
    gate = _FakeGate()
    accounting = run_module.GateRequestAccounting(-1, 1000, library=gate)
    accounting.begin(1)
    snapshot = accounting.snapshot()
    assert gate.calls[0] == "hbfsim_access_accounting_begin_v2"
    assert "hbfsim_request_accounting_begin_v1" not in gate.calls
    assert snapshot == {"access": {"status": "COMPLETE", "modeled_admitted_accesses": 7}}



def test_warmup_requests_record_their_own_wait_counters(monkeypatch):
    # The warm-up requests run without access accounting; their wait counters
    # are kept apart from the measured request's.
    counters = iter([_stats(10), _stats(40)])
    monkeypatch.setitem(sys.modules, "hbfsim_loader",
                        SimpleNamespace(wait_stats_snapshot=lambda: next(counters)))

    class FakeLLM:
        def generate(self, prompts, sampling, use_tqdm):
            token = SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7, 8])])
            return [token for _ in prompts]

    token_ids, seconds, wait = run_module.run_warmup(
        FakeLLM(), [{"prompt_token_ids": [1]}], None, 2, timing_enabled=True)
    assert token_ids == [[[7, 8]], [[7, 8]]]
    assert seconds >= 0
    assert wait == _stats(30)
    _, _, none = run_module.run_warmup(FakeLLM(), [], None, 1, timing_enabled=False)
    assert none is None


def test_repository_commit_is_read_from_the_adapter_checkout(tmp_path, monkeypatch):
    # The matrix runs each cell from its own results directory, outside any
    # checkout; the commit must still be the adapter's.
    monkeypatch.chdir(tmp_path)
    commit = run_module.repository_commit()
    assert len(commit) == 40 and commit != "unknown"



# --- --warmup-native: warm up with the original kernels, arm afterwards ---

def _timing_argv(*extra):
    return ["run.py", "--mode", "timing", "--model", "/model",
            "--profile", "/profile.json", "--report-dir", "/report", *extra]


def test_warmup_native_defers_registration_in_the_loader(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", _timing_argv(
        "--warmup-native", "--hbf-instrumentation-policy", "partial"))
    args = run_module.parse_args()
    run_module.validate_args(args)
    policy = run_module.resolve_weight_policy(args)
    extra = run_module.timing_loader_extra(args, tmp_path / "report", policy)
    assert extra["defer_registration"] is True


def test_without_warmup_native_the_loader_registers_at_load(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", _timing_argv("--hbf-instrumentation-policy", "partial"))
    args = run_module.parse_args()
    policy = run_module.resolve_weight_policy(args)
    extra = run_module.timing_loader_extra(args, tmp_path / "report", policy)
    assert "defer_registration" not in extra


def test_warmup_native_refuses_the_strict_policy(monkeypatch):
    monkeypatch.setattr(sys, "argv", _timing_argv(
        "--warmup-native", "--hbf-instrumentation-policy", "strict"))
    args = run_module.parse_args()
    run_module.validate_args(args)
    try:
        run_module.resolve_weight_policy(args)
    except SystemExit as error:
        assert "--warmup-native" in str(error)
    else:
        raise AssertionError("--warmup-native was accepted with the strict policy")


def test_warmup_native_needs_timing_mode(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "run.py", "--mode", "baseline", "--model", "/model", "--report-dir", "/report",
        "--warmup-native"])
    args = run_module.parse_args()
    try:
        run_module.validate_args(args)
    except SystemExit as error:
        assert "--warmup-native" in str(error)
    else:
        raise AssertionError("--warmup-native was accepted in baseline mode")


def test_warmup_native_arms_after_the_warmup(monkeypatch):
    events = []
    monkeypatch.setitem(sys.modules, "hbfsim_loader", SimpleNamespace(
        wait_stats_snapshot=lambda: events.append("counters") or _stats(0),
        arm_deferred_registration=lambda: events.append("arm") or 1))

    class FakeLLM:
        def generate(self, prompts, sampling, use_tqdm):
            events.append("generate")
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7])])]

    binder = SimpleNamespace(
        retry_gate_rejected=lambda: events.append("rebind") or (6, 0))
    token_ids, seconds, wait, arm_seconds = run_module.warm_up_then_arm(
        FakeLLM(), [{"prompt_token_ids": [1]}], None, 1, timing_enabled=True,
        arm_after_warmup=True, triton_binder=binder)
    # The warm-up ran before any range was registered: no counters to read.
    # The kernels loaded before arming are bound to their rewritten variants
    # only once the timing session exists.
    assert events == ["generate", "arm", "rebind"]
    assert token_ids == [[[7]]]
    assert wait is None and seconds >= 0 and arm_seconds >= 0


def test_without_warmup_native_nothing_is_armed(monkeypatch):
    events = []
    monkeypatch.setitem(sys.modules, "hbfsim_loader", SimpleNamespace(
        wait_stats_snapshot=lambda: _stats(0),
        arm_deferred_registration=lambda: events.append("arm") or 1))

    class FakeLLM:
        def generate(self, prompts, sampling, use_tqdm):
            events.append("generate")
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7])])]

    _, _, wait, arm_seconds = run_module.warm_up_then_arm(
        FakeLLM(), [{"prompt_token_ids": [1]}], None, 1, timing_enabled=True,
        arm_after_warmup=False)
    assert events == ["generate"]
    assert wait == _stats(0) and arm_seconds == 0.0


def test_warmup_native_fails_when_the_loader_deferred_nothing(monkeypatch):
    monkeypatch.setitem(sys.modules, "hbfsim_loader", SimpleNamespace(
        wait_stats_snapshot=lambda: _stats(0),
        arm_deferred_registration=lambda: 0))

    class FakeLLM:
        def generate(self, prompts, sampling, use_tqdm):
            return []

    try:
        run_module.warm_up_then_arm(FakeLLM(), [], None, 1, timing_enabled=True,
                                    arm_after_warmup=True)
    except RuntimeError as error:
        assert "nothing to register" in str(error)
    else:
        raise AssertionError("arming with no deferred registration was accepted")


def test_warmup_native_fails_when_a_kernel_stays_unbound(monkeypatch):
    # A kernel the gate still refuses would run uninstrumented in the
    # measured request without any error.
    monkeypatch.setitem(sys.modules, "hbfsim_loader", SimpleNamespace(
        wait_stats_snapshot=lambda: _stats(0), arm_deferred_registration=lambda: 1))

    class FakeLLM:
        def generate(self, prompts, sampling, use_tqdm):
            return []

    try:
        run_module.warm_up_then_arm(
            FakeLLM(), [], None, 1, timing_enabled=True, arm_after_warmup=True,
            triton_binder=SimpleNamespace(retry_gate_rejected=lambda: (5, 1)))
    except RuntimeError as error:
        assert "1 Triton kernel" in str(error)
    else:
        raise AssertionError("an unbound kernel after arming was accepted")


def test_placement_cli_defaults_to_fast(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["run.py", "--mode", "timing", "--placement", "d",
                                     "--model", "m", "--report-dir", str(tmp_path)])
    monkeypatch.delenv("HBFSIM_PLACEMENT", raising=False)
    args = run_module.parse_args()
    assert args.placement == "daisy-chain"
    assert pathlib.Path(args.profile).name == "a1.json"
    assert args.hbf_timing_model == "fast"


def test_legacy_matrix_infers_only_split_a2(monkeypatch, tmp_path):
    import json

    config = tmp_path / "arch-config.json"
    monkeypatch.delenv("HBFSIM_PLACEMENT", raising=False)
    monkeypatch.setenv("HBFSIM_ARCH_CONFIG", str(config))
    for arch, policy, expected in (("a2", "static_hot", "side-by-side"),
                                   ("a2", "all", None), ("a1", "static_hot", None)):
        profile = ADAPTER.parents[1] / f"configs/profiles/arch/{arch}.json"
        config.write_text(json.dumps({"schema_version": 1, "arch": arch,
                                      "placement": {"policy": policy}}))
        monkeypatch.setenv("HBFSIM_FAST_PROFILE", str(profile))
        monkeypatch.setattr(sys, "argv", ["run.py", "--mode", "timing", "--model", "m",
                                         "--report-dir", str(tmp_path), "--profile", str(profile),
                                         "--hbf-timing-model", "fast"])
        assert run_module.parse_args().placement == expected
        assert "HBFSIM_PLACEMENT" not in os.environ


def test_hybrid_controls(monkeypatch):
    import pytest
    argv = ["run.py", "--mode", "timing", "--model", "m", "--report-dir", "r"]
    monkeypatch.setattr(sys, "argv", argv + ["--comprehensive-ratio", "0.1", "--hybrid-seed", "42"])
    args = run_module.parse_args()
    assert (args.hbf_timing_model, args.comprehensive_ratio, args.hybrid_seed) == ("hybrid", 0.1, 42)
    for value in ("nan", "-0.1", "1.01"):
        monkeypatch.setattr(sys, "argv", argv + ["--comprehensive-ratio", value])
        with pytest.raises(SystemExit):
            run_module.parse_args()


def test_single_hbf_hybrid_uses_matching_device(monkeypatch):
    import json
    import pytest
    base = ["run.py", "--mode", "timing", "--model", "m", "--report-dir", "r", "--placement"]
    monkeypatch.setattr(sys, "argv", base + ["h"])
    fast = json.loads(pathlib.Path(run_module.parse_args().profile).read_text())
    monkeypatch.setattr(sys, "argv", base + ["h", "--comprehensive-ratio", "0.25"])
    args = run_module.parse_args()
    profile = json.loads(pathlib.Path(args.profile).read_text())
    assert args.hbf_timing_model == "hybrid" and not profile.get("pools")
    for key in ("capacity_bytes", "page_bytes", "read_latency_ns", "aggregate_bandwidth_bytes_per_s"):
        assert fast[key] == profile[key]
    monkeypatch.setattr(sys, "argv", base + ["i", "--comprehensive-ratio", "0.25"])
    with pytest.raises(SystemExit):
        run_module.parse_args()
