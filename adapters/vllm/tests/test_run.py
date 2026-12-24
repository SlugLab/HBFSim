import json
import os
import pathlib
import sys
from types import SimpleNamespace

import pytest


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


def test_decode_graphs_reach_the_engine_and_report(monkeypatch, tmp_path):
    import json

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"vocab_size": 1024}')
    monkeypatch.setenv("HBFSIM_VLLM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(run_module, "time_model_load", lambda timer: None)
    settings = []

    class Engine:
        def __init__(self, **kwargs):
            settings.append(kwargs)

        def generate(self, prompts, sampling, **kwargs):
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[4, 8])])
                    for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(
        LLM=Engine, SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils",
                        SimpleNamespace(EngineArgs=Engine))
    for graphs in (False, True):
        report = tmp_path / str(graphs)
        monkeypatch.setattr(sys, "argv", [
            "run.py", "--model", str(model), "--mode", "baseline",
            "--report-dir", str(report), "--num-prompts", "3", "--output-len", "2",
            *(["--cuda-graphs"] if graphs else [])])
        assert run_module.main() == 0
        assert settings[-1]["enforce_eager"] is not graphs
        if graphs:
            assert settings[-1]["compilation_config"] == {
                "mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [3]}
        else:
            assert "compilation_config" not in settings[-1]
        result = json.loads((report / "result.json").read_text())
        assert result.get("cuda_graphs", False) is graphs


def test_decode_graphs_reject_incompatible_requests(monkeypatch):
    import pytest

    for flags, reason in [
            (["--hbf-timing-model", "hybrid"], "fast"),
            (["--hbf-timing-model", "fast", "--output-len", "1"], "output-len"),
            (["--hbf-timing-model", "fast", "--num-prompts", "8",
              "--max-num-batched-tokens", "4"], "max-num-batched-tokens"),
            (["--hbf-timing-model", "fast", "--request-accounting",
              "--eval-delay-ns", "500"], "eval-delay-ns")]:
        monkeypatch.setattr(sys, "argv", _timing_argv("--cuda-graphs", *flags))
        args = run_module.parse_args()
        with pytest.raises(SystemExit, match=reason):
            run_module.validate_args(args)


def test_recapture_replaces_native_graph_without_running_warmups():
    import pytest

    settings = SimpleNamespace(cudagraph_num_of_warmups=2)
    model = SimpleNamespace(concrete_cudagraph_entries={1: "native"})
    runner = SimpleNamespace(model=model, compilation_config=settings)
    worker = SimpleNamespace(model_runner=runner)

    def record():
        assert not model.concrete_cudagraph_entries
        assert settings.cudagraph_num_of_warmups == 0
        model.concrete_cudagraph_entries[1] = "instrumented"

    runner.capture_model = record
    assert run_module.recapture_decode_graphs(worker) == 1
    assert model.concrete_cudagraph_entries == {1: "instrumented"}
    assert settings.cudagraph_num_of_warmups == 2

    runner.capture_model = lambda: None
    with pytest.raises(RuntimeError, match="no decode graph"):
        run_module.recapture_decode_graphs(worker)
    assert settings.cudagraph_num_of_warmups == 2
    assert model.concrete_cudagraph_entries == {1: "instrumented"}



_SETTLED = dict(schema="hbfsim-fast-settle-report-v1", mode="apply",
                page_bytes=4096, pages=19, timeouts=0)


def _fast_launcher(monkeypatch, tmp_path, payload, *flags):
    for key in ("HBFSIM_FAST_PROFILE", "HBFSIM_COMPREHENSIVE_RATIO",
                "HBFSIM_FAST_SETTLE_MODE", "HBFSIM_CAPACITY", "HBFSIM_PLACEMENT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HBFSIM_FAST_IMPL", "settle")

    report = tmp_path / "report"
    (tmp_path / "config.json").write_text('{"vocab_size": 1024}')
    monkeypatch.setenv("HBFSIM_VLLM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HBFSIM_INSTRUMENTATION_POLICY", "")
    monkeypatch.setattr(run_module, "time_model_load", lambda timer: None)
    events = []

    class Session:
        def close(self):
            events.append("close")
            if payload is not None:
                (report / "fast-settle-report.json").write_text(payload)

    session = Session()
    monkeypatch.setitem(sys.modules, "hbfsim_loader", SimpleNamespace(
        register=lambda: None, single_timing_session=lambda: session,
        wait_stats_snapshot=lambda: _stats(5)))
    monkeypatch.setitem(sys.modules, "triton_binding", SimpleNamespace(
        install_triton_binding=lambda *a, **kw: SimpleNamespace(bound_count=1)))

    class Engine:
        def __init__(self, **kwargs):
            pass

        def generate(self, prompts, sampling, **kwargs):
            events.append("generate")
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2])])]

        def __del__(self):
            events.append("engine released")

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(
        LLM=Engine, SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils",
                        SimpleNamespace(EngineArgs=Engine))
    monkeypatch.setattr(sys, "argv", _timing_argv(
        "--model", str(tmp_path), "--report-dir", str(report),
        "--hbf-timing-model", "fast", "--num-prompts", "1", "--output-len", "2", *flags))
    return report, events


def test_fast_launcher_flushes_pages_before_engine_teardown(monkeypatch, tmp_path):
    """A vLLM-held model can outlive gc.collect(); the CLI must close the session."""
    report, events = _fast_launcher(monkeypatch, tmp_path, json.dumps(_SETTLED))
    assert run_module.main() == 0
    assert events == ["generate", "close", "engine released"]
    assert json.loads((report / "fast-settle-report.json").read_text())["pages"] == 19


@pytest.mark.parametrize("payload", [
    None, "{", "[]", "{}", json.dumps(dict(_SETTLED, timeouts=1)),
    json.dumps(dict(_SETTLED, pages=False)), json.dumps(dict(_SETTLED, mode="accumulate")),
])
def test_graph_settle_rejects_missing_or_bad_report(monkeypatch, tmp_path, capsys, payload):
    report, events = _fast_launcher(monkeypatch, tmp_path, payload, "--cuda-graphs")
    report.mkdir()
    (report / "result.json").write_text('{"scientific_status":"COMPLETE"}')
    (report / "fast-settle-report.json").write_text(json.dumps(_SETTLED))
    with pytest.raises(SystemExit) as error:
        run_module.main()
    assert error.value.code == 70
    result = json.loads((report / "result.json").read_text())
    assert result["scientific_status"] == "INCOMPLETE"
    assert result["fast_settle_report_error"]
    assert json.loads(capsys.readouterr().out)["scientific_status"] == "INCOMPLETE"
    assert events.count("close") == 1
    previous, = report.glob("previous-*/fast-settle-report.json")
    assert json.loads(previous.read_text()) == _SETTLED


def test_eager_auto_settle_needs_a_new_report(monkeypatch, tmp_path):
    report, _ = _fast_launcher(monkeypatch, tmp_path, None)
    monkeypatch.delenv("HBFSIM_FAST_IMPL")
    monkeypatch.setenv("HBFSIM_FAST_PROFILE", str(ADAPTER.parents[1] / "configs/profiles/arch/a3.json"))
    with pytest.raises(SystemExit) as error:
        run_module.main()
    assert error.value.code == 70
    assert json.loads((report / "result.json").read_text())["scientific_status"] == "INCOMPLETE"


@pytest.mark.parametrize("impl,profile", [
    ("helper", "a3"), ("per-access", "a3"), ("auto", None), ("auto", "a3-single"),
])
def test_fast_helper_can_finish_without_settle(monkeypatch, tmp_path, impl, profile):
    report, _ = _fast_launcher(monkeypatch, tmp_path, None, "--cuda-graphs")
    monkeypatch.setenv("HBFSIM_FAST_IMPL", impl)
    if profile:
        monkeypatch.setenv("HBFSIM_FAST_PROFILE",
                           str(ADAPTER.parents[1] / f"configs/profiles/arch/{profile}.json"))
    assert run_module.main() == 0
    assert json.loads((report / "result.json").read_text())["scientific_status"] == "COMPLETE"


def test_graph_settle_allows_fresh_zero_pages_and_accumulate(monkeypatch, tmp_path):
    payload = json.dumps(dict(_SETTLED, pages=0, mode="accumulate"))
    report, _ = _fast_launcher(monkeypatch, tmp_path, payload, "--cuda-graphs")
    monkeypatch.setenv("HBFSIM_FAST_SETTLE_MODE", "accumulate")
    report.mkdir()
    (report / "fast-settle-report.json").write_text(json.dumps(_SETTLED))
    assert run_module.main() == 0
    assert json.loads((report / "result.json").read_text())["scientific_status"] == "COMPLETE"
    assert (report / "fast-settle-report.json").read_text() == payload
