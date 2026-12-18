"""Dry-run tests for run_eq1_micro.sh, run_eq2_cost.sh and tests/gpu/run_arch_smoke.py."""
from __future__ import annotations

import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ARCH = HERE.parent
REPO = HERE.parents[3]


def run(argv, **kw):
    return subprocess.run(argv, text=True, capture_output=True, check=False, **kw)


def test_eq1_dry_run_covers_the_plan_sweep(tmp_path):
    out = tmp_path / "eq1"
    proc = run(["bash", str(ARCH / "run_eq1_micro.sh"), "--dry-run", str(out)])
    assert proc.returncode == 0, proc.stderr
    text = proc.stdout
    for arm in ("native", "oracle_issue", "oracle_deferred", "hbf_sync", "hbf_future"):
        assert f"--arm {arm}" in text, arm
    for latency in (2, 10, 20, 50):
        assert f"eq1-L{latency}us.json" in text
    for t_ind in (0, 5, 10, 20, 40, 80):
        assert f"--t-ind-us {t_ind} " in text
    assert "--grid single_warp" in text and "--grid full_grid" in text
    assert "--loads 1 " in text and "--loads 4 " in text
    assert "ASSUMED ns/step" in text  # dry run cannot calibrate
    assert not out.exists()


def test_eq1_kernel_source_has_branch_free_target_and_oracles():
    source = (REPO / "benchmarks" / "cuda" / "eq1_stall.cu").read_text()
    assert "eq1_target" in source and "eq1_oracle" in source
    assert "%globaltimer" in source
    assert "timing_load_future_v1" in source and '"synchronous"' in source
    # the measured region = eq1_work (inlined MAD chain) + eq1_target
    target = source[source.index("std::uint32_t eq1_work("):source.index("void eq1_oracle_issue")]
    assert "#pragma unroll" in target
    assert " if " not in target and "while" not in target and "for (" not in target.replace(
        "#pragma unroll\n    for (", "")


def test_eq2_wrapper_dry_run_uses_eq2_preset(tmp_path):
    proc = run(["bash", str(ARCH / "run_eq2_cost.sh"), "--dry-run", "--out", str(tmp_path / "eq2")])
    assert proc.returncode == 0, proc.stderr
    assert "nominal.a3" in proc.stdout and "zero.all" in proc.stdout and "native.a0" in proc.stdout
    assert "qwen3-30b" in proc.stdout and "olmoe-1b-7b" in proc.stdout


def test_smoke_dry_run_lists_checks(tmp_path):
    proc = run([sys.executable, str(REPO / "tests" / "gpu" / "run_arch_smoke.py"), "--dry-run",
                "--out", str(tmp_path / "smoke"), "--olmoe", "/models/olmoe"])
    assert proc.returncode == 0, proc.stderr
    for step in ("gpu", "profiles", "prefetch_api", "matrix", "verify"):
        assert f"[{step}]" in proc.stdout, step


def _smoke_matrix_line(tmp_path, *extra):
    proc = run([sys.executable, str(REPO / "tests" / "gpu" / "run_arch_smoke.py"), "--dry-run",
                "--out", str(tmp_path / "smoke"), "--olmoe", "/models/olmoe", *extra])
    assert proc.returncode == 0, proc.stderr
    return next(line for line in proc.stdout.splitlines() if line.startswith("[matrix]"))


def test_smoke_matrix_runs_one_repeat_per_cell(tmp_path):
    # The smoke test is five cells (A0 native, A3 and A1 with their zero-delay
    # controls), one run each, whatever run_matrix.py's default repeat count is.
    assert " --repeats 1" in _smoke_matrix_line(tmp_path)


def test_smoke_forwards_the_instrumentation_policy_only_when_given(tmp_path):
    assert "--instrumentation-policy" not in _smoke_matrix_line(tmp_path)
    line = _smoke_matrix_line(tmp_path, "--instrumentation-policy", "partial")
    assert "--instrumentation-policy partial" in line


HARNESS_FILES = (
    ARCH / "run_matrix.py", ARCH / "collect.py", ARCH / "README.md",
    ARCH / "tests" / "test_collect.py", ARCH / "tests" / "test_run_matrix.py",
    REPO / "tests" / "gpu" / "run_arch_smoke.py",
    REPO / "adapters" / "vllm" / "run.py",
)


def test_harness_files_carry_no_internal_planning_labels():
    import re
    label = re.compile(r"track ?(P|H[a-z])\b|\bPLAN\b")
    hits = [f"{path.relative_to(REPO)}:{number}: {line.strip()}"
            for path in HARNESS_FILES
            for number, line in enumerate(path.read_text().splitlines(), 1)
            if label.search(line)]
    assert hits == []



def _load_smoke():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "run_arch_smoke", REPO / "tests" / "gpu" / "run_arch_smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_smoke_forwards_model_architectures_lengths_and_selection(tmp_path):
    proc = run([sys.executable, str(REPO / "tests" / "gpu" / "run_arch_smoke.py"), "--dry-run",
                "--out", str(tmp_path / "smoke"), "--model", "qwen3-30b", "--model-path", "/models/qwen",
                "--archs", "a3", "--input-len", "2", "--output-len", "2",
                "--include-pattern", "experts", "--warmup-requests", "0"])
    assert proc.returncode == 0, proc.stderr
    line = next(l for l in proc.stdout.splitlines() if l.startswith("[matrix]"))
    for part in ("--smoke-model qwen3-30b", "--model-path qwen3-30b=/models/qwen",
                 "--smoke-archs a3", "--input-len 2", "--output-len 2",
                 "--hbf-include-pattern experts", "--warmup-requests 0"):
        assert part in line, part


def _smoke_results(tmp_path, nominal_accesses=640, wait=True, zero_realized=0):
    import json
    out = tmp_path / "smoke"
    cells = [
        {"id": "native.a0.m", "kind": "native", "model": "m", "batch": 1, "repeat": 0},
        {"id": "zero.all.m", "kind": "zero", "model": "m", "batch": 1, "repeat": 0},
        {"id": "nominal.a3.m", "kind": "nominal", "model": "m", "batch": 1, "repeat": 0,
         "control_id": "zero.all.m"},
    ]
    (out / "matrix").mkdir(parents=True)
    (out / "matrix" / "manifest.json").write_text(json.dumps({"cells": cells}))
    gens = {"native": 1.0, "zero": 3.0, "nominal": 5.0}
    for cell in cells:
        report = out / "matrix" / "cells" / cell["id"] / "report"
        report.mkdir(parents=True)
        (report.parent / "status.json").write_text(json.dumps(
            {"state": "DONE", "started": "2026-01-01T00:00:00+00:00",
             "finished": "2026-01-01T00:01:40+00:00"}))
        result = {"generation_seconds": gens[cell["kind"]], "load_seconds": 20.0,
                  "warmup_seconds": gens[cell["kind"]] / 2, "warmup_requests": 1,
                  "warmup_wait_stats": {"status": "AVAILABLE", "critical_wait_ns": 50},
                  "output_token_ids": [[1, 2]]}
        if cell["kind"] != "native":
            accesses = nominal_accesses if cell["kind"] == "nominal" else 640
            result["access_accounting"] = {"access": {"aggregate": {
                "modeled_admitted_accesses": accesses}}}
            if wait:
                result["wait_stats"] = {
                    "status": "AVAILABLE", "wait_events": 10, "charged_wait_ns": 4000,
                    "critical_wait_ns": 2000 if cell["kind"] == "nominal" else 2000,
                    "realized_wait_ns": 3900 if cell["kind"] == "nominal" else zero_realized}
            (report / "registration.json").write_text(json.dumps({"arch_placement": {}}))
            (report / "arch-runtime.json").write_text("{}")
        (report / "result.json").write_text(json.dumps(result))
    return out


def test_smoke_verify_accepts_three_matching_passes_and_records_cost(tmp_path):
    import json
    smoke = _load_smoke()
    out = _smoke_results(tmp_path)
    assert smoke.verify(out) == []
    summary = json.loads((out / "smoke-summary.json").read_text())
    nominal = summary["passes"]["nominal.a3.m"]
    assert nominal["generation_seconds"] == 5.0
    assert nominal["process_wall_seconds"] == 100.0
    assert nominal["modeled_accesses"] == 640
    assert nominal["ns_per_modeled_access"] == 5.0e9 / 640
    assert nominal["overhead_ns_per_modeled_access"] == 4.0e9 / 640
    assert nominal["wait_stats"]["status"] == "AVAILABLE"
    # The warm-up request is the same request without access accounting.
    assert nominal["warmup_seconds"] == 2.5
    assert nominal["warmup_ns_per_modeled_access"] == 2.5e9 / 640
    assert nominal["warmup_wait_stats"] == {"status": "AVAILABLE", "critical_wait_ns": 50}


def test_smoke_summary_records_the_fast_implementation_of_each_pass(tmp_path):
    # The PTX pass records settle or helper (with the reason) per module in
    # pass-manifests.jsonl (include/hbfsim/fast_impl.hpp); the summary keeps it.
    import json
    smoke = _load_smoke()
    out = _smoke_results(tmp_path)
    cells = out / "matrix" / "cells"
    (cells / "nominal.a3.m" / "pass-manifests.jsonl").write_text(
        json.dumps({"kernel": "k", "fast_impl": "settle"}) + "\n")
    (cells / "zero.all.m" / "pass-manifests.jsonl").write_text(
        json.dumps({"kernel": "k", "fast_impl": "helper", "fast_impl_reason": "hbm_cache"}) + "\n" +
        json.dumps({"kernel": "k2", "fast_impl": "helper", "fast_impl_reason": "hbm_cache"}) + "\n")
    assert smoke.verify(out) == []
    summary = json.loads((out / "smoke-summary.json").read_text())["passes"]
    assert summary["nominal.a3.m"]["fast_impl"] == ["settle"]
    assert summary["zero.all.m"]["fast_impl"] == ["helper:hbm_cache"]


def test_smoke_verify_requires_modeled_accesses(tmp_path):
    smoke = _load_smoke()
    problems = smoke.verify(_smoke_results(tmp_path, nominal_accesses=0))
    assert any("modeled accesses" in p for p in problems), problems


def test_smoke_verify_requires_wait_stats(tmp_path):
    smoke = _load_smoke()
    problems = smoke.verify(_smoke_results(tmp_path, wait=False))
    assert any("wait_stats" in p for p in problems), problems


def test_smoke_verify_requires_the_zero_control_not_to_wait(tmp_path):
    smoke = _load_smoke()
    problems = smoke.verify(_smoke_results(tmp_path, zero_realized=5))
    assert any("realized" in p for p in problems), problems



def test_smoke_forwards_the_gpu_lock(tmp_path):
    proc = run([sys.executable, str(REPO / "tests" / "gpu" / "run_arch_smoke.py"), "--dry-run",
                "--out", str(tmp_path / "smoke"), "--olmoe", "/models/olmoe",
                "--gpu-lock", "/locks/gpu.lock"])
    assert proc.returncode == 0, proc.stderr
    line = next(l for l in proc.stdout.splitlines() if l.startswith("[matrix]"))
    assert "--gpu-lock /locks/gpu.lock" in line



def test_smoke_verify_uses_the_counters_not_the_wall_clock_difference(tmp_path):
    # With on-device counters the nominal-vs-control check is that the nominal
    # run really waited; a wall-clock difference of two long instrumented runs
    # is noise when the modeled wait is a small part of them.
    import json
    smoke = _load_smoke()
    out = _smoke_results(tmp_path)
    path = out / "matrix" / "cells" / "nominal.a3.m" / "report" / "result.json"
    result = json.loads(path.read_text())
    result["generation_seconds"] = 2.9      # below the control's 3.0 s
    path.write_text(json.dumps(result))
    assert smoke.verify(out) == []
    result["wait_stats"]["realized_wait_ns"] = 0
    path.write_text(json.dumps(result))
    assert any("did not wait" in p for p in smoke.verify(out))


def test_smoke_verify_without_counters_keeps_the_wall_clock_check(tmp_path):
    import json
    smoke = _load_smoke()
    out = _smoke_results(tmp_path, wait=False)
    path = out / "matrix" / "cells" / "nominal.a3.m" / "report" / "result.json"
    result = json.loads(path.read_text())
    result["generation_seconds"] = 2.9
    path.write_text(json.dumps(result))
    assert any("faster than its zero-delay control" in p for p in smoke.verify(out))


def test_smoke_verify_times_the_pass_from_when_it_got_the_gpu_lock(tmp_path):
    import json
    smoke = _load_smoke()
    out = _smoke_results(tmp_path)
    cell = out / "matrix" / "cells" / "nominal.a3.m"
    (cell / "lock-acquired").write_text("2026-01-01T00:00:40.000000000+00:00\n")
    assert smoke.verify(out) == []
    passes = json.loads((out / "smoke-summary.json").read_text())["passes"]
    assert passes["nominal.a3.m"]["process_wall_seconds"] == 100.0
    assert passes["nominal.a3.m"]["process_wall_after_lock_seconds"] == 60.0
    assert passes["zero.all.m"].get("process_wall_after_lock_seconds") is None


def test_smoke_takes_the_gpu_lock_for_the_prefetch_hit_check(tmp_path):
    proc = run([sys.executable, str(REPO / "tests" / "gpu" / "run_arch_smoke.py"), "--dry-run",
                "--out", str(tmp_path / "smoke"), "--olmoe", "/models/olmoe",
                "--gpu-lock", "/locks/gpu.lock"])
    assert proc.returncode == 0, proc.stderr
    line = next(l for l in proc.stdout.splitlines() if l.startswith("[prefetch_hit]"))
    assert line.startswith("[prefetch_hit] flock /locks/gpu.lock "), line



def _write_fast_artifacts(out, cell_id, opcodes=(), policies=("timing_backed",), mode="timing_backed"):
    import json
    cell = out / "matrix" / "cells" / cell_id
    (cell / "pass-manifests.jsonl").write_text(json.dumps(
        {"kernel": "k", "instrumented": True, "rewritten_instructions": 3,
         "unsupported_instructions": len(opcodes), "unsupported_opcodes": list(opcodes)}) + "\n")
    (cell / "coverage.jsonl").write_text("".join(
        json.dumps({"kernel": "k", "modeled": True, "range_policy": p}) + "\n" for p in policies))
    registration = cell / "report" / "registration.json"
    record = json.loads(registration.read_text())
    record["mode"] = mode
    registration.write_text(json.dumps(record))


def test_smoke_verify_rejects_tma_sites_in_fast_cells(tmp_path):
    smoke = _load_smoke()
    out = _smoke_results(tmp_path)
    _write_fast_artifacts(out, "zero.all.m", opcodes=(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile [tma_device_helpers_pending]",))
    problems = smoke.verify(out)
    assert any("TMA" in p and "zero.all.m" in p for p in problems), problems


def test_smoke_verify_rejects_capacity_ranges_in_fast_cells(tmp_path):
    smoke = _load_smoke()
    out = _smoke_results(tmp_path)
    _write_fast_artifacts(out, "nominal.a3.m", policies=("timing_backed", "capacity_unbacked"))
    problems = smoke.verify(out)
    assert any("capacity" in p and "nominal.a3.m" in p for p in problems), problems
    out2 = _smoke_results(tmp_path / "b")
    _write_fast_artifacts(out2, "nominal.a3.m", mode="capacity_backed")
    assert any("capacity" in p for p in smoke.verify(out2))


def test_smoke_summary_counts_tma_sites_and_capacity_ranges(tmp_path):
    import json
    smoke = _load_smoke()
    out = _smoke_results(tmp_path)
    _write_fast_artifacts(out, "zero.all.m", opcodes=("ld.global.nc.L1::no_allocate.v4.u32",))
    assert smoke.verify(out) == []
    passes = json.loads((out / "smoke-summary.json").read_text())["passes"]
    assert passes["zero.all.m"]["tma_sites"] == 0
    assert passes["zero.all.m"]["capacity_ranges"] == 0


def test_smoke_verify_complex_tier_allows_tma_and_capacity(tmp_path):
    smoke = _load_smoke()
    out = _smoke_results(tmp_path)
    _write_fast_artifacts(out, "zero.all.m", policies=("capacity_unbacked",), opcodes=(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile [tma_device_helpers_pending]",))
    assert smoke.verify(out, tier="complex") == []