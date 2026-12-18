"""Tests for scripts/eval/arch/run_matrix.py (the dry run is testable here)."""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import run_matrix as rm  # noqa: E402

MODELS = {"qwen3-30b": "/models/qwen", "olmoe-1b-7b": "/models/olmoe"}


def cells(preset, **kw):
    return rm.build_cells(preset, **kw)


def by_kind(items, kind):
    return [c for c in items if c["kind"] == kind]


def test_eq3_covers_arch_by_model_batch_by_repeat():
    items = cells("eq3", repeats=3)
    nominal = by_kind(items, "nominal")
    timing_archs = [a for a in rm.ARCH_IDS if a != "a0"]
    combos = {(c["arch"], c["model"], c["batch"], c["repeat"]) for c in nominal if c["phase"] == "decode"}
    expected = {(a, m, b, r) for a in timing_archs for (m, b) in rm.EQ3_WORKLOADS for r in range(3)}
    assert combos == expected
    natives = {(c["model"], c["batch"], c["repeat"]) for c in by_kind(items, "native") if c["phase"] == "decode"}
    assert natives == {(m, b, r) for (m, b) in rm.EQ3_WORKLOADS for r in range(3)}


def test_every_nominal_cell_has_a_matched_zero_delay_control():
    items = cells("all", repeats=2)
    ids = {c["id"]: c for c in items}
    for cell in by_kind(items, "nominal"):
        control = ids[cell["control_id"]]
        assert control["kind"] == "zero"
        for key in ("model", "batch", "registration_key", "cache_budget", "prefetch", "repeat",
                    "phase", "output_len", "clock_mhz"):
            assert control[key] == cell[key], key


def test_controls_are_shared_per_registration_set():
    items = cells("eq3", repeats=1)
    zeros = by_kind(items, "zero")
    keys = [(c["model"], c["batch"], c["registration_key"], c["cache_budget"], c["prefetch"], c["phase"])
            for c in zeros]
    assert len(keys) == len(set(keys))
    # a1, a3, a4-*, nvme-* register every weight
    all_keys = {c["registration_key"] for c in by_kind(items, "nominal") if c["arch"] != "a2"}
    assert all_keys == {"all"}
    # the HBM-cache size changes the hit path, so cached architectures share
    # one control (same budget) and A3 (no cache) has its own
    nominal = by_kind(items, "nominal")
    cached = {c["control_id"] for c in nominal if c["arch"] in rm.CACHED_ARCHS
              and c["model"] == "qwen3-30b" and c["batch"] == 1 and c["phase"] == "decode"}
    a3 = {c["control_id"] for c in nominal if c["arch"] == "a3"
          and c["model"] == "qwen3-30b" and c["batch"] == 1 and c["phase"] == "decode"}
    assert len(cached) == 1 and len(a3) == 1 and cached != a3


def test_side_by_side_depends_on_a_routing_profile_cell():
    items = cells("eq3", repeats=1)
    ids = {c["id"]: c for c in items}
    for cell in (c for c in items if c["arch"] == "a2" and c["kind"] in ("nominal", "zero")):
        profile = ids[cell["requires"][0]]
        assert profile["kind"] == "routing_profile" and profile["model"] == cell["model"]
        assert cell["arch_config"]["placement"]["policy"] == "static_hot"
        assert cell["arch_config"]["placement"]["routing_counts_path"].endswith("routing-counts.json")


def test_prefill_companions_exist_for_tpot_difference():
    items = cells("eq3", repeats=1, tpot_method="diff")
    decode = [c for c in items if c["phase"] == "decode" and c["kind"] != "routing_profile"]
    prefill = {c["id"] for c in items if c["phase"] == "prefill"}
    for cell in decode:
        assert cell["companion_id"] in prefill
    total = cells("eq3", repeats=1, tpot_method="total")
    assert all(c["phase"] == "decode" for c in total)


def test_cells_are_deduplicated_across_eqs():
    eq3 = {c["id"] for c in cells("eq3", repeats=1)}
    pf = {c["id"] for c in cells("eq4_prefetch", repeats=1)}
    both = cells("all", repeats=1)
    assert len({c["id"] for c in both}) == len(both)
    shared = eq3 & pf
    assert shared  # e.g. A1 Qwen3-30B b1 with prefetch none
    merged = {c["id"]: c for c in both}
    assert any({"eq3", "eq4_prefetch"} <= set(merged[i]["eqs"]) for i in shared)


def test_eq4_budget_sweeps_fraction_for_a1_a2_a4pcie():
    items = by_kind(cells("eq4_budget", repeats=1), "nominal")
    seen = {(c["arch"], c["budget_fraction"]) for c in items if c["phase"] == "decode"}
    assert seen == {(a, f) for a in ("a1", "a2", "a4-pcie") for f in rm.BUDGET_SWEEP}


def test_eq4_prefetch_policies():
    items = by_kind(cells("eq4_prefetch", repeats=1), "nominal")
    seen = {(c["arch"], c["prefetch"]) for c in items if c["phase"] == "decode"}
    assert seen == {(a, p) for a in ("a1", "a4-pcie", "nvme-4x20") for p in ("none", "same_layer", "next_layer")}


def test_eq5_sweeps_carry_profile_overrides_and_clock_cells():
    items = cells("eq5", repeats=1, max_sm_clock_mhz=2000)
    lat = [c for c in items if c["sweep"].get("param") == "read_latency_ns" and c["kind"] == "nominal"]
    assert {c["sweep"]["value"] for c in lat} == {2000, 10000, 20000, 50000}
    assert all(c["profile_overrides"]["read_latency_ns"] == c["sweep"]["value"] for c in lat)
    clock = [c for c in items if c["sweep"].get("param") == "compute_scale"]
    assert {c["clock_mhz"] for c in clock} == {1000, 1500, 2000}
    assert any(c["kind"] == "native" for c in clock)  # A0 at every clock for normalization


def test_eq5_compute_scale_requires_max_clock():
    with pytest.raises(SystemExit):
        cells("eq5", repeats=1)


def test_dry_run_prints_commands_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "results"
    code = rm.main(["--preset", "smoke", "--out", str(out), "--dry-run",
                    "--model-path", "olmoe-1b-7b=/models/olmoe"])
    assert code == 0
    text = capsys.readouterr().out
    assert "adapters/vllm/run.py --mode baseline" in text
    assert "adapters/vllm/run_timing.sh" in text and "--eval-delay-ns" not in text
    assert "HBFSIM_HBF_WAIT_MODE=zero_injected" in text
    assert "HBFSIM_ARCH_CONFIG=" in text
    assert not out.exists()


def test_timing_command_uses_fast_model_and_request_accounting():
    items = cells("smoke", repeats=1)
    nominal = by_kind(items, "nominal")[0]
    argv = rm.command(nominal, pathlib.Path("/r"), MODELS)["argv"]
    assert argv[0].endswith("adapters/vllm/run_timing.sh")
    assert argv[argv.index("--hbf-timing-model") + 1] == "fast"
    assert "--request-accounting" in argv and "--eval-delay-ns" not in argv
    assert rm.command(nominal, pathlib.Path("/r"), MODELS)["env"].get(
        "HBFSIM_HBF_WAIT_MODE", "nominal") == "nominal"


def test_timed_cells_name_their_profile_for_the_fast_implementation():
    # The PTX pass picks settle or the helper from HBFSIM_FAST_PROFILE
    # (include/hbfsim/fast_impl.hpp); every timed cell names its own profile,
    # native cells run no pass.
    items = cells("eq3", repeats=1)
    out = pathlib.Path("/r")
    for cell in items:
        spec = rm.command(cell, out, MODELS)
        if cell["kind"] == "native":
            assert "HBFSIM_FAST_PROFILE" not in spec["env"]
        else:
            assert spec["env"]["HBFSIM_FAST_PROFILE"] == str(
                out / "cells" / cell["id"] / "profile.json")


def test_zero_control_runs_the_fast_path_with_zero_injected_wait():
    # The zero-delay control must take the same FAST path as its nominal cell
    # and skip only the wait; the known-delay branch (--eval-delay-ns) records
    # one trace entry per access and fails at its trace capacity.
    items = cells("eq3", repeats=1)
    controls = [c for c in items if c["kind"] in ("zero", "routing_profile")]
    assert controls
    for cell in controls:
        spec = rm.command(cell, pathlib.Path("/r"), MODELS)
        argv = spec["argv"]
        assert "--eval-delay-ns" not in argv
        assert argv[argv.index("--hbf-timing-model") + 1] == "fast"
        assert spec["env"]["HBFSIM_HBF_WAIT_MODE"] == "zero_injected"


def test_batch_sets_prompts_and_prefill_token_budget():
    cell = next(c for c in cells("eq3", repeats=1) if c["batch"] == 16 and c["kind"] == "native")
    argv = rm.command(cell, pathlib.Path("/r"), MODELS)["argv"]
    assert argv[argv.index("--num-prompts") + 1] == "16"
    assert int(argv[argv.index("--max-num-batched-tokens") + 1]) >= 16 * rm.INPUT_LEN


def test_write_plan_materializes_cell_files(tmp_path):
    out = tmp_path / "results"
    rm.main(["--preset", "smoke", "--out", str(out), "--write-plan",
             "--model-path", "olmoe-1b-7b=/models/olmoe"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["preset"] == "smoke" and manifest["cells"]
    cell = next(c for c in manifest["cells"] if c["kind"] == "nominal")
    cdir = out / "cells" / cell["id"]
    profile = json.loads((cdir / "profile.json").read_text())
    assert profile["hbfsim_arch"]["id"] == cell["arch"]
    config = json.loads((cdir / "arch-config.json").read_text())
    assert config["schema_version"] == 1 and config["arch"] == cell["arch"]
    assert json.loads((cdir / "cell.json").read_text())["id"] == cell["id"]


def test_execute_refuses_without_model_paths(tmp_path):
    with pytest.raises(SystemExit):
        rm.main(["--preset", "smoke", "--out", str(tmp_path / "r"), "--execute"])


def test_execute_runs_in_order_and_skips_done(tmp_path, monkeypatch):
    calls = []

    def fake_run(spec, cell_dir, timeout):
        calls.append(cell_dir.name)
        (cell_dir / "report").mkdir(parents=True, exist_ok=True)
        (cell_dir / "report" / "result.json").write_text("{}")
        return 0

    monkeypatch.setattr(rm, "run_one", fake_run)
    args = ["--preset", "smoke", "--out", str(tmp_path / "r"), "--execute",
            "--model-path", "olmoe-1b-7b=/models/olmoe", "--skip-env-check"]
    assert rm.main(args) == 0
    first = list(calls)
    assert first and all(not n.startswith("nominal") for n in first[:1])  # a native cell first
    calls.clear()
    assert rm.main(args) == 0
    assert calls == []  # all DONE


def _dry(capsys, *extra):
    code = rm.main(["--preset", "smoke", "--out", "/nonexistent/smoke", "--dry-run",
                    "--model-path", "qwen3-30b=/models/qwen", *extra])
    assert code == 0
    return capsys.readouterr().out


def test_smoke_preset_runs_a_chosen_model_and_architectures(capsys):
    # The GPU smoke on Qwen3-30B is three passes: native, the zero-injected
    # control and the nominal run of one architecture.
    text = _dry(capsys, "--smoke-model", "qwen3-30b", "--smoke-archs", "a3")
    ids = [line[2:] for line in text.splitlines() if line.startswith("# ") and "cells" not in line]
    assert len(ids) == 3, ids
    assert {i.split(".")[0] for i in ids} == {"native", "zero", "nominal"}
    assert all("qwen3-30b" in i for i in ids)
    assert any(i.startswith("nominal.a3.") for i in ids)


def test_smoke_lengths_reach_every_cell(capsys):
    text = _dry(capsys, "--smoke-model", "qwen3-30b", "--smoke-archs", "a3",
                "--input-len", "2", "--output-len", "2")
    commands = [line for line in text.splitlines() if line.startswith("(cd ")]
    assert len(commands) == 3
    for line in commands:
        assert "--input-len 2 " in line and "--output-len 2 " in line


def test_include_pattern_registers_only_the_selected_weights(capsys):
    text = _dry(capsys, "--smoke-model", "qwen3-30b", "--smoke-archs", "a3",
                "--hbf-include-pattern", r"layers\.0\.mlp\.experts\.")
    timed = [line for line in text.splitlines() if "run_timing.sh" in line]
    assert len(timed) == 2
    for line in timed:
        assert "--hbf-weight-selection include" in line
        assert "--hbf-include-pattern" in line and "--hbf-weight-selection all" not in line


def test_smoke_defaults_are_unchanged():
    items = cells("smoke", repeats=1)
    assert {c["model"] for c in items} == {"olmoe-1b-7b"}
    assert {c["arch"] for c in items} == {"a0", "a3", "a1"}
    nominal = by_kind(items, "nominal")[0]
    argv = rm.command(nominal, pathlib.Path("/r"), MODELS)["argv"]
    assert argv[argv.index("--input-len") + 1] == str(rm.INPUT_LEN)
    assert argv[argv.index("--hbf-weight-selection") + 1] == "all"



def test_gpu_lock_wraps_each_cell_in_flock(capsys):
    # Each cell takes the shared GPU lock for its own run only, so a long
    # matrix does not hold the GPU between cells.
    text = _dry(capsys, "--smoke-model", "qwen3-30b", "--smoke-archs", "a3",
                "--gpu-lock", "/locks/gpu.lock")
    commands = [line for line in text.splitlines() if line.startswith("(cd ")]
    assert len(commands) == 3
    for line in commands:
        assert "flock /locks/gpu.lock " in line


def test_no_gpu_lock_by_default(capsys):
    text = _dry(capsys, "--smoke-model", "qwen3-30b", "--smoke-archs", "a3")
    assert "flock" not in text


def test_gpu_lock_records_when_the_cell_got_the_lock(tmp_path):
    # The cell's wall time in status.json includes waiting for the shared lock;
    # the wrapper writes the time the lock was taken so the run can be timed alone.
    import subprocess
    argv = rm.locked(["true"], str(tmp_path / "gpu.lock"))
    assert argv[:2] == ["flock", str(tmp_path / "gpu.lock")]
    subprocess.run(argv, cwd=tmp_path, check=True)
    import datetime as dt
    stamp = (tmp_path / "lock-acquired").read_text().strip()
    assert dt.datetime.fromisoformat(stamp).tzinfo is not None



def _fake_nvidia_smi(tmp_path, body):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "nvidia-smi").write_text("#!/bin/sh\n" + body + "\n")
    (fake / "nvidia-smi").chmod(0o755)
    import os
    return dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}")


def test_gpu_lock_records_the_compute_apps_seen_under_the_lock(tmp_path):
    # A cell is contended when another process holds the GPU after the lock is
    # taken; the wrapper saves nvidia-smi's compute-apps list before the run.
    import subprocess
    env = _fake_nvidia_smi(tmp_path, "echo '4242, python3, 512 MiB'")
    argv = rm.locked(["sh", "-c", "echo ran > ran.txt"], str(tmp_path / "gpu.lock"))
    subprocess.run(argv, cwd=tmp_path, check=True, env=env)
    assert (tmp_path / "compute-apps-at-lock.csv").read_text().strip() == "4242, python3, 512 MiB"
    assert (tmp_path / "lock-acquired").is_file()
    assert (tmp_path / "ran.txt").read_text().strip() == "ran"


def test_gpu_lock_runs_the_cell_when_nvidia_smi_fails(tmp_path):
    import subprocess
    env = _fake_nvidia_smi(tmp_path, "exit 9")
    argv = rm.locked(["sh", "-c", "echo ran > ran.txt"], str(tmp_path / "gpu.lock"))
    subprocess.run(argv, cwd=tmp_path, check=True, env=env)
    assert (tmp_path / "ran.txt").read_text().strip() == "ran"
    assert (tmp_path / "lock-acquired").is_file()



def test_partial_policy_timing_cells_warm_up_with_the_original_kernels():
    # zero and nominal cells register their ranges after the warm-up request
    # (run.py --warmup-native); the routing profile keeps the instrumented
    # warm-up because its routing hook is installed at registration.
    items = cells("eq4_budget", repeats=1)
    for cell in items:
        argv = rm.command(cell, pathlib.Path("/r"), MODELS,
                          instrumentation_policy="partial")["argv"]
        expected = cell["kind"] in ("zero", "nominal")
        assert ("--warmup-native" in argv) == expected, cell["id"]


def test_strict_or_default_policy_keeps_the_instrumented_warmup():
    # Strict policy runs every rewritten launch instrumented; run.py refuses
    # --warmup-native with it (the vLLM driver's default policy is strict).
    items = cells("smoke", repeats=1)
    for policy in (None, "strict"):
        for cell in by_kind(items, "zero") + by_kind(items, "nominal"):
            argv = rm.command(cell, pathlib.Path("/r"), MODELS,
                              instrumentation_policy=policy)["argv"]
            assert "--warmup-native" not in argv


def test_instrumented_warmup_option_restores_the_instrumented_warmup():
    items = cells("smoke", repeats=1)
    for cell in by_kind(items, "zero") + by_kind(items, "nominal"):
        argv = rm.command(cell, pathlib.Path("/r"), MODELS, instrumentation_policy="partial",
                          instrumented_warmup=True)["argv"]
        assert "--warmup-native" not in argv


def test_instrumented_warmup_flag_reaches_the_commands(capsys):
    base = ["--preset", "smoke", "--out", "/tmp/x", "--dry-run",
            "--instrumentation-policy", "partial"]
    rm.main(base + ["--instrumented-warmup"])
    assert "--warmup-native" not in capsys.readouterr().out
    rm.main(base)
    assert "--warmup-native" in capsys.readouterr().out


def test_instrumented_repeats_limit_only_the_instrumented_cells():
    items = cells("eq2", repeats=5, instrumented_repeats=2)
    assert sorted({c["repeat"] for c in by_kind(items, "native")}) == [0, 1, 2, 3, 4]
    for kind in ("zero", "nominal"):
        assert sorted({c["repeat"] for c in by_kind(items, kind)}) == [0, 1]
    # Every nominal cell still has its zero-delay control.
    ids = {c["id"] for c in items}
    assert all(c["control_id"] in ids for c in by_kind(items, "nominal"))


def test_instrumented_repeats_default_to_the_repeats():
    assert cells("eq2", repeats=3) == cells("eq2", repeats=3, instrumented_repeats=3)


@pytest.mark.parametrize("value", ["0", "6"])
def test_instrumented_repeats_must_lie_between_one_and_the_repeats(value):
    with pytest.raises(SystemExit, match="instrumented-repeats"):
        rm.main(["--preset", "eq2", "--out", "/tmp/x", "--dry-run", "--repeats", "5",
                 "--instrumented-repeats", value])