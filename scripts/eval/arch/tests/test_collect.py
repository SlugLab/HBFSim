"""Tests for scripts/eval/arch/collect.py on synthetic raw outputs.

Requirement: collect.py turns raw run outputs into
<figure-data dir>/overrides/<run>__<fig>.json, one file per
figure id, in exactly the figure-data shape the plotting pipeline
merges: {"source": path, fig: {"panels": {panel: {"series": {name: {"y": [...]}}}}}},
y aligned to the figure's x list, null where no measurement exists.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import collect  # noqa: E402
import run_matrix as rm  # noqa: E402

FIXTURES = HERE / "fixtures"
NATIVE_STEP = {"qwen3-30b": 0.030, "olmoe-1b-7b": 0.010}   # s per decode step
PREFILL = 0.050                                            # s, added to every run
OVERHEAD = 2.0                                             # instrumentation s per step
WAIT = {"a1": 0.002, "a2": 0.001, "a3": 0.004, "a4-pcie": 0.009, "a4-nvlink": 0.003,
        "nvme-1x20": 0.040, "nvme-4x20": 0.016, "nvme-1x100": 0.012}  # modeled s per step


def synthetic_generation(cell):
    """Generation seconds a perfect run would report for this cell."""
    steps = cell["output_len"]
    native = NATIVE_STEP[cell["model"]] * steps + PREFILL
    if cell["kind"] == "native":
        return native
    wait = 0.0
    if cell["kind"] == "nominal":
        wait = WAIT[cell["arch"]] * steps
        if cell["prefetch"] == "same_layer":
            wait *= 0.5
        if cell["sweep"].get("param") == "read_latency_ns":
            wait *= cell["sweep"]["value"] / 20000
    return native + OVERHEAD * steps + wait


def make_results(tmp_path, preset, repeats=2, tpot="diff", break_cell=None, extra=()):
    out = tmp_path / preset
    rm.main(["--preset", preset, "--out", str(out), "--write-plan", "--repeats", str(repeats),
             "--tpot-method", tpot, *extra])
    manifest = json.loads((out / "manifest.json").read_text())
    for cell in manifest["cells"]:
        cdir = out / "cells" / cell["id"]
        result = {"generation_seconds": synthetic_generation(cell), "output_len": cell["output_len"],
                  "num_prompts": cell["batch"], "scientific_status": "COMPLETE",
                  "request_terminal_status": "success", "output_token_ids_sha256": "same",
                  "access_accounting": {"access": {"aggregate": {"service_requests": 10,
                                                                  "modeled_admitted_bytes": 4096}}}}
        if break_cell and break_cell(cell):
            result["output_token_ids_sha256"] = "different"
        (cdir / "report" / "result.json").write_text(json.dumps(result))
        if cell["kind"] != "native" and cell["prefetch"] != "none":
            (cdir / "report" / "arch-runtime.json").write_text(json.dumps(
                {"prefetch": {"api_status": "AVAILABLE", "prefetch_calls": 12},
                 "routing_hook": {"calls": 96}}))
        (cdir / "status.json").write_text(json.dumps({"state": "DONE"}))
    return out


def load_overrides(out_dir, run):
    return {p.name.split("__")[1][:-5]: json.loads(p.read_text())
            for p in out_dir.glob(f"{run}__*.json")}


def test_eq3_override_has_normalized_tpot_aligned_to_the_figure(tmp_path):
    results = make_results(tmp_path, "eq3")
    out = tmp_path / "overrides"
    assert collect.main(["--results", str(results), "--run", "r1", "--out-dir", str(out)]) == 0
    ov = load_overrides(out, "r1")["eq3_arch"]
    assert ov["source"] == str(results / "manifest.json")
    series = ov["eq3_arch"]["panels"]["qwen_b1"]["series"]["HBFSim"]["y"]
    assert len(series) == 8
    a4 = collect.LAYOUT["eq3_arch"]["x"].index("A4-PCIe")
    expected = (NATIVE_STEP["qwen3-30b"] + WAIT["a4-pcie"]) / NATIVE_STEP["qwen3-30b"]
    assert math.isclose(series[a4], expected, rel_tol=1e-9)
    assert set(ov["eq3_arch"]["panels"]) == {"qwen_b1", "qwen_b16", "olmoe_b1"}


def test_tpot_difference_removes_prefill(tmp_path):
    results = make_results(tmp_path, "eq3", repeats=1)
    table = collect.cell_table(collect.load_cells([results]))
    native = next(c for c in table.values() if c["kind"] == "native" and c["phase"] == "decode")
    assert math.isclose(native["step_s"], NATIVE_STEP[native["model"]], rel_tol=1e-9)


def test_total_method_divides_by_output_tokens(tmp_path):
    results = make_results(tmp_path, "eq3", repeats=1, tpot="total")
    table = collect.cell_table(collect.load_cells([results]))
    native = next(c for c in table.values() if c["kind"] == "native" and c["model"] == "olmoe-1b-7b")
    assert math.isclose(native["step_s"], (NATIVE_STEP["olmoe-1b-7b"] * 8 + PREFILL) / 8, rel_tol=1e-9)


def test_cells_whose_tokens_differ_from_native_are_excluded(tmp_path):
    results = make_results(tmp_path, "eq3", repeats=1,
                           break_cell=lambda c: c["kind"] == "nominal" and c["arch"] == "a3")
    out = tmp_path / "overrides"
    collect.main(["--results", str(results), "--run", "r2", "--out-dir", str(out)])
    y = load_overrides(out, "r2")["eq3_arch"]["eq3_arch"]["panels"]["qwen_b1"]["series"]["HBFSim"]["y"]
    assert y[collect.LAYOUT["eq3_arch"]["x"].index("A3")] is None
    summary = json.loads((results / "collect-summary.json").read_text())
    assert any("tokens differ" in reason for reason in summary["invalid"].values())


def test_eq4_prefetch_reports_exposed_wait_per_token_in_ms(tmp_path):
    results = make_results(tmp_path, "eq4_prefetch", repeats=1)
    out = tmp_path / "overrides"
    collect.main(["--results", str(results), "--run", "pf", "--out-dir", str(out)])
    series = load_overrides(out, "pf")["eq4_prefetch"]["eq4_prefetch"]["panels"]["qwen_b1"]["series"]
    a1 = series["A1"]["y"]
    assert math.isclose(a1[0], WAIT["a1"] * 1000, rel_tol=1e-9)
    assert math.isclose(a1[1], WAIT["a1"] * 500, rel_tol=1e-9)


def test_prefetch_cells_without_the_runtime_api_are_rejected(tmp_path):
    results = make_results(tmp_path, "eq4_prefetch", repeats=1)
    for path in results.glob("cells/*pf-same_layer*/report/arch-runtime.json"):
        path.write_text(json.dumps({"prefetch": {"api_status": "API_UNAVAILABLE", "prefetch_calls": 0}}))
    out = tmp_path / "overrides"
    collect.main(["--results", str(results), "--run", "pf2", "--out-dir", str(out)])
    a1 = load_overrides(out, "pf2")["eq4_prefetch"]["eq4_prefetch"]["panels"]["qwen_b1"]["series"]["A1"]["y"]
    assert a1[1] is None and a1[0] is not None


def test_eq4_budget_reports_tpot_ms_with_a0_reference(tmp_path):
    results = make_results(tmp_path, "eq4_budget", repeats=1)
    out = tmp_path / "overrides"
    collect.main(["--results", str(results), "--run", "b", "--out-dir", str(out)])
    series = load_overrides(out, "b")["eq4_budget"]["eq4_budget"]["panels"]["qwen_b1"]["series"]
    assert all(math.isclose(v, NATIVE_STEP["qwen3-30b"] * 1000) for v in series["A0"]["y"])
    assert math.isclose(series["A2"]["y"][3], (NATIVE_STEP["qwen3-30b"] + WAIT["a2"]) * 1000)


def test_eq2_cost_splits_native_overhead_and_wait(tmp_path):
    results = make_results(tmp_path, "eq2", repeats=1, tpot="total")
    out = tmp_path / "overrides"
    collect.main(["--results", str(results), "--run", "c", "--out-dir", str(out)])
    panel = load_overrides(out, "c")["eq2_cost"]["eq2_cost"]["panels"]["cost"]["series"]
    x = collect.LAYOUT["eq2_cost"]["x"]
    q = x.index("Qwen3-30B FAST")
    native = (NATIVE_STEP["qwen3-30b"] * 8 + PREFILL) / 8
    assert math.isclose(panel["Native"]["y"][q], native)
    assert math.isclose(panel["Instrumentation overhead"]["y"][q], OVERHEAD)
    assert math.isclose(panel["Exposed modeled wait"]["y"][q], WAIT["a3"])
    assert panel["Host service"]["y"][q] == 0.0
    assert panel["Native"]["y"][x.index("Qwen3-30B reference")] is None


def test_eq5_latency_panel_and_link_markers(tmp_path):
    results = make_results(tmp_path, "eq5", repeats=1, extra=["--max-sm-clock-mhz", "2000"])
    eq3 = make_results(tmp_path, "eq3", repeats=1)
    out = tmp_path / "overrides"
    collect.main(["--results", str(results), "--results", str(eq3), "--run", "s", "--out-dir", str(out)])
    panels = load_overrides(out, "s")["eq5_sens"]["eq5_sens"]["panels"]
    lat = panels["latency"]["series"]["A3"]["y"]
    base = NATIVE_STEP["qwen3-30b"]
    assert math.isclose(lat[0], (base + WAIT["a3"] * 2000 / 20000) / base, rel_tol=1e-9)
    link = panels["link"]["series"]
    assert link["NVMe-4x20"]["y"][collect.LAYOUT["eq5_sens_link"]["x"].index(80)] is not None
    assert panels["compute"]["series"]["A1"]["y"][2] is not None


def test_eq1_stall_from_microbenchmark_raw(tmp_path):
    out = tmp_path / "overrides"
    assert collect.main(["--eq1", str(FIXTURES / "eq1"), "--run", "m", "--out-dir", str(out)]) == 0
    ov = load_overrides(out, "m")["eq1_stall"]
    panel = ov["eq1_stall"]["panels"]["single_warp"]["series"]
    assert panel["Native oracle"]["y"][0] == pytest.approx(20.0)
    assert panel["Native oracle"]["y"][3] == pytest.approx(0.0)
    assert panel["Wait at issue"]["y"][3] == pytest.approx(20.0)
    assert panel["HBFSim"]["y"][3] == pytest.approx(0.5)
    assert ov["eq1_stall"]["panels"]["full_grid"]["series"]["HBFSim"]["y"][1] is None


def test_overrides_match_the_pipeline_figure_data_when_present(tmp_path):
    figure_data = pathlib.Path(collect.FIGURE_DATA)
    if not figure_data.is_file():
        pytest.skip("figure-data.json not present")
    collect.check_layout(json.loads(figure_data.read_text()))


def test_layout_mismatch_is_an_error():
    with pytest.raises(collect.LayoutError):
        collect.check_layout({"eq3_arch": {"panels": {"qwen_b1": {"x": ["A1"], "series": {}}}}})


def add_wait_stats(results, factor):
    """Give every nominal and zero cell the on-device critical wait of its
    generation: factor x the modeled wait (nominal), 0 for the control."""
    manifest = json.loads((results / "manifest.json").read_text())
    for cell in manifest["cells"]:
        if cell["kind"] not in ("nominal", "zero"):
            continue
        path = results / "cells" / cell["id"] / "report" / "result.json"
        result = json.loads(path.read_text())
        steps = cell["output_len"]
        wait_s = WAIT[cell["arch"]] * steps * factor if cell["kind"] == "nominal" else 0.0
        result["wait_stats"] = {"status": "AVAILABLE", "critical_wait_ns": round(wait_s * 1e9),
                                "charged_wait_ns": round(wait_s * 1e9) * 3,
                                "realized_wait_ns": round(wait_s * 1e9) * 3, "wait_events": 7}
        path.write_text(json.dumps(result))


def test_tpot_is_native_plus_on_device_critical_wait(tmp_path):
    # One instrumented run gives native + critical_wait_ns; the
    # nominal-minus-zero difference stays only as a cross-check column.
    results = make_results(tmp_path, "eq3", repeats=1)
    add_wait_stats(results, 1.25)
    table = collect.cell_table(collect.load_cells([results]))
    rows = collect.repeats(table, lambda c: c["arch"] == "a4-pcie" and c["model"] == "qwen3-30b"
                           and c["batch"] == 1 and collect._is_base(c))
    assert len(rows) == 1
    row = rows[0]
    assert row["method"] == "critical_wait"
    assert math.isclose(row["exposed_s"], WAIT["a4-pcie"] * 1.25, rel_tol=1e-9)
    assert math.isclose(row["tpot_s"], NATIVE_STEP["qwen3-30b"] + WAIT["a4-pcie"] * 1.25, rel_tol=1e-9)
    assert math.isclose(row["exposed_difference_s"], WAIT["a4-pcie"], rel_tol=1e-9)
    out = tmp_path / "overrides"
    collect.main(["--results", str(results), "--run", "cw", "--out-dir", str(out)])
    summary = json.loads((results / "collect-summary.json").read_text())
    nominal = next(v for k, v in summary["cells"].items() if k.startswith("nominal.a4-pcie.")
                   and ".decode." in k and "qwen3-30b.b1." in k)
    assert math.isclose(nominal["wait_step_s"], WAIT["a4-pcie"] * 1.25, rel_tol=1e-9)


def test_without_wait_stats_tpot_falls_back_to_the_difference(tmp_path):
    results = make_results(tmp_path, "eq3", repeats=1)
    table = collect.cell_table(collect.load_cells([results]))
    rows = collect.repeats(table, lambda c: c["arch"] == "a1" and c["model"] == "qwen3-30b"
                           and c["batch"] == 1 and collect._is_base(c))
    assert rows and rows[0]["method"] == "difference"
    assert math.isclose(rows[0]["exposed_s"], WAIT["a1"], rel_tol=1e-9)


def test_summary_reports_tpot_as_native_plus_critical_wait_beside_the_difference(tmp_path, capsys):
    # The smoke run (native / zero_injected / nominal, total method) must show,
    # per nominal cell, TPOT = native step + on-device critical wait, with the
    # nominal-minus-zero difference next to it as a cross-check.
    results = make_results(tmp_path, "smoke", repeats=1, tpot="total")
    add_wait_stats(results, 1.25)
    assert collect.main(["--results", str(results), "--run", "sm",
                         "--out-dir", str(tmp_path / "overrides")]) == 0
    summary = json.loads((results / "collect-summary.json").read_text())
    rows = {row["cell"]: row for row in summary["tpot"]}
    nominal = next(c for c in rows if c.startswith("nominal.a3."))
    row = rows[nominal]
    steps = 8
    native_step = (NATIVE_STEP["olmoe-1b-7b"] * steps + PREFILL) / steps
    assert row["method"] == "critical_wait"
    assert math.isclose(row["native_step_s"], native_step, rel_tol=1e-9)
    assert math.isclose(row["critical_wait_step_s"], WAIT["a3"] * 1.25, rel_tol=1e-9)
    assert math.isclose(row["tpot_s"], native_step + WAIT["a3"] * 1.25, rel_tol=1e-9)
    assert math.isclose(row["nominal_minus_zero_step_s"], WAIT["a3"], rel_tol=1e-9)
    assert row["control"].startswith("zero.") and row["native"].startswith("native.")
    printed = capsys.readouterr().out
    assert nominal in printed and "TPOT" in printed and "nominal-zero" in printed
