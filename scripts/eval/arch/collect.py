#!/usr/bin/env python3
"""Collect raw HBF architecture runs into figure-data overrides.

Inputs
  --results DIR   a run_matrix.py results directory (manifest.json + cells/*/report)
                  (repeatable: e.g. the EQ3 directory supplies EQ5's NVMe markers)
  --eq1 DIR       a run_eq1_micro.sh output directory (eq1_stall raw JSON files)
Output
  <out-dir>/<run>__<fig_id>.json, one file per figure id, in the override shape
  that the plotting pipeline merges:
      {"source": path, "<fig>": {"panels": {"<panel>": {"series": {"<name>": {"y": [...]}}}}}}
  y is aligned to the figure's x list (LAYOUT below = the pipeline's figure-data.json);
  null keeps the derived value.  A per-run collect-summary.json (per-cell metrics,
  rejected cells with the reason, repeat spread) is written into each results dir.

Definitions (time_scale = profile time_scale; 1 for every generated profile)
  step_s      seconds per decode step: diff method (T(out=8) - T(out=1)) / 7 when
              the prefill companion exists, else T / out
  wait step   on-device critical wait per decode step: result.json wait_stats
              critical_wait_ns (the largest cumulative charged wait of one warp
              per launch, summed over launches), split per step like step_s
  exposed     wait step / time_scale when the nominal cell carries wait_stats
              (method "critical_wait"); otherwise, and always as the cross-check
              column exposed_difference_s, (nominal step - zero-delay step) /
              time_scale (method "difference")
  TPOT        native step + exposed
  normalized  TPOT / native step of the same model, batch, repeat and SM clock
A cell is rejected when its result is missing or not COMPLETE, when its output
token ids differ from the matching native run, or when a prefetch policy ran
without the runtime prefetch API (arch-runtime.json api_status != AVAILABLE or
zero prefetch calls).
Not produced here: eq1_bytes (needs Nsight Compute DRAM bytes), eq4_breakdown
(needs per-component runtime counters), the reference-mode eq2 columns, and the
roofline / trace-replay series (derived by the plotting pipeline).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import statistics
import sys
from typing import Any, Callable

# Figure-data directory of the plotting pipeline (figure-data.json and
# overrides/); set HBFSIM_ARCH_FIGURE_DIR or pass --figure-data / --out-dir.
FIGURE_DIR = pathlib.Path(os.environ.get("HBFSIM_ARCH_FIGURE_DIR", "arch-figure-data"))
FIGURE_DATA = FIGURE_DIR / "figure-data.json"
FIGURE_OVERRIDES = FIGURE_DIR / "overrides"

LABEL = {"a0": "A0", "a1": "A1", "a2": "A2", "a3": "A3", "a4-pcie": "A4-PCIe",
         "a4-nvlink": "A4-NVLink", "nvme-1x20": "NVMe-1x20", "nvme-4x20": "NVMe-4x20",
         "nvme-1x100": "NVMe-1x100"}
ARCH_OF = {v: k for k, v in LABEL.items()}
TIMING_LABELS = ["A1", "A2", "A3", "A4-PCIe", "A4-NVLink", "NVMe-1x20", "NVMe-4x20", "NVMe-1x100"]
# Copy of the pipeline's figure-data.json x lists and series names (checked by check_layout).
LAYOUT: dict[str, dict[str, list]] = {
    "eq1_stall": {"x": [0, 5, 10, 20, 40, 80], "series": ["Native oracle", "Wait at issue", "HBFSim"]},
    "eq2_cost": {"x": ["OLMoE FAST", "OLMoE reference", "Qwen3-30B FAST", "Qwen3-30B reference"],
                 "series": ["Native", "Instrumentation overhead", "Exposed modeled wait",
                            "Host service", "Not split"]},
    "eq3_arch": {"x": TIMING_LABELS, "series": ["HBFSim"]},
    "eq4_budget": {"x": [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875],
                   "series": ["A0", "A1", "A2", "A4-PCIe"]},
    "eq4_prefetch": {"x": ["none", "same layer", "next layer"], "series": ["A1", "A4-PCIe", "NVMe-4x20"]},
    "eq5_sens_latency": {"x": [2, 10, 20, 50], "series": ["A1", "A2", "A3", "A4-PCIe", "A4-NVLink"]},
    "eq5_sens_bandwidth": {"x": [0.384, 1.536, 3.072], "series": ["A1", "A2", "A3"]},
    "eq5_sens_link": {"x": [20, 32, 64, 80, 100, 128, 450, 900],
                      "series": ["A4 (link sweep)", "NVMe-1x20", "NVMe-4x20", "NVMe-1x100"]},
    "eq5_sens_compute": {"x": [0.5, 0.75, 1], "series": TIMING_LABELS},
}
PANELS = {
    "eq1_stall": {"single_warp": "eq1_stall", "full_grid": "eq1_stall"},
    "eq2_cost": {"cost": "eq2_cost"},
    "eq3_arch": {"qwen_b1": "eq3_arch", "qwen_b16": "eq3_arch", "olmoe_b1": "eq3_arch"},
    "eq4_budget": {"qwen_b1": "eq4_budget"},
    "eq4_prefetch": {"qwen_b1": "eq4_prefetch"},
    "eq5_sens": {"latency": "eq5_sens_latency", "bandwidth": "eq5_sens_bandwidth",
                 "link": "eq5_sens_link", "compute": "eq5_sens_compute"},
}
WORKLOAD_PANEL = {"qwen_b1": ("qwen3-30b", 1), "qwen_b16": ("qwen3-30b", 16),
                  "olmoe_b1": ("olmoe-1b-7b", 1)}
PREFETCH_X = {"none": "none", "same_layer": "same layer", "next_layer": "next layer"}
NVME_LINK_X = {"nvme-1x20": 20, "nvme-4x20": 80, "nvme-1x100": 100}
EQ1_SERIES = {"Native oracle": "oracle_deferred", "Wait at issue": "hbf_sync", "HBFSim": "hbf_future"}


class LayoutError(ValueError):
    pass


def _same_x(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    for u, v in zip(a, b):
        if isinstance(u, (int, float)) and isinstance(v, (int, float)):
            if not math.isclose(float(u), float(v), rel_tol=1e-9, abs_tol=1e-12):
                return False
        elif u != v:
            return False
    return True


def check_layout(figure_data: dict) -> None:
    """Fail when the plotting pipeline's figure-data.json no longer matches LAYOUT."""
    for fig, panels in PANELS.items():
        if fig not in figure_data:
            raise LayoutError(f"figure-data lacks {fig}")
        for panel, key in panels.items():
            body = figure_data[fig].get("panels", {}).get(panel)
            if body is None:
                raise LayoutError(f"figure-data lacks {fig}/{panel}")
            if not _same_x(body.get("x", []), LAYOUT[key]["x"]):
                raise LayoutError(f"{fig}/{panel} x differs: {body.get('x')} vs {LAYOUT[key]['x']}")
            missing = set(LAYOUT[key]["series"]) - set(body.get("series", {}))
            if missing:
                raise LayoutError(f"{fig}/{panel} lacks series {sorted(missing)}")


def _read(path: pathlib.Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def load_cells(results: list[pathlib.Path]) -> list[dict]:
    cells = []
    for root in results:
        manifest = _read(root / "manifest.json")
        if manifest is None:
            raise SystemExit(f"{root} has no manifest.json")
        for cell in manifest["cells"]:
            cdir = root / "cells" / cell["id"]
            record = dict(cell)
            record["results_dir"] = str(root)
            record["result"] = _read(cdir / "report" / "result.json")
            record["runtime"] = _read(cdir / "report" / "arch-runtime.json")
            profile = _read(cdir / "profile.json")
            record["time_scale"] = int(profile["time_scale"]) if profile else 1
            cells.append(record)
    return cells


def _native_key(cell: dict) -> tuple:
    return (cell["model"], cell["batch"], cell.get("clock_mhz"), cell["phase"], cell["repeat"])


def cell_table(cells: list[dict]) -> dict[str, dict]:
    table = {c["id"]: dict(c) for c in cells}
    natives = {_native_key(c): c for c in table.values() if c["kind"] == "native"}
    for cell in table.values():
        result = cell["result"]
        reason = None
        if result is None:
            reason = "no result.json"
        elif result.get("scientific_status", "COMPLETE") != "COMPLETE" or \
                result.get("request_terminal_status", "success") != "success":
            reason = "result not COMPLETE"
        elif cell["kind"] != "native":
            native = natives.get(_native_key(cell))
            if native and native["result"] and result.get("output_token_ids_sha256") and \
                    native["result"].get("output_token_ids_sha256") and \
                    result["output_token_ids_sha256"] != native["result"]["output_token_ids_sha256"]:
                reason = "output tokens differ from native"
            elif cell.get("prefetch", "none") != "none":
                prefetch = (cell["runtime"] or {}).get("prefetch") or {}
                if prefetch.get("api_status") != "AVAILABLE" or not prefetch.get("prefetch_calls"):
                    reason = "prefetch policy ran without the runtime prefetch API"
        cell["valid"], cell["reason"] = reason is None, reason
        if result is not None:
            out = int(result.get("output_len", cell["output_len"]))
            cell["generation_s"] = float(result["generation_seconds"])
            cell["per_token_s"] = cell["generation_s"] / (out * int(cell["batch"]))
            wait = result.get("wait_stats") or {}
            if wait.get("status") == "AVAILABLE" and "critical_wait_ns" in wait:
                cell["critical_wait_s"] = float(wait["critical_wait_ns"]) / 1e9
    for cell in table.values():
        if "generation_s" not in cell:
            continue
        out = int(cell["output_len"])
        companion = table.get(cell.get("companion_id") or "")
        if companion and companion.get("valid") and "generation_s" in companion and out > 1:
            cell["step_s"] = (cell["generation_s"] - companion["generation_s"]) / (out - 1)
            cell["step_method"] = "diff"
            if "critical_wait_s" in cell and "critical_wait_s" in companion:
                cell["wait_step_s"] = (cell["critical_wait_s"] - companion["critical_wait_s"]) / (out - 1)
        else:
            cell["step_s"] = cell["generation_s"] / out
            cell["step_method"] = "total"
            if "critical_wait_s" in cell:
                cell["wait_step_s"] = cell["critical_wait_s"] / out
    return table


def repeats(table: dict, predicate: Callable[[dict], bool]) -> list[dict]:
    """Per-repeat measurements for valid nominal decode cells matching predicate."""
    natives = {_native_key(c): c for c in table.values() if c["kind"] == "native" and c["valid"]}
    rows = []
    for cell in table.values():
        if cell["kind"] != "nominal" or cell["phase"] != "decode" or not predicate(cell):
            continue
        control = table.get(cell["control_id"])
        native = natives.get(_native_key(cell))
        control_ok = bool(control and control["valid"])
        on_device = "wait_step_s" in cell
        if not (cell["valid"] and native and (control_ok or on_device)):
            continue
        scale = cell["time_scale"]
        difference = (cell["step_s"] - control["step_s"]) / scale if control_ok else None
        if on_device:
            exposed, method = cell["wait_step_s"] / scale, "critical_wait"
            tokens = int(cell["output_len"]) * int(cell["batch"])
            wait_per_token = cell["critical_wait_s"] / tokens / scale
        else:
            exposed, method = difference, "difference"
            wait_per_token = (cell["per_token_s"] - control["per_token_s"]) / scale
        tpot = native["step_s"] + exposed
        rows.append({"tpot_s": tpot, "native_s": native["step_s"], "exposed_s": exposed,
                     "method": method, "exposed_difference_s": difference,
                     "normalized": tpot / native["step_s"], "cell": cell, "control": control,
                     "native": native,
                     "per_token": {"native": native["per_token_s"],
                                   "overhead": (control["per_token_s"] - native["per_token_s"]
                                                if control_ok else None),
                                   "wait": wait_per_token}})
    return rows


def tpot_rows(table: dict) -> list[dict]:
    """Per nominal decode cell: TPOT = native step + exposed wait, with the
    on-device critical wait and the nominal-minus-zero difference side by side."""
    rows = []
    for row in repeats(table, lambda c: True):
        cell = row["cell"]
        rows.append({
            "cell": cell["id"], "native": row["native"]["id"],
            "control": row["control"]["id"] if row["control"] else None,
            "method": row["method"], "tpot_s": row["tpot_s"],
            "native_step_s": row["native_s"], "exposed_step_s": row["exposed_s"],
            "critical_wait_step_s": cell.get("wait_step_s"),
            "nominal_minus_zero_step_s": row["exposed_difference_s"],
            "normalized": row["normalized"]})
    return sorted(rows, key=lambda r: r["cell"])


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _spread(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else (0.0 if values else None)


def _is_base(cell: dict, budget: float | None = 0.5) -> bool:
    if cell["sweep"] or cell.get("clock_mhz") or cell["prefetch"] != "none":
        return False
    return budget is None or cell["arch"] == "a3" or cell.get("budget_fraction") == budget


class Builder:
    def __init__(self) -> None:
        self.figures: dict[str, dict] = {}
        self.spread: dict[str, float | None] = {}

    def put(self, fig: str, panel: str, series: str, index: int, values: list[float]) -> None:
        value = _mean(values)
        if value is None:
            return
        key = PANELS[fig][panel]
        body = self.figures.setdefault(fig, {"panels": {}})["panels"].setdefault(panel, {"series": {}})
        entry = body["series"].setdefault(series, {"y": [None] * len(LAYOUT[key]["x"])})
        entry["y"][index] = value
        self.spread[f"{fig}/{panel}/{series}/{LAYOUT[key]['x'][index]}"] = _spread(values)


def build_matrix_figures(table: dict, builder: Builder) -> None:
    # EQ3: TPOT normalized to A0, base configuration
    for panel, (model, batch) in WORKLOAD_PANEL.items():
        for index, label in enumerate(LAYOUT["eq3_arch"]["x"]):
            arch = ARCH_OF[label]
            rows = repeats(table, lambda c: c["arch"] == arch and c["model"] == model
                           and c["batch"] == batch and _is_base(c))
            builder.put("eq3_arch", panel, "HBFSim", index, [r["normalized"] for r in rows])
    # EQ4b: TPOT (ms) vs HBM budget, A0 reference line
    natives = [c["step_s"] * 1000 for c in table.values() if c["kind"] == "native" and c["valid"]
               and c["model"] == "qwen3-30b" and c["batch"] == 1 and c["phase"] == "decode"
               and not c.get("clock_mhz")]
    for index, fraction in enumerate(LAYOUT["eq4_budget"]["x"]):
        if any(c["kind"] == "nominal" and c.get("budget_fraction") == fraction and
               "eq4_budget" in c.get("eqs", []) for c in table.values()):
            builder.put("eq4_budget", "qwen_b1", "A0", index, natives)
        for label in ("A1", "A2", "A4-PCIe"):
            arch = ARCH_OF[label]
            rows = repeats(table, lambda c: c["arch"] == arch and c["model"] == "qwen3-30b"
                           and c["batch"] == 1 and _is_base(c, budget=fraction))
            builder.put("eq4_budget", "qwen_b1", label, index, [r["tpot_s"] * 1000 for r in rows])
    # EQ4c: exposed stall per token (ms) per prefetch policy
    for index, policy in enumerate(PREFETCH_X):
        for label in LAYOUT["eq4_prefetch"]["series"]:
            arch = ARCH_OF[label]
            rows = repeats(table, lambda c: c["arch"] == arch and c["model"] == "qwen3-30b"
                           and c["batch"] == 1 and c["prefetch"] == policy and not c["sweep"]
                           and not c.get("clock_mhz") and c.get("budget_fraction") == 0.5)
            builder.put("eq4_prefetch", "qwen_b1", label, index, [r["exposed_s"] * 1000 for r in rows])
    # EQ5 sensitivity panels
    def sweep_rows(arch: str, param: str, value: float) -> list[dict]:
        return repeats(table, lambda c: c["arch"] == arch and c["model"] == "qwen3-30b"
                       and c["batch"] == 1 and c["prefetch"] == "none"
                       and c["sweep"].get("param") == param
                       and math.isclose(float(c["sweep"]["value"]), value, rel_tol=1e-9))
    for index, us in enumerate(LAYOUT["eq5_sens_latency"]["x"]):
        for label in LAYOUT["eq5_sens_latency"]["series"]:
            rows = sweep_rows(ARCH_OF[label], "read_latency_ns", us * 1000)
            builder.put("eq5_sens", "latency", label, index, [r["normalized"] for r in rows])
    for index, tbps in enumerate(LAYOUT["eq5_sens_bandwidth"]["x"]):
        for label in LAYOUT["eq5_sens_bandwidth"]["series"]:
            rows = sweep_rows(ARCH_OF[label], "per_stack_bandwidth_bytes_per_s", tbps * 1e12)
            builder.put("eq5_sens", "bandwidth", label, index, [r["normalized"] for r in rows])
    for index, gbps in enumerate(LAYOUT["eq5_sens_link"]["x"]):
        rows = sweep_rows("a4-pcie", "link_bandwidth_bytes_per_s", gbps * 1e9)
        builder.put("eq5_sens", "link", "A4 (link sweep)", index, [r["normalized"] for r in rows])
    for arch, gbps in NVME_LINK_X.items():
        rows = repeats(table, lambda c: c["arch"] == arch and c["model"] == "qwen3-30b"
                       and c["batch"] == 1 and _is_base(c))
        builder.put("eq5_sens", "link", LABEL[arch], LAYOUT["eq5_sens_link"]["x"].index(gbps),
                    [r["normalized"] for r in rows])
    for index, scale in enumerate(LAYOUT["eq5_sens_compute"]["x"]):
        for label in LAYOUT["eq5_sens_compute"]["series"]:
            rows = sweep_rows(ARCH_OF[label], "compute_scale", scale)
            builder.put("eq5_sens", "compute", label, index, [r["normalized"] for r in rows])
    # EQ2: seconds per output token split (GPU-local FAST model, A3 = all weights)
    for label, model in (("OLMoE FAST", "olmoe-1b-7b"), ("Qwen3-30B FAST", "qwen3-30b")):
        rows = repeats(table, lambda c: c["arch"] == "a3" and c["model"] == model
                       and c["batch"] == 1 and _is_base(c) and "eq2" in c.get("eqs", []))
        if not rows:
            continue
        index = LAYOUT["eq2_cost"]["x"].index(label)
        builder.put("eq2_cost", "cost", "Native", index, [r["per_token"]["native"] for r in rows])
        builder.put("eq2_cost", "cost", "Instrumentation overhead", index,
                    [r["per_token"]["overhead"] for r in rows
                     if r["per_token"]["overhead"] is not None])
        builder.put("eq2_cost", "cost", "Exposed modeled wait", index, [r["per_token"]["wait"] for r in rows])
        # FAST is GPU-local by construction: no host service, nothing left unsplit
        builder.put("eq2_cost", "cost", "Host service", index, [0.0])
        builder.put("eq2_cost", "cost", "Not split", index, [0.0])


def load_eq1(directory: pathlib.Path) -> list[dict]:
    docs = []
    for path in sorted(directory.rglob("*.json")):
        doc = _read(path)
        if isinstance(doc, dict) and doc.get("schema") == "hbfsim.eq1_stall.v1":
            doc["_path"] = str(path)
            docs.append(doc)
    return docs


def build_eq1_figure(docs: list[dict], builder: Builder, latency_us: float = 20,
                     loads: int = 1) -> None:
    def median_elapsed(doc: dict) -> float:
        return statistics.median(s["elapsed_ns_median"] for s in doc["samples"])
    groups: dict[tuple, dict[str, list[float]]] = {}
    for doc in docs:
        if doc.get("loads_per_thread") != loads:
            continue
        if doc["arm"] != "native" and not math.isclose(float(doc.get("latency_target_us", -1)), latency_us):
            continue
        key = (doc["grid"], float(doc["t_ind_us"]))
        groups.setdefault(key, {}).setdefault(doc["arm"], []).append(median_elapsed(doc))
    for (grid, t_ind), arms in groups.items():
        if grid not in PANELS["eq1_stall"] or "native" not in arms:
            continue
        xs = LAYOUT["eq1_stall"]["x"]
        if t_ind not in xs:
            continue
        native = statistics.median(arms["native"])
        for series, arm in EQ1_SERIES.items():
            if arm in arms:
                builder.put("eq1_stall", grid, series, xs.index(t_ind),
                            [(statistics.median(arms[arm]) - native) / 1000.0])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="collect HBF architecture runs into figure-data overrides")
    parser.add_argument("--results", action="append", default=[], type=pathlib.Path)
    parser.add_argument("--eq1", type=pathlib.Path)
    parser.add_argument("--run", required=True, help="override file prefix, e.g. gpu-2027-01-05")
    parser.add_argument("--out-dir", type=pathlib.Path, default=FIGURE_OVERRIDES)
    parser.add_argument("--figure-data", type=pathlib.Path, default=FIGURE_DATA,
                        help="figure-data.json used to verify the layout (skipped if absent)")
    parser.add_argument("--eq1-latency-us", type=float, default=20)
    parser.add_argument("--eq1-loads", type=int, default=1)
    args = parser.parse_args(argv)
    if not args.results and not args.eq1:
        parser.error("give --results and/or --eq1")
    if args.figure_data and args.figure_data.is_file():
        check_layout(json.loads(args.figure_data.read_text()))
    builder = Builder()
    sources: dict[str, str] = {}
    summary: dict[str, Any] = {"run": args.run, "results": [str(r) for r in args.results],
                               "cells": {}, "invalid": {}}
    if args.results:
        table = cell_table(load_cells([r.resolve() for r in args.results]))
        build_matrix_figures(table, builder)
        for cid, cell in table.items():
            summary["cells"][cid] = {k: cell.get(k) for k in (
                "kind", "arch", "model", "batch", "phase", "repeat", "valid", "reason",
                "generation_s", "step_s", "step_method", "per_token_s",
                "critical_wait_s", "wait_step_s")}
            if not cell["valid"]:
                summary["invalid"][cid] = cell["reason"]
        summary["tpot"] = tpot_rows(table)
        for fig in ("eq2_cost", "eq3_arch", "eq4_budget", "eq4_prefetch", "eq5_sens"):
            sources[fig] = str(args.results[0].resolve() / "manifest.json")
    if args.eq1:
        build_eq1_figure(load_eq1(args.eq1), builder, args.eq1_latency_us, args.eq1_loads)
        sources["eq1_stall"] = str(args.eq1.resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for fig, body in sorted(builder.figures.items()):
        path = args.out_dir / f"{args.run}__{fig}.json"
        path.write_text(json.dumps({"source": sources[fig], fig: body}, indent=1) + "\n")
        written.append(str(path))
    summary["written"] = written
    summary["repeat_stdev"] = builder.spread
    for root in args.results:
        (root / "collect-summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(written)} override file(s); {len(summary['invalid'])} cell(s) rejected")
    for row in summary.get("tpot", []):
        diff = row["nominal_minus_zero_step_s"]
        print(f"  {row['cell']}: TPOT {row['tpot_s'] * 1e3:.3f} ms = native "
              f"{row['native_step_s'] * 1e3:.3f} ms + exposed {row['exposed_step_s'] * 1e3:.3f} ms "
              f"({row['method']}); nominal-zero "
              + (f"{diff * 1e3:.3f} ms" if diff is not None else "n/a"))
    for path in written:
        print("  " + path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
