#!/usr/bin/env python3
r"""Fast-path tier harness: one command per tier, one record format.

Tiers (docs/perf/fastpath.md):
  native   the workload without HBFSim (recorded inside every comparison)
  fast     real GPU execution with only the modeled HBF delay inserted
  complex  MQSim / timing futures / SASS / thermal / UCIe / TMA / capacity
This script drives the micro tier (benchmarks/cuda/access_cost_bench through
scripts/perf/run_access_cost.py) and the model tier (tests/gpu/run_arch_smoke.py,
native + zero_injected + nominal cells), captures the environment, writes a
"hbfsim.fastpath.v1" record to docs/perf/fastpath/ and appends its rows to
docs/perf/fastpath.md.

  run_tiers.py micro --build-dir B --bpftime-build-dir P --gpu-lock L \
      --profile configs/profiles/arch/a3.json --raw-dir R --round b0 --package i0
  run_tiers.py model --model-path Q --registration-label all \
      --include-pattern 'layers\.[0-9]+\.mlp\.experts\.w(13|2)_weight$' \
      --repeats 3 --gpu-lock L --raw-dir R --round b0 --package i0
  (--from-runner-json / --from-smoke-dir wrap existing raw results instead)
  run_tiers.py env --build-dir B    prints the environment record

Private paths and the host name never enter a record: --scrub PREFIX=TOKEN
(repeatable; the scratch root, the model directory) and the host name are
replaced before writing.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import pathlib
import platform
import re
import statistics
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
SCHEMA = "hbfsim.fastpath.v1"
PHASES = ("process_start", "imports", "weight_load", "registration", "init_engine",
          "warmup", "request", "teardown")
MODE_OF_KIND = {"native": "native", "zero": "zero_injected", "nominal": "nominal"}
TABLE_HEADER = (
    "| round | package | commit | tier | profile | case | mode | native ms | median ms (range) "
    "| dilation | ns / in-range lane | ns / out-of-range lane | outputs equal "
    "| added ns measured / expected | contended | record |\n"
    "|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---|---|\n")


@dataclasses.dataclass
class RecordMeta:
    round: str
    package: str
    commit: str
    dirty: bool
    build: dict
    bpftime_build: str
    env: dict
    base_commit: str | None = None


# ---------------------------------------------------------------- environment

def _run(argv, **kwargs):
    try:
        return subprocess.run(argv, text=True, capture_output=True, check=False,
                              timeout=60, **kwargs).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"unavailable: {error}"


def gpu_query():
    return _run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,"
                 "temperature.gpu,power.draw,utilization.gpu", "--format=csv,noheader"])


def compute_apps():
    return _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                 "--format=csv,noheader"])


def contended(apps: str | None) -> bool:
    """True when a compute-apps listing taken under the GPU lock, before the
    measured process started, shows any process (it is someone else's)."""
    if not apps:
        return False
    lines = [line.strip() for line in apps.splitlines() if line.strip()]
    return any(not line.lower().startswith("no running") and
               not line.lower().startswith("unavailable") for line in lines)


def git_state(root=REPO):
    """HEAD, whether the tree differs from it, and the status lines.  The
    record outputs (docs/perf/fastpath*, written by this script) do not count."""
    head = _run(["git", "-C", str(root), "rev-parse", "HEAD"])
    status = _run(["git", "-C", str(root), "status", "--porcelain", "--", ".",
                   ":(exclude)docs/perf/fastpath", ":(exclude)docs/perf/fastpath.md"])
    return head, bool(status), status


def cmake_flags(build_dir: pathlib.Path | None) -> dict:
    cache = (build_dir / "CMakeCache.txt") if build_dir else None
    flags = {}
    if cache and cache.is_file():
        for line in cache.read_text(errors="replace").splitlines():
            match = re.match(r"^((?:HBFSIM_ENABLE_|CMAKE_BUILD_TYPE|CMAKE_CXX_FLAGS|"
                             r"CMAKE_CUDA_FLAGS|CMAKE_CUDA_ARCHITECTURES)[A-Z_0-9]*):[A-Z]+=(.*)$",
                             line)
            if match:
                flags[match.group(1)] = match.group(2)
    return flags


def capture_env(build_dir=None, captured="run") -> dict:
    """Environment of a record.  captured: "run" (taken just before the runs)
    or "wrap" (taken when existing raw results were wrapped; the GPU state of
    each run is then in the raw results: gpu_before of each benchmark process,
    compute-apps-at-lock.csv of each smoke cell)."""
    return {
        "captured": captured,
        "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": platform.node(),
        "gpu": gpu_query(),
        "compute_apps_at_start": compute_apps(),
        "kernel": platform.release(),
        "python": sys.version.split()[0],
        "cmake_flags": cmake_flags(build_dir),
    }


def make_meta(args, build_dir, captured="run") -> RecordMeta:
    head, dirty, _ = git_state()
    flags = cmake_flags(build_dir)
    return RecordMeta(
        round=args.round, package=args.package, commit=head, dirty=dirty,
        build={"dir": str(build_dir) if build_dir else None, "cmake_flags": flags,
               "build_type": flags.get("CMAKE_BUILD_TYPE", "")},
        bpftime_build=str(getattr(args, "bpftime_build_dir", None) or
                          os.environ.get("HBFSIM_BPFTIME_BUILD_DIR", "")),
        env=capture_env(build_dir, captured), base_commit=args.base)


def sanitize(value, replacements: dict):
    """Replace private path prefixes and the host name in every string."""
    ordered = sorted(((k, v) for k, v in replacements.items() if k), key=lambda kv: -len(kv[0]))
    def clean(item):
        if isinstance(item, str):
            for old, new in ordered:
                item = item.replace(old, new)
            return item
        if isinstance(item, list):
            return [clean(x) for x in item]
        if isinstance(item, dict):
            return {k: clean(v) for k, v in item.items()}
        return item
    return clean(value)


# ------------------------------------------------------------ analytic delays

def layout_page_stats(layout: int, warps: int, iterations: int,
                      profile_page_bytes: int) -> dict:
    """Distinct profile pages per launch and the longest per-warp chain of
    first touches for the access_cost_bench layouts (access_cost_shape.hpp).

    Layout 0: warp w reads its own bench page (32 x iterations words) in
    iteration order, 128 B per iteration, so it meets bench_page / page
    profile pages one after another.  Layout 1: thread t reads iterations
    consecutive words at slot (t / warps) of bench page (t % warps); a slot
    (4 x iterations bytes) lies inside one profile page, so every lane meets
    its only page at its first access (chain 1).  The 32 slots of a bench page
    cover all of it, so both layouts touch the whole buffer."""
    bench_page = 32 * iterations * 4
    span = 4 * iterations
    if profile_page_bytes <= bench_page:
        if bench_page % profile_page_bytes or profile_page_bytes % 128:
            raise ValueError("profile page must divide the bench page and be a multiple of 128 B")
        per_bench_page = bench_page // profile_page_bytes
        distinct = warps * per_bench_page
    else:
        if profile_page_bytes % bench_page:
            raise ValueError("bench page must divide a profile page larger than it")
        per_bench_page = 1
        distinct = math.ceil(warps * bench_page / profile_page_bytes)
    if layout == 0:
        chain = per_bench_page
    elif layout == 1:
        if profile_page_bytes % span:
            raise ValueError("a layout-1 slot would cross a profile page")
        chain = 1
    else:
        raise ValueError(f"unknown layout {layout}")
    return {"distinct_pages": distinct, "max_chain": chain}


def profile_timing(profile: dict) -> dict:
    pools = profile.get("pools") or []
    latency = profile.get("read_latency_ns")
    bandwidth = profile.get("aggregate_bandwidth_bytes_per_s")
    page = profile.get("page_bytes")
    if pools and len(pools) == 1:
        latency = pools[0].get("read_latency_ns", latency)
        bandwidth = pools[0].get("bandwidth_bytes_per_s", bandwidth)
        page = pools[0].get("page_bytes", page)
    return {"read_latency_ns": float(latency), "bandwidth_bytes_per_s": float(bandwidth),
            "page_bytes": int(page), "charge_filter": profile.get("charge_filter", "none")}


def micro_expected(timing: dict, layout: int, registered: bool, warps: int, iterations: int,
                   requests_per_launch: float | None) -> tuple[float, float, dict]:
    """(lower, upper) prescribed added time of one launch, and the inputs.

    per_launch_page charging: max(longest chain x latency, distinct pages x
    page transfer) (FP5 2.5).  Otherwise every warp instruction is a request
    group: max(iterations x latency, requests x transfer) <= added <=
    their sum (WAITACC 8.2 item 1)."""
    if not registered:
        return 0.0, 0.0, {"reason": "buffer not registered"}
    latency = timing["read_latency_ns"]
    transfer = timing["page_bytes"] / timing["bandwidth_bytes_per_s"] * 1e9
    if timing["charge_filter"] == "per_launch_page":
        stats = layout_page_stats(layout, warps, iterations, timing["page_bytes"])
        value = max(stats["max_chain"] * latency, stats["distinct_pages"] * transfer)
        return value, value, {**stats, "transfer_ns": transfer, "latency_ns": latency}
    requests = requests_per_launch or 0.0
    lower = max(iterations * latency, requests * transfer)
    upper = iterations * latency + requests * transfer
    return lower, upper, {"chain": iterations, "requests": requests,
                          "transfer_ns": transfer, "latency_ns": latency}


def within(measured, lower, upper, zero_cost_ns):
    tolerance = max(0.1 * upper, zero_cost_ns or 0.0)
    return lower - tolerance <= measured <= upper + tolerance, tolerance


# ------------------------------------------------------------------- records

def _envelope(tier, meta: RecordMeta, profile_path, profile_label):
    return {
        "schema": SCHEMA, "tier": tier, "round": meta.round, "package": meta.package,
        "commit": meta.commit, "base_commit": meta.base_commit, "dirty": meta.dirty,
        "build": meta.build, "bpftime_build": meta.bpftime_build, "env": meta.env,
        "profile": {"path": str(profile_path), "label": profile_label},
    }


def profile_label_of(path) -> str:
    name = pathlib.Path(path).stem
    if "flash" in name:
        return "flash"
    return name


def _gpu_before_lists(raw_mode: dict) -> list[dict]:
    if "gpu_before_per_process" in raw_mode:
        return raw_mode["gpu_before_per_process"]
    return [raw_mode["gpu_before"]] if "gpu_before" in raw_mode else []


def micro_record(runner: dict, meta: RecordMeta, profile_path, profile_label=None) -> dict:
    profile = json.loads(pathlib.Path(profile_path).read_text())
    timing = profile_timing(profile)
    native_raw = runner["raw"]["native"]
    warps = native_raw["warps"]
    iterations = native_raw["iterations_per_lane"]
    lanes = runner["summary"]["lane_accesses_per_launch"]
    shape = {case["name"]: case for case in native_raw["cases"]}
    busy = any(contended(state.get("compute_apps"))
               for mode in runner["raw"].values() for state in _gpu_before_lists(mode))
    modes = runner["summary"]["modes"]
    zero = modes.get("zero_injected", {}).get("cases", {})
    nominal_requests = {n: c.get("fast_requests_per_launch")
                        for n, c in modes.get("nominal", {}).get("cases", {}).items()}
    cases = []
    for mode, data in modes.items():
        raw_cases = {c["name"]: c for c in runner["raw"].get(mode, {}).get("cases", [])}
        for name, metrics in data["cases"].items():
            registered = bool(shape[name]["registered"])
            native_ms = metrics["native_median_ms"]
            median_ms = metrics["median_ms"]
            added_ns = (median_ms - native_ms) * 1e6
            outputs_equal = (shape[name].get("checksum_mismatches", 0) == 0 and
                             raw_cases.get(name, {}).get("checksum_mismatches", 0) == 0)
            case = {
                "name": name, "mode": mode, "launches": metrics["launches"],
                "native_ms": native_ms, "median_ms": median_ms,
                "p10_ms": metrics["p10_ms"], "p90_ms": metrics["p90_ms"],
                "dilation": median_ms / native_ms if native_ms > 0 else None,
                "ns_per_in_range_lane": added_ns / lanes if registered else None,
                "ns_per_out_of_range_lane": None if registered else added_ns / lanes,
                "requests": metrics.get("fast_requests_per_launch"),
                "service_requests_per_in_range_access":
                    metrics.get("service_requests_per_in_range_access"),
                "charged_pages": None,
                "expected_added_ns": None, "measured_added_ns": None,
                "outputs_equal": outputs_equal, "contended": busy,
            }
            if timing["charge_filter"] == "per_launch_page":
                # One request per (page, launch): requests are the charged pages.
                expected_pages = (layout_page_stats(shape[name]["layout"], warps, iterations,
                                                    timing["page_bytes"])["distinct_pages"]
                                  if registered else 0)
                case["charged_pages"] = case["requests"]
                case["expected_charged_pages"] = expected_pages
                case["charged_pages_match"] = case["requests"] == expected_pages
            if mode == "nominal":
                lower, upper, inputs = micro_expected(
                    timing, shape[name]["layout"], registered, warps, iterations,
                    nominal_requests.get(name))
                case["expected_added_ns"] = lower
                case["expected_upper_ns"] = upper
                case["expected_inputs"] = inputs
                if name in zero:
                    case["measured_added_ns"] = (median_ms - zero[name]["median_ms"]) * 1e6
                    zero_cost = (zero[name]["median_ms"] - zero[name]["native_median_ms"]) * 1e6
                    ok, tolerance = within(case["measured_added_ns"], lower, upper, zero_cost)
                    case["delay_within_tolerance"] = ok
                    case["tolerance_ns"] = tolerance
            cases.append(case)
    checks = [c["delay_within_tolerance"] for c in cases if "delay_within_tolerance" in c]
    pages = [c["charged_pages_match"] for c in cases if "charged_pages_match" in c]
    record = _envelope("micro", meta, profile_path, profile_label or profile_label_of(profile_path))
    record["profile"]["timing"] = timing
    record["cases"] = cases
    record["verdict"] = {
        "correctness_a": all(c["outputs_equal"] for c in cases),
        "correctness_b": None,
        "correctness_c": all(checks) if checks else None,
        "charged_pages_match": all(pages) if pages else None,
        "contended": busy,
        "runner_m1_violations": runner.get("m1_violations"),
    }
    record["raw"] = runner
    return record


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _parse_time(text):
    head, _, tail = text.strip().partition(".")
    if tail:   # date prints nanoseconds; fromisoformat takes microseconds
        digits = re.match(r"\d+", tail).group(0)
        text = f"{head}.{digits[:6]}{tail[len(digits):]}"
    return dt.datetime.fromisoformat(text)


def _cell(directory: pathlib.Path) -> dict:
    def load(path):
        return json.loads(path.read_text()) if path.is_file() else None
    status = load(directory / "status.json") or {}
    result = load(directory / "report" / "result.json")
    wall = after_lock = None
    try:
        wall = (_parse_time(status["finished"]) - _parse_time(status["started"])).total_seconds()
        stamp = directory / "lock-acquired"
        if stamp.is_file():
            after_lock = (_parse_time(status["finished"]) -
                          _parse_time(stamp.read_text())).total_seconds()
    except (KeyError, ValueError, TypeError):
        pass
    apps = directory / "compute-apps-at-lock.csv"
    return {"status": status, "result": result, "wall": wall, "after_lock": after_lock,
            "compute_apps": apps.read_text() if apps.is_file() else None}


def model_record(smoke_dirs, meta: RecordMeta, profile_path, registration: str,
                 profile_label=None) -> dict:
    per_mode: dict[str, list] = {}
    native_tokens = {}
    for index, smoke in enumerate(map(pathlib.Path, smoke_dirs)):
        manifest = json.loads((smoke / "matrix" / "manifest.json").read_text())
        for cell in manifest["cells"]:
            info = _cell(smoke / "matrix" / "cells" / cell["id"])
            info.update({"smoke": index, "id": cell["id"], "kind": cell["kind"]})
            mode = MODE_OF_KIND.get(cell["kind"], cell["kind"])
            per_mode.setdefault(mode, []).append(info)
            if cell["kind"] == "native" and info["result"]:
                native_tokens[index] = info["result"].get("output_token_ids")
    native_s = _median([(c["result"] or {}).get("generation_seconds")
                        for c in per_mode.get("native", [])])
    cases = []
    for mode, cells in per_mode.items():
        results = [c["result"] or {} for c in cells]
        gens = [r.get("generation_seconds") for r in results]
        aggregate = [((r.get("access_accounting") or {}).get("access") or {}).get("aggregate") or {}
                     for r in results]
        in_range = _median([a.get("in_range_accesses") for a in aggregate])
        waits = [r.get("wait_stats") or {} for r in results]
        median_s = _median(gens)
        case = {
            "name": f"qwen-{registration}" if registration else "model", "mode": mode,
            "launches": None, "repeats": len(cells),
            "native_ms": native_s * 1e3 if native_s is not None else None,
            "median_ms": median_s * 1e3 if median_s is not None else None,
            "p10_ms": None, "p90_ms": None,
            "median_s": median_s, "min_s": min(g for g in gens if g is not None) if any(
                g is not None for g in gens) else None,
            "max_s": max(g for g in gens if g is not None) if any(
                g is not None for g in gens) else None,
            "native_s": native_s,
            "dilation": median_s / native_s if median_s and native_s else None,
            "ns_per_in_range_lane": ((median_s - native_s) * 1e9 / in_range
                                     if in_range and median_s is not None and native_s
                                     and mode != "native" else None),
            "ns_per_out_of_range_lane": None,
            "in_range_accesses": in_range,
            "out_of_range_accesses": _median([a.get("native_out_of_range_accesses")
                                              for a in aggregate]),
            "requests": _median([a.get("service_requests") for a in aggregate]),
            "charged_pages": None,
            "wait_stats": {k: _median([w.get(k) for w in waits]) for k in
                           ("wait_events", "charged_wait_ns", "realized_wait_ns",
                            "critical_wait_ns")} if mode != "native" else None,
            "expected_added_ns": None, "measured_added_ns": None,
            "tokens_equal": all(r.get("output_token_ids") == native_tokens.get(c["smoke"])
                                and r.get("output_token_ids") is not None
                                for r, c in zip(results, cells)),
            "outputs_equal": None,
            "states": [c["status"].get("state") for c in cells],
            "load_s": _median([r.get("load_seconds") for r in results]),
            "warmup_s": _median([r.get("warmup_seconds") for r in results]),
            "cell_wall_s": _median([c["wall"] for c in cells]),
            "cell_wall_after_lock_s": _median([c["after_lock"] for c in cells]),
            "phases": ({name: _median([(r.get("phases") or {}).get(name) for r in results])
                        for name in PHASES} if any(r.get("phases") for r in results) else None),
            "contended": any(contended(c["compute_apps"]) for c in cells),
            "cells": [c["id"] for c in cells],
        }
        case["outputs_equal"] = case["tokens_equal"]
        cases.append(case)
    by_mode = {c["mode"]: c for c in cases}
    ratio = None
    nominal, zero = by_mode.get("nominal"), by_mode.get("zero_injected")
    if nominal and zero and nominal["median_s"] is not None and zero["median_s"] is not None:
        nominal["measured_added_ns"] = (nominal["median_s"] - zero["median_s"]) * 1e9
        critical = (nominal["wait_stats"] or {}).get("critical_wait_ns")
        nominal["expected_added_ns"] = float(critical) if critical is not None else None
        if critical:
            ratio = nominal["measured_added_ns"] / critical
    dilation = zero["dilation"] if zero else None
    record = _envelope("model", meta, profile_path, profile_label or profile_label_of(profile_path))
    record["registration"] = registration
    record["cases"] = cases
    record["verdict"] = {
        "correctness_a": all(c["tokens_equal"] for c in cases if c["mode"] != "native"),
        "correctness_b": None,
        "correctness_c": (abs(ratio - 1.0) <= 0.2) if ratio is not None else None,
        "model_check_ratio": ratio,
        # FP5 2.5: enforced from the round in which kernel dilation is below 3x.
        "model_check_enforced": dilation is not None and dilation < 3.0,
        "all_cells_done": all(s == "DONE" for c in cases for s in c["states"]),
        "contended": any(c["contended"] for c in cases),
    }
    record["raw"] = {"smoke_dirs": [str(d) for d in smoke_dirs]}
    return record


# --------------------------------------------------------------------- table

def _fmt(value, spec):
    return "-" if value is None else format(value, spec)


def table_rows(record: dict, link: str) -> list[str]:
    rows = []
    short = (record["commit"] or "")[:7] + ("+" if record.get("dirty") else "")
    profile = record["profile"]["label"]
    if record["tier"] == "model":
        profile += f' / {record.get("registration")}'
    for case in record["cases"]:
        if record["tier"] == "model" and case.get("min_s") is not None:
            spread = f'{case["min_s"] * 1e3:.1f}-{case["max_s"] * 1e3:.1f}'
        else:
            spread = f'{_fmt(case.get("p10_ms"), ".3f")}-{_fmt(case.get("p90_ms"), ".3f")}'
        added = "-"
        if case.get("measured_added_ns") is not None or case.get("expected_added_ns") is not None:
            added = (f'{_fmt(case.get("measured_added_ns"), ".0f")} / '
                     f'{_fmt(case.get("expected_added_ns"), ".0f")}')
        equal = case.get("outputs_equal")
        rows.append(
            f'| {record["round"]} | {record["package"]} | {short} | {record["tier"]} | {profile} '
            f'| {case["name"]} | {case["mode"]} | {_fmt(case.get("native_ms"), ".4f")} '
            f'| {_fmt(case.get("median_ms"), ".3f")} ({spread}) | {_fmt(case.get("dilation"), ".1f")} '
            f'| {_fmt(case.get("ns_per_in_range_lane"), ".3f")} '
            f'| {_fmt(case.get("ns_per_out_of_range_lane"), ".3f")} '
            f'| {"-" if equal is None else ("yes" if equal else "NO")} | {added} '
            f'| {"yes" if case.get("contended") else "no"} | [{pathlib.Path(link).name}]({link}) |')
    return rows


def append_rows(table: pathlib.Path, rows: list[str]) -> None:
    text = table.read_text() if table.is_file() else TABLE_HEADER
    if not text.endswith("\n"):
        text += "\n"
    for row in rows:
        if row not in text:
            text += row + "\n"
    table.write_text(text)


def write_record(record: dict, args) -> pathlib.Path:
    replacements = {platform.node(): "<host>"}
    for item in args.scrub:
        prefix, _, token = item.partition("=")
        replacements[prefix] = token or "<scratch>"
    gpu = record["env"].get("gpu") or ""
    uuid = re.search(r"GPU-[0-9a-f-]{36}", gpu)
    if uuid:
        replacements[uuid.group(0)] = "<gpu-uuid>"
    record = sanitize(record, replacements)
    docs = pathlib.Path(args.docs_dir)
    tier = record["tier"]
    suffix = record["profile"]["label"]
    if tier == "model":
        suffix += f'-{record["registration"]}'
    name = (f'{record["round"]}-{record["package"]}-{(record["commit"] or "unknown")[:7]}'
            f'-{tier}-{suffix}.json')
    path = docs / "fastpath" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=False) + "\n")
    append_rows(docs / "fastpath.md", table_rows(record, f"fastpath/{name}"))
    return path


# ----------------------------------------------------------------------- CLI

def cmd_micro(args) -> int:
    build = pathlib.Path(args.build_dir).resolve()
    meta = make_meta(args, build, "wrap" if args.from_runner_json else "run")
    if args.from_runner_json:
        runner_path = pathlib.Path(args.from_runner_json)
    else:
        raw = pathlib.Path(args.raw_dir).resolve()
        raw.mkdir(parents=True, exist_ok=True)
        label = args.profile_label or profile_label_of(args.profile)
        runner_path = raw / f"{args.round}-{args.package}-micro-{label}.json"
        argv = [sys.executable, str(REPO / "scripts/perf/run_access_cost.py"),
                "--build-dir", str(build), "--bpftime-build-dir", str(args.bpftime_build_dir),
                "--profile", str(args.profile), "--modes", args.modes, "--cases", args.cases,
                "--process-per-case", "--out", str(runner_path),
                "--warmup", str(args.warmup), "--launches", str(args.launches),
                "--min-launches", str(args.min_launches), "--case-seconds", str(args.case_seconds)]
        if args.gpu_lock:
            argv += ["--gpu-lock", str(args.gpu_lock)]
        if args.compare:
            argv += ["--compare", str(args.compare)]
        print("+", " ".join(argv), file=sys.stderr, flush=True)
        proc = subprocess.run(argv, cwd=REPO, check=False)
        if proc.returncode != 0:
            print(f"run_access_cost.py exited {proc.returncode}", file=sys.stderr)
            return proc.returncode
    runner = json.loads(runner_path.read_text())
    record = micro_record(runner, meta, args.profile, args.profile_label)
    path = write_record(record, args)
    print(json.dumps({"record": str(path), "verdict": record["verdict"]}, indent=2))
    return 0


def cmd_model(args) -> int:
    build = pathlib.Path(args.build_dir or os.environ.get("HBFSIM_BUILD_DIR", "")).resolve()
    meta = make_meta(args, build, "wrap" if args.from_smoke_dir else "run")
    smoke_dirs = [pathlib.Path(d) for d in args.from_smoke_dir]
    if not smoke_dirs:
        raw = pathlib.Path(args.raw_dir).resolve()
        for repeat in range(args.repeats):
            out = raw / f"{args.round}-{args.package}-model-{args.registration_label}-r{repeat}"
            argv = [sys.executable, str(REPO / "tests/gpu/run_arch_smoke.py"), "--out", str(out),
                    "--model", args.model, "--model-path", str(args.model_path),
                    "--archs", args.arch, "--input-len", str(args.input_len),
                    "--output-len", str(args.output_len),
                    "--instrumentation-policy", "partial",
                    "--cell-timeout", str(args.cell_timeout)]
            for pattern in args.include_pattern:
                argv += ["--include-pattern", pattern]
            if args.gpu_lock:
                argv += ["--gpu-lock", str(args.gpu_lock)]
            print("+", " ".join(argv), file=sys.stderr, flush=True)
            out.mkdir(parents=True, exist_ok=True)
            with (out / "smoke.out").open("w") as log:
                proc = subprocess.run(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                      check=False)
            print(f"smoke {out.name}: exit {proc.returncode}", file=sys.stderr, flush=True)
            smoke_dirs.append(out)
            if proc.returncode != 0:
                print((out / "smoke.out").read_text()[-3000:], file=sys.stderr)
                return proc.returncode
    profile = args.profile or (REPO / "configs/profiles/arch" / f"{args.arch}.json")
    record = model_record(smoke_dirs, meta, profile, args.registration_label, args.profile_label)
    path = write_record(record, args)
    print(json.dumps({"record": str(path), "verdict": record["verdict"]}, indent=2))
    return 0


def cmd_env(args) -> int:
    build = pathlib.Path(args.build_dir).resolve() if args.build_dir else None
    print(json.dumps(capture_env(build), indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--round", default="b0")
        p.add_argument("--package", default="i0")
        p.add_argument("--base", help="base commit the measured tree is built on")
        p.add_argument("--docs-dir", default=str(REPO / "docs/perf"))
        p.add_argument("--raw-dir", default=".", help="where raw runner/smoke output goes")
        p.add_argument("--gpu-lock")
        p.add_argument("--profile-label")
        p.add_argument("--scrub", action="append", default=[],
                       help="PREFIX=TOKEN replaced in the record (repeatable)")

    micro = sub.add_parser("micro")
    common(micro)
    micro.add_argument("--build-dir", required=True)
    micro.add_argument("--bpftime-build-dir",
                       default=os.environ.get("HBFSIM_BPFTIME_BUILD_DIR", ""))
    micro.add_argument("--profile", type=pathlib.Path,
                       default=REPO / "configs/profiles/hbf-flash-application16k-2tib.json")
    micro.add_argument("--modes", default="zero_injected,nominal")
    micro.add_argument("--cases", default="K1,K2,K3,K4,K5,K6")
    micro.add_argument("--warmup", type=int, default=5)
    micro.add_argument("--launches", type=int, default=30)
    micro.add_argument("--min-launches", type=int, default=2)
    micro.add_argument("--case-seconds", type=int, default=300)
    micro.add_argument("--compare", type=pathlib.Path)
    micro.add_argument("--from-runner-json", type=pathlib.Path)
    micro.set_defaults(func=cmd_micro)

    model = sub.add_parser("model")
    common(model)
    model.add_argument("--build-dir")
    model.add_argument("--model", default="qwen3-30b")
    model.add_argument("--model-path")
    model.add_argument("--arch", default="a3")
    model.add_argument("--profile", type=pathlib.Path,
                       help="profile the cells used (default configs/profiles/arch/<arch>.json)")
    model.add_argument("--registration-label", default="all")
    model.add_argument("--include-pattern", action="append", default=[])
    model.add_argument("--input-len", type=int, default=2)
    model.add_argument("--output-len", type=int, default=2)
    model.add_argument("--repeats", type=int, default=3)
    model.add_argument("--cell-timeout", type=float, default=3000)
    model.add_argument("--from-smoke-dir", action="append", default=[])
    model.set_defaults(func=cmd_model)

    env = sub.add_parser("env")
    env.add_argument("--build-dir")
    env.set_defaults(func=cmd_env)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
