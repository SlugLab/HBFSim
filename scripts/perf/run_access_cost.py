#!/usr/bin/env python3
"""Access-cost micro-benchmark driver.

Runs benchmarks/cuda/access_cost_bench natively (kernel not rewritten) and
under scripts/run_with_bpftime.sh (kernel rewritten, HBFSim FAST timing) and
reports, per case K1-K4, nanoseconds per modeled lane access and per warp call
and the helper's request counters. See docs/perf/access-cost.md.

Instrumented modes:
  nominal        the given profile unchanged (default: the time_scale-1 Flash
                 profile), HBFSIM_HBF_WAIT_MODE=nominal
  zero_injected  the same profile with HBFSIM_HBF_WAIT_MODE=zero_injected: the
                 FAST path computes and counts every request but skips the
                 wait, so (zero_injected - native) is helper cost
  floor          (not run by default) the profile with read_latency_ns = 1 and
                 a huge bandwidth; the stand-in used before zero_injected
                 existed (baseline record).

Usage:
  python3 scripts/perf/run_access_cost.py --gpu-lock <gpu lock> --build-dir B \
      --bpftime-build-dir P --out before.json [--compare earlier.json]
  (or wrap the whole command in flock <gpu lock> and omit --gpu-lock)
"""

import argparse
import copy
import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
import pathlib
import shlex
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = ROOT / "configs/profiles/hbf-flash-application16k-2tib.json"

# M1: acceptance thresholds for the fixed device helper.
K1_MAX_REQUESTS_PER_IN_RANGE_ACCESS = 1 / 16
MAX_RATIO_AFTER_BEFORE = {"K1": 0.25, "K2": 0.5, "K3": 0.1}
FLOOR_BANDWIDTH_BYTES_PER_S = 10**18
DEFAULT_MODES = "nominal,zero_injected"


def percentile(values, fraction):
    """Nearest-rank percentile of a non-empty list."""
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def floor_profile(profile):
    derived = copy.deepcopy(profile)
    derived["name"] = f'{profile.get("name", "profile")}-floor'
    derived["read_latency_ns"] = 1
    derived["aggregate_bandwidth_bytes_per_s"] = FLOOR_BANDWIDTH_BYTES_PER_S
    return derived


def mode_settings(mode, nominal_profile, floor_profile_path):
    """Profile path and extra environment of an instrumented mode."""
    if mode == "nominal":
        return nominal_profile, {"HBFSIM_HBF_WAIT_MODE": "nominal"}
    if mode == "zero_injected":
        return nominal_profile, {"HBFSIM_HBF_WAIT_MODE": "zero_injected"}
    if mode == "floor":
        return floor_profile_path, {"HBFSIM_HBF_WAIT_MODE": "nominal"}
    raise ValueError(f"unknown mode {mode}")


def _accounting(case):
    snapshot = case.get("access_accounting")
    if not snapshot:
        return None
    return snapshot.get("aggregate")


def case_launches(case, run):
    """Launches (warm-up + timed) behind a case's counters."""
    if "timed_launches" in case:
        return case["warmup_launches"] + case["timed_launches"]
    return run["warmup_launches"] + run["timed_launches"]


def case_metrics(native_case, instrumented_case, lane_accesses, launches_total):
    for case in (native_case, instrumented_case):
        if case.get("checksum_mismatches", 0) != 0:
            raise RuntimeError(f'{case["name"]}: checksum differs from the CPU reference')
    native_ms = median(native_case["kernel_ms"])
    instrumented_ms = median(instrumented_case["kernel_ms"])
    added_ns = (instrumented_ms - native_ms) * 1.0e6
    fast = (instrumented_case["stats_after"]["fast_requests"] -
            instrumented_case["stats_before"]["fast_requests"])
    modeled = (instrumented_case["stats_after"].get("fast_modeled_ns", 0) -
               instrumented_case["stats_before"].get("fast_modeled_ns", 0))
    metrics = {
        "launches": launches_total,
        "timed_launches": len(instrumented_case["kernel_ms"]),
        "median_ms": instrumented_ms,
        "p10_ms": percentile(instrumented_case["kernel_ms"], 0.10),
        "p90_ms": percentile(instrumented_case["kernel_ms"], 0.90),
        "native_median_ms": native_ms,
        "native_p10_ms": percentile(native_case["kernel_ms"], 0.10),
        "native_p90_ms": percentile(native_case["kernel_ms"], 0.90),
        "slowdown": instrumented_ms / native_ms if native_ms > 0 else None,
        "ns_per_lane_access": added_ns / lane_accesses,
        "ns_per_warp_call": added_ns * 32 / lane_accesses,
        "fast_requests_per_launch": fast / launches_total,
        "fast_requests_per_lane_access": fast / (launches_total * lane_accesses),
        "fast_modeled_ns_per_launch": modeled / launches_total,
        "service_requests_per_in_range_access": None,
        "accounting_per_launch": None,
        "critical_wait_ms_per_launch": None,
        "realized_wait_ms_per_launch": None,
    }
    waits = instrumented_case.get("wait_per_launch")
    if waits:
        metrics["critical_wait_ms_per_launch"] = median(
            [launch["critical_ns"] for launch in waits]) / 1.0e6
        metrics["realized_wait_ms_per_launch"] = median(
            [launch["realized_ns"] for launch in waits]) / 1.0e6
    counters = _accounting(instrumented_case)
    if counters is not None:
        metrics["accounting_per_launch"] = {
            key: value / launches_total for key, value in counters.items()}
        in_range = counters.get("in_range_accesses", 0)
        if in_range:
            metrics["service_requests_per_in_range_access"] = (
                counters.get("service_requests", 0) / in_range)
    return metrics


def summarize(native_run, instrumented_runs):
    native_cases = {case["name"]: case for case in native_run["cases"]}
    lanes = native_run["lane_accesses_per_launch"]
    summary = {"lane_accesses_per_launch": lanes, "modes": {}}
    for mode, run in instrumented_runs.items():
        if run["lane_accesses_per_launch"] != lanes:
            raise RuntimeError("native and instrumented runs use different shapes")
        cases = {}
        for case in run["cases"]:
            cases[case["name"]] = case_metrics(
                native_cases[case["name"]], case, lanes, case_launches(case, run))
        summary["modes"][mode] = {"cases": cases}
    summary["wait_delivery"] = wait_delivery(summary)
    return summary


def wait_delivery(summary):
    """Per case: time the nominal run adds over the zero-injected run (medians)
    against the median critical wait the device reported for nominal launches.
    The critical wait is the model's longest per-warp chain of charged waits;
    a ratio well below 1 means the instrumented kernel hid the waits."""
    modes = summary["modes"]
    if "nominal" not in modes or "zero_injected" not in modes:
        return {}
    delivery = {}
    zero_cases = modes["zero_injected"]["cases"]
    for name, nominal in modes["nominal"]["cases"].items():
        zero = zero_cases.get(name)
        if zero is None:
            continue
        added = nominal["median_ms"] - zero["median_ms"]
        critical = nominal["critical_wait_ms_per_launch"]
        delivery[name] = {
            "nominal_added_ms": added,
            "nominal_critical_wait_ms": critical,
            "added_over_critical": added / critical if critical else None,
        }
    return delivery


def _cost_mode(summary):
    modes = summary["modes"]
    for mode in ("zero_injected", "floor"):
        if mode in modes:
            return mode
    return next(iter(modes))


def check_m1(after, before=None):
    """Return the M1 violations of 'after' (optionally against 'before')."""
    violations = []
    mode = _cost_mode(after)
    cases = after["modes"][mode]["cases"]
    ratio = cases.get("K1", {}).get("service_requests_per_in_range_access")
    if ratio is None:
        violations.append(f"K1: no service_requests / in_range_accesses counters in mode {mode}")
    elif ratio > K1_MAX_REQUESTS_PER_IN_RANGE_ACCESS:
        violations.append(
            f"K1: service_requests / in_range_accesses = {ratio:.4f} "
            f"> {K1_MAX_REQUESTS_PER_IN_RANGE_ACCESS:.4f} (mode {mode})")
    if before is not None:
        before_cases = before["modes"][_cost_mode(before)]["cases"]
        for name, limit in MAX_RATIO_AFTER_BEFORE.items():
            if name not in cases or name not in before_cases:
                violations.append(f"{name}: missing in one of the two runs")
                continue
            old = before_cases[name]["ns_per_lane_access"]
            new = cases[name]["ns_per_lane_access"]
            if new > limit * old:
                violations.append(
                    f"{name}: ns per lane access {new:.3f} > {limit} x {old:.3f}")
    return violations


def markdown_table(summary):
    lines = ["| mode | case | launches | native median ms | median ms (p10-p90) | slowdown | "
             "ns / lane access | ns / warp call | fast requests / lane access | "
             "service requests / in-range access |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, data in summary["modes"].items():
        for name, metrics in data["cases"].items():
            ratio = metrics["service_requests_per_in_range_access"]
            lines.append(
                f'| {mode} | {name} | {metrics["launches"]} | {metrics["native_median_ms"]:.4f} | '
                f'{metrics["median_ms"]:.3f} ({metrics["p10_ms"]:.3f}-{metrics["p90_ms"]:.3f}) | '
                f'{metrics["slowdown"]:.1f} | {metrics["ns_per_lane_access"]:.3f} | '
                f'{metrics["ns_per_warp_call"]:.2f} | '
                f'{metrics["fast_requests_per_lane_access"]:.4f} | '
                f'{"-" if ratio is None else format(ratio, ".4f")} |')
    delivery = summary.get("wait_delivery") or {}
    if delivery:
        lines += ["", "| case | nominal - zero_injected ms | nominal critical wait ms / launch | ratio |",
                  "|---|---:|---:|---:|"]
        for name, row in delivery.items():
            critical = row["nominal_critical_wait_ms"]
            ratio = row["added_over_critical"]
            lines.append(
                f'| {name} | {row["nominal_added_ms"]:.3f} | '
                f'{"-" if critical is None else format(critical, ".3f")} | '
                f'{"-" if ratio is None else format(ratio, ".2f")} |')
    return "\n".join(lines) + "\n"


def gpu_state():
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.used,memory.total,"
         "utilization.gpu,temperature.gpu", "--format=csv,noheader"],
        text=True, capture_output=True, check=True).stdout.strip()
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
         "--format=csv,noheader"], text=True, capture_output=True,
        check=True).stdout.strip()
    return {"gpu": query, "compute_apps": apps,
            "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}


def git_state():
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                          capture_output=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--short"], text=True,
                           capture_output=True, check=True).stdout.strip()
    return {"commit": head, "dirty": bool(dirty)}


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


@contextlib.contextmanager
def gpu_lock(path):
    """Hold the shared GPU lock (same flock(2) lock as flock(1)) if given."""
    if path is None:
        yield
        return
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def join_case_runs(runs):
    """One run record from benchmark processes that each ran some cases."""
    joined = dict(runs[0])
    joined["cases"] = []
    joined["commands"] = []
    for run in runs:
        if run["lane_accesses_per_launch"] != joined["lane_accesses_per_launch"]:
            raise RuntimeError("benchmark processes used different shapes")
        joined["cases"].extend(run["cases"])
        joined["commands"].append(run.get("command"))
        for key in ("gpu_before", "gpu_after", "pass_manifests"):
            if key in run:
                joined.setdefault(key + "_per_process", []).append(run[key])
    return joined


# Cases that read an unregistered buffer (no launch is modeled) run in the
# process of the registered case with the same layout, because
# run_with_bpftime.sh rejects a process that modeled no launch.
UNREGISTERED_PARTNER = {"K3": "K1", "K6": "K4"}


def case_groups(cases):
    """Benchmark processes for --process-per-case, as comma-joined case lists."""
    names = [c for c in cases.split(",") if c]
    groups = []
    for name in names:
        if name in UNREGISTERED_PARTNER and UNREGISTERED_PARTNER[name] in names:
            continue
        group = [name] + [k for k, v in UNREGISTERED_PARTNER.items()
                          if v == name and k in names]
        groups.append(",".join(group))
    return groups


def run_mode(args, mode, profile, workdir, extra_environment=None):
    """Runs the cases of one mode in one process, or one process per case
    (unregistered cases share their partner's process, see case_groups)."""
    if not args.process_per_case:
        return run_bench(args, mode, profile, workdir, extra_environment)
    runs = []
    for group in case_groups(args.cases):
        runs.append(run_bench(args, mode, profile, workdir / group.replace(",", "-"),
                              extra_environment, cases=group))
    return join_case_runs(runs)


def bench_environment(build_dir, bpftime_build_dir, profile, workdir):
    """Environment of an instrumented benchmark process. HBFSIM_FAST_PROFILE
    names the run's profile so the PTX pass picks the FAST implementation for
    it (include/hbfsim/fast_impl.hpp): settle for a pool profile it models,
    the per-access helper otherwise (the default flash profile);
    HBFSIM_FAST_IMPL in the caller's environment still overrides."""
    return {
        "HBFSIM_BUILD_DIR": str(build_dir),
        "HBFSIM_BPFTIME_BUILD_DIR": str(bpftime_build_dir),
        "HBFSIM_DAEMON_PATH": str(build_dir / "hbfsimd"),
        "HBFSIM_COVERAGE_PATH": str(workdir / "coverage.jsonl"),
        "HBFSIM_PASS_MANIFEST_PATH": str(workdir / "pass-manifests.jsonl"),
        "HBFSIM_BPFTIME_PROBE": str(build_dir / "access_cost_probe.bpf.o"),
        "HBFSIM_FAST_PROFILE": str(profile),
    }


def run_bench(args, mode, profile, workdir, extra_environment=None, cases=None):
    workdir.mkdir(parents=True, exist_ok=True)
    output = workdir / "bench.json"
    binary = args.build_dir / "benchmarks/cuda/access_cost_bench"
    command = [str(binary), "--mode", "native" if mode == "native" else "instrumented",
               "--output", str(output), "--cases", cases or args.cases,
               "--warmup", str(args.warmup), "--launches", str(args.launches),
               "--min-launches", str(args.min_launches),
               "--case-seconds", str(args.case_seconds)]
    environment = os.environ.copy()
    if mode != "native":
        command += ["--profile", str(profile), "--report-dir", str(workdir / "report")]
        environment.update(bench_environment(args.build_dir, args.bpftime_build_dir,
                                             profile, workdir))
        environment.update(extra_environment or {})
        command = [str(ROOT / "scripts/run_with_bpftime.sh"), "--", *command]
    print("+", shlex.join(command), file=sys.stderr, flush=True)
    log = workdir / "stderr.log"
    with gpu_lock(args.gpu_lock):
        before = gpu_state()
        with log.open("w") as stream:
            subprocess.run(command, cwd=workdir, env=environment, check=True,
                           timeout=args.timeout, stdout=stream, stderr=subprocess.STDOUT)
        after = gpu_state()
    result = json.loads(output.read_text())
    result["command"] = command
    result["gpu_before"] = before
    result["gpu_after"] = after
    if mode != "native":
        manifests = workdir / "pass-manifests.jsonl"
        result["pass_manifests"] = [json.loads(line) for line in
                                    manifests.read_text().splitlines() if line.strip()]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=pathlib.Path, required=True)
    parser.add_argument("--bpftime-build-dir", type=pathlib.Path,
                        default=pathlib.Path(os.environ.get("HBFSIM_BPFTIME_BUILD_DIR", "")))
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--profile", type=pathlib.Path, default=DEFAULT_PROFILE)
    parser.add_argument("--modes", default=DEFAULT_MODES)
    parser.add_argument("--cases", default="K1,K2,K3,K4,K5,K6")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--launches", type=int, default=30)
    parser.add_argument("--min-launches", type=int, default=2,
                        help="timed launches a case runs even when over its budget")
    parser.add_argument("--case-seconds", type=int, default=300,
                        help="GPU-time budget per case; 0 runs every launch")
    parser.add_argument("--timeout", type=int, default=7200,
                        help="seconds per benchmark process")
    parser.add_argument("--gpu-lock", type=pathlib.Path,
                        help="take this flock(2) lock around each benchmark process "
                             "instead of holding one lock for the whole run")
    parser.add_argument("--process-per-case", action="store_true",
                        help="one benchmark process (and GPU-lock hold) per case")
    parser.add_argument("--compare", type=pathlib.Path)
    parser.add_argument("--check", action="store_true",
                        help="exit 1 when the M1 thresholds are not met")
    args = parser.parse_args()
    args.build_dir = args.build_dir.resolve()
    args.bpftime_build_dir = args.bpftime_build_dir.resolve()
    args.out = args.out.resolve()
    artifacts = args.out.parent / (args.out.stem + "-artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)

    source_profile = json.loads(args.profile.read_text())
    profiles = {"nominal": args.profile.resolve()}
    floor_path = artifacts / "floor-profile.json"
    floor_path.write_text(json.dumps(floor_profile(source_profile), indent=2) + "\n")
    profiles["floor"] = floor_path

    record = {"schema_version": 1, "argv": sys.argv, "git": git_state(),
              "gpu_before": gpu_state(),
              "profiles": {name: {"path": str(path), "sha256": sha256(path)}
                           for name, path in profiles.items()}}
    native = run_mode(args, "native", None, artifacts / "native")
    instrumented = {}
    for mode in [m for m in args.modes.split(",") if m]:
        try:
            profile, extra = mode_settings(mode, profiles["nominal"], profiles["floor"])
        except ValueError as error:
            raise SystemExit(str(error))
        instrumented[mode] = run_mode(args, mode, profile, artifacts / mode, extra)
        instrumented[mode]["wait_mode_environment"] = extra
    record["gpu_after"] = gpu_state()
    record["raw"] = {"native": native, **instrumented}
    record["summary"] = summarize(native, instrumented)
    record["m1_violations"] = check_m1(record["summary"])
    if args.compare:
        before = json.loads(args.compare.read_text())
        record["compared_with"] = str(args.compare)
        record["m1_violations"] = check_m1(record["summary"], before["summary"])
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    table = markdown_table(record["summary"])
    args.out.with_suffix(".md").write_text(table)
    print(table)
    print(json.dumps({"m1_violations": record["m1_violations"]}, indent=2))
    return 1 if args.check and record["m1_violations"] else 0


if __name__ == "__main__":
    raise SystemExit(main())