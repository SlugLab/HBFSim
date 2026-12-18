#!/usr/bin/env python3
"""GPU smoke test for the HBF architecture evaluation harness.  Run this FIRST on the GPU host.

Steps (each prints a [step] line and PASS / FAIL / INFO):
  [gpu]          nvidia-smi sees a GPU; records its name and UUID
  [profiles]     configs/profiles/arch is up to date with the parameter file
  [prefetch_api] the runtime exports hbfsim_prefetch_async (FAIL when absent: the
                 prefetch policies would be recorded no-ops and collect.py rejects them)
  [prefetch_hit] tests/gpu/prefetch_hit_check.py: on the A1 profile a prefetched page is
                 read as an HBM-cache hit and an unread prefetch costs one page of link
  [matrix]       scripts/eval/arch/run_matrix.py --preset smoke --execute --repeats 1;
                 default: OLMoE-1B-7B, A0 native, A3 (every weight registered) and A1
                 (HBM-cached HBF), each with its zero-injected control (5 cells).
                 --model/--model-path, --archs, --input-len/--output-len,
                 --include-pattern (registration set), --warmup-requests and
                 --instrumentation-policy are forwarded when given; --gpu-lock makes
                 every cell take the shared GPU lock for its own run only
  [verify]       every cell DONE; timed runs produce the native output tokens, have
                 no TMA site and no capacity-mode range (--tier fast, the default),
                 modeled accesses > 0 and wait_stats AVAILABLE, the zero-injected
                 control has realized wait 0; registration.json carries the arch
                 placement record; arch-runtime.json exists; a nominal run realized
                 some wait (with wait_stats; without them: it is not faster than its
                 control); collect.py accepts the results and prints
                 TPOT = native + critical wait beside nominal - zero (overrides are
                 written under OUT). OUT/smoke-summary.json records per pass the
                 generation and process wall time and the ns per modeled access.
  [eq1]          optional (--with-eq1): a 2-point EQ1 microbenchmark (L=20 us, t_ind 0/40 us)
Exit code 0 only when no step FAILs.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import pathlib
import shlex
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
ARCH = REPO / "scripts" / "eval" / "arch"


def say(step: str, status: str, detail: str = "") -> None:
    print(f"[{step}] {status} {detail}".rstrip(), flush=True)


def plan(args: argparse.Namespace) -> list[tuple[str, list[str] | None]]:
    out = args.out.resolve()
    matrix = [sys.executable, str(ARCH / "run_matrix.py"), "--preset", "smoke", "--execute",
              "--out", str(out / "matrix"), "--model-path", f"{args.model}={args.model_path}",
              "--cache-model", args.cache_model, "--repeats", "1"]
    if args.model != "olmoe-1b-7b":
        matrix += ["--smoke-model", args.model]
    if args.archs:
        matrix += ["--smoke-archs", args.archs]
    for flag, value in (("--input-len", args.input_len), ("--output-len", args.output_len),
                        ("--warmup-requests", args.warmup_requests),
                        ("--timeout", args.cell_timeout), ("--gpu-lock", args.gpu_lock)):
        if value is not None:
            matrix += [flag, str(value)]
    for pattern in args.include_pattern:
        matrix += ["--hbf-include-pattern", pattern]
    if args.instrumentation_policy:
        matrix += ["--instrumentation-policy", args.instrumentation_policy]
    steps: list[tuple[str, list[str] | None]] = [
        ("gpu", ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]),
        ("profiles", [sys.executable, str(ARCH / "gen_profiles.py"), "--check"]),
        ("prefetch_api", None),
        ("prefetch_hit", (["flock", args.gpu_lock] if args.gpu_lock else []) +
                         [sys.executable, str(REPO / "tests" / "gpu" / "prefetch_hit_check.py"),
                          "--out", str(out / "prefetch-hit")]),
        ("matrix", matrix),
        ("verify", [sys.executable, str(ARCH / "collect.py"), "--results", str(out / "matrix"),
                    "--run", "smoke", "--out-dir", str(out / "overrides")]),
    ]
    if args.with_eq1:
        steps.append(("eq1", ["bash", str(ARCH / "run_eq1_micro.sh"), str(out / "eq1")]))
    return steps


def prefetch_api() -> str:
    found = []
    for env, default in (("HBFSIM_VLLM_EXTENSION", "libhbfsim_vllm_extension.so"),
                         ("HBFSIM_LAUNCH_GATE", "libhbfsim_launch_gate.so")):
        path = os.environ.get(env) or (os.path.join(os.environ.get("HBFSIM_BUILD_DIR", ""), default))
        try:
            library = ctypes.CDLL(path)
        except OSError:
            continue
        if hasattr(library, "hbfsim_prefetch_async"):
            found.append(path)
    return ", ".join(found)


def _modeled_accesses(result: dict | None) -> int:
    access = ((result or {}).get("access_accounting") or {}).get("access") or {}
    return int((access.get("aggregate") or {}).get("modeled_admitted_accesses", 0))


def _wall_seconds(status: dict) -> float | None:
    try:
        return (dt.datetime.fromisoformat(status["finished"]) -
                dt.datetime.fromisoformat(status["started"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None


def _wall_after_lock(status: dict, stamp: pathlib.Path) -> float | None:
    """Process wall time from taking the GPU lock to the end of the cell."""
    if not stamp.is_file():
        return None
    try:
        text = stamp.read_text().strip()
        # date prints nanoseconds; fromisoformat takes at most microseconds.
        head, _, tail = text.partition(".")
        acquired = dt.datetime.fromisoformat(f"{head}.{tail[:6]}{tail[9:]}" if tail else text)
        return (dt.datetime.fromisoformat(status["finished"]) - acquired).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None


def prefetch_api_status(found: str) -> tuple[str, str]:
    if found:
        return "PASS", f"exported by {found}"
    return "FAIL", "absent: prefetch policies would be recorded no-ops (EQ4c needs this API)"


TMA_OPCODE_PREFIXES = ("cp.async.bulk.tensor.", "cp.reduce.async.bulk.tensor.",
                       "cp.async.bulk.prefetch.tensor.")


def _jsonl(path: pathlib.Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fast_tier_counts(cell_dir: pathlib.Path) -> dict:
    """TMA sites the PTX pass saw and capacity-mode (range mode 2) ranges a
    timed cell used; a FAST-path cell must have neither."""
    tma = sum(1 for manifest in _jsonl(cell_dir / "pass-manifests.jsonl")
              for opcode in manifest.get("unsupported_opcodes") or []
              if opcode.startswith(TMA_OPCODE_PREFIXES))
    capacity = sum(1 for record in _jsonl(cell_dir / "coverage.jsonl")
                   if record.get("range_policy") == "capacity_unbacked")
    registration = cell_dir / "report" / "registration.json"
    if registration.is_file():
        mode = json.loads(registration.read_text()).get("mode", "timing_backed")
        if mode != "timing_backed":
            capacity += 1
    return {"tma_sites": tma, "capacity_ranges": capacity}


def fast_implementations(cell_dir: pathlib.Path) -> list[str]:
    """The FAST implementations the PTX pass chose for a cell's modules
    (include/hbfsim/fast_impl.hpp): "settle", or "helper:<reason>"."""
    seen = set()
    for manifest in _jsonl(cell_dir / "pass-manifests.jsonl"):
        impl = manifest.get("fast_impl")
        if impl:
            reason = manifest.get("fast_impl_reason")
            seen.add(f"{impl}:{reason}" if impl != "settle" and reason else impl)
    return sorted(seen)


def verify(out: pathlib.Path, tier: str = "fast") -> list[str]:
    problems = []
    manifest = json.loads((out / "matrix" / "manifest.json").read_text())
    cells = {c["id"]: c for c in manifest["cells"]}
    def result(cid: str) -> dict | None:
        path = out / "matrix" / "cells" / cid / "report" / "result.json"
        return json.loads(path.read_text()) if path.is_file() else None
    natives = {(c["model"], c["batch"], c["repeat"]): result(c["id"])
               for c in cells.values() if c["kind"] == "native"}
    passes: dict[str, dict] = {}
    for cid, cell in cells.items():
        status_path = out / "matrix" / "cells" / cid / "status.json"
        status = json.loads(status_path.read_text()) if status_path.is_file() else {}
        mine = result(cid)
        native = natives.get((cell["model"], cell["batch"], cell["repeat"]))
        record = {"kind": cell["kind"], "state": status.get("state"),
                  "process_wall_seconds": _wall_seconds(status),
                  "process_wall_after_lock_seconds": _wall_after_lock(
                      status, out / "matrix" / "cells" / cid / "lock-acquired")}
        if mine:
            record.update({"generation_seconds": mine.get("generation_seconds"),
                           "load_seconds": mine.get("load_seconds"),
                           "warmup_seconds": mine.get("warmup_seconds"),
                           "warmup_wait_stats": mine.get("warmup_wait_stats"),
                           "wait_stats": mine.get("wait_stats")})
        if cell["kind"] != "native" and mine:
            accesses = _modeled_accesses(mine)
            record["modeled_accesses"] = accesses
            if accesses > 0 and mine.get("generation_seconds") is not None:
                record["ns_per_modeled_access"] = mine["generation_seconds"] * 1e9 / accesses
                if native and native.get("generation_seconds") is not None:
                    record["overhead_ns_per_modeled_access"] = (
                        mine["generation_seconds"] - native["generation_seconds"]) * 1e9 / accesses
                # Warm-up = the same request without access accounting.
                warmups = int(mine.get("warmup_requests") or 0)
                if warmups > 0 and mine.get("warmup_seconds") is not None:
                    record["warmup_ns_per_modeled_access"] = (
                        mine["warmup_seconds"] / warmups) * 1e9 / accesses
        passes[cid] = record
        if status.get("state") != "DONE":
            problems.append(f"{cid}: state {status.get('state')}")
            continue
        if cell["kind"] == "native":
            continue
        counts = fast_tier_counts(out / "matrix" / "cells" / cid)
        record.update(counts)
        record["fast_impl"] = fast_implementations(out / "matrix" / "cells" / cid)
        if tier == "fast":
            if counts["tma_sites"]:
                problems.append(f"{cid}: {counts['tma_sites']} TMA sites in a FAST-path cell")
            if counts["capacity_ranges"]:
                problems.append(f"{cid}: {counts['capacity_ranges']} capacity-mode (mode 2) "
                                "ranges in a FAST-path cell")
        if native and mine and mine.get("output_token_ids") != native.get("output_token_ids"):
            problems.append(f"{cid}: output tokens differ from native")
        if _modeled_accesses(mine) <= 0:
            problems.append(f"{cid}: no modeled accesses (access accounting reports 0)")
        wait = (mine or {}).get("wait_stats") or {}
        if wait.get("status") != "AVAILABLE":
            problems.append(f"{cid}: wait_stats not AVAILABLE ({wait.get('reason', 'missing')})")
        elif cell["kind"] == "zero" and int(wait.get("realized_wait_ns", 0)) != 0:
            problems.append(f"{cid}: zero-injected control realized {wait['realized_wait_ns']} ns of wait")
        report = out / "matrix" / "cells" / cid / "report"
        registration = json.loads((report / "registration.json").read_text()) \
            if (report / "registration.json").is_file() else {}
        if "arch_placement" not in registration:
            problems.append(f"{cid}: registration.json lacks arch_placement (loader hook inactive?)")
        if not (report / "arch-runtime.json").is_file():
            problems.append(f"{cid}: arch-runtime.json missing (atexit hook did not run)")
        if cell["kind"] == "nominal":
            control = result(cell["control_id"])
            counters = [((r or {}).get("wait_stats") or {}) for r in (mine, control)]
            if all(c.get("status") == "AVAILABLE" for c in counters):
                # The counters say whether the nominal run waited; the wall-clock
                # difference of two instrumented runs is noise next to a small wait.
                if int(counters[0].get("realized_wait_ns", 0)) <= 0:
                    problems.append(f"{cid}: nominal run did not wait (realized_wait_ns 0)")
            elif mine and control and mine["generation_seconds"] < control["generation_seconds"]:
                problems.append(f"{cid}: nominal faster than its zero-delay control "
                                f"({mine['generation_seconds']:.3f} s < {control['generation_seconds']:.3f} s)")
    (out / "smoke-summary.json").write_text(json.dumps({"passes": passes}, indent=2, sort_keys=True) + "\n")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--olmoe", help="local OLMoE-1B-7B-0924 checkpoint path "
                        "(same as --model olmoe-1b-7b --model-path PATH)")
    parser.add_argument("--model", choices=("olmoe-1b-7b", "qwen3-30b"), default="olmoe-1b-7b")
    parser.add_argument("--model-path", help="local checkpoint of --model")
    parser.add_argument("--archs", help="comma-separated timed architectures (default a3,a1)")
    parser.add_argument("--input-len", type=int)
    parser.add_argument("--output-len", type=int)
    parser.add_argument("--include-pattern", action="append", default=[],
                        help="register only weights matching this regex (repeatable)")
    parser.add_argument("--warmup-requests", type=int)
    parser.add_argument("--cell-timeout", type=float, help="seconds per cell (run_matrix --timeout)")
    parser.add_argument("--gpu-lock", help="flock file taken by each cell for its own run "
                        "(run_matrix --gpu-lock); without it, wrap the whole smoke in flock")
    parser.add_argument("--cache-model", choices=("device", "static_hot_fallback"), default="device")
    parser.add_argument("--instrumentation-policy", choices=("strict", "partial"),
                        help="forwarded to run_matrix.py; default: the vLLM driver's default (strict)")
    parser.add_argument("--tier", choices=("fast", "complex"), default="fast",
                        help="fast (default): timed cells must have no TMA site and no "
                             "capacity-mode range; complex: no such check")
    parser.add_argument("--with-eq1", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.olmoe:
        if args.model_path or args.model != "olmoe-1b-7b":
            parser.error("--olmoe cannot be combined with --model/--model-path")
        args.model_path = args.olmoe
    if not args.model_path:
        parser.error("give --model-path (or --olmoe)")
    steps = plan(args)
    if args.dry_run:
        for name, command in steps:
            print(f"[{name}] " + (" ".join(shlex.quote(c) for c in command) if command
                                  else "ctypes lookup of hbfsim_prefetch_async"))
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, command in steps:
        if name == "prefetch_api":
            status, detail = prefetch_api_status(prefetch_api())
            say(name, status, detail)
            failed |= status != "PASS"
            continue
        proc = subprocess.run(command, text=True, capture_output=True, cwd=REPO, check=False)
        log = args.out / f"{name}.log"
        log.write_text(proc.stdout + proc.stderr)
        if name == "verify":
            problems = verify(args.out.resolve(), args.tier) if proc.returncode == 0 else []
            ok = proc.returncode == 0 and not problems
            for line in proc.stdout.splitlines():
                if "TPOT" in line:
                    print(f"[{name}] {line.strip()}", flush=True)
            say(name, "PASS" if ok else "FAIL", "; ".join(problems) or f"log {log}")
        else:
            ok = proc.returncode == 0
            say(name, "PASS" if ok else "FAIL",
                (proc.stdout.strip().splitlines() or [""])[-1] + f" (log {log})")
        failed |= not ok
        if not ok and name in ("gpu", "matrix"):
            break
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())