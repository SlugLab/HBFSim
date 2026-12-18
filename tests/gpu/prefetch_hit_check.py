#!/usr/bin/env python3
"""GPU check of the host prefetch entry hbfsim_prefetch_async on an HBM-cached pool.

Runs benchmarks/cuda/hbf_microbench (sequential pattern, FAST mode, under
scripts/run_with_bpftime.sh) three times with the same profile (default
configs/profiles/arch/a1.json) and reads each run's arch-pool-report.json:
  none    no prefetch; the kernel reads page 0 and the last page (2 misses)
  read    page 0 prefetched before the kernel: that read is served from the
          modeled HBM cache (one more hit, one fewer miss, same link bytes)
  unread  page 1 (never read) prefetched: link bytes grow by one page, misses
          and hits are unchanged
Every run must also keep the native checksum.  Exit 0 only when all hold.
Usage: flock <gpu lock> python3 tests/gpu/prefetch_hit_check.py --out DIR
       [--build-dir B] [--bpftime-build-dir BB] [--profile P]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[2]
CASES: dict[str, tuple[int, int] | None] = {"none": None, "read": (0, 4096),
                                            "unread": (4096, 4096)}


def case_args(prefetch: tuple[int, int] | None) -> list[str]:
    if prefetch is None:
        return []
    offset, size = prefetch
    return ["--prefetch-offset", str(offset), "--prefetch-bytes", str(size)]


def _pool(report: dict) -> dict:
    return report["pools"][0]


def evaluate(reports: dict[str, dict], page_bytes: int) -> list[str]:
    """Problems found in the three arch-pool reports (empty list: check passed)."""
    base, read, unread = (_pool(reports[name]) for name in ("none", "read", "unread"))
    hits = lambda p: p["cache_hits"] + p["cache_inflight_hits"]  # noqa: E731
    problems = []
    if base["prefetch_requests"] != 0:
        problems.append(f"none: prefetch_requests {base['prefetch_requests']} != 0")
    for name, counters in (("read", read), ("unread", unread)):
        if counters["prefetch_requests"] != 1:
            problems.append(f"{name}: prefetch_requests {counters['prefetch_requests']} != 1")
    if hits(read) != hits(base) + 1 or read["cache_misses"] != base["cache_misses"] - 1:
        problems.append(f"read: prefetched page not served from the cache (hits {hits(read)} "
                        f"vs {hits(base)}, misses {read['cache_misses']} vs {base['cache_misses']})")
    if read["link_bytes"] != base["link_bytes"]:
        problems.append(f"read: link_bytes {read['link_bytes']} != {base['link_bytes']}")
    if unread["link_bytes"] != base["link_bytes"] + page_bytes:
        problems.append(f"unread: link_bytes {unread['link_bytes']} != "
                        f"{base['link_bytes']} + {page_bytes}")
    if hits(unread) != hits(base) or unread["cache_misses"] != base["cache_misses"]:
        problems.append(f"unread: hits/misses changed ({hits(unread)}/{unread['cache_misses']} "
                        f"vs {hits(base)}/{base['cache_misses']})")
    return problems


def _runner():
    spec = importlib.util.spec_from_file_location("run_microbench",
                                                  REPO / "scripts" / "run_microbench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--build-dir", type=pathlib.Path,
                        default=pathlib.Path(os.environ.get("HBFSIM_BUILD_DIR", REPO / "build")))
    parser.add_argument("--bpftime-build-dir", type=pathlib.Path,
                        default=pathlib.Path(os.environ.get("HBFSIM_BPFTIME_BUILD_DIR",
                                                            REPO / "build-bpftime-hbfsim")))
    parser.add_argument("--profile", type=pathlib.Path,
                        default=REPO / "configs" / "profiles" / "arch" / "a1.json")
    args = parser.parse_args(argv)
    runner = _runner()
    build = args.build_dir.resolve()
    binary = build / "benchmarks" / "cuda" / "hbf_microbench"
    profile = args.profile.resolve()
    # The PTX pass picks the FAST implementation from the named profile
    # (include/hbfsim/fast_impl.hpp): the helper for an HBM-cached pool, which
    # this check needs (settle mode has no HBM cache).
    os.environ["HBFSIM_FAST_PROFILE"] = str(profile)
    page_bytes = json.loads(profile.read_text()).get("page_bytes", 4096)
    args.out.mkdir(parents=True, exist_ok=True)
    reports, summary, problems = {}, {}, []
    for name, prefetch in CASES.items():
        root = args.out.resolve() / name
        root.mkdir(parents=True, exist_ok=True)
        result = runner.run_case(binary, build, args.bpftime_build_dir.resolve(), profile, root,
                                 "sequential", "fast", 8 * 1024**2, 64,
                                 pathlib.Path(tempfile.gettempdir()),
                                 extra_args=case_args(prefetch))
        if result["checksum"] != result["baseline_checksum"]:
            problems.append(f"{name}: checksum differs from the CPU reference")
        report = root / "sequential-fast" / "arch-pool-report.json"
        reports[name] = json.loads(report.read_text())
        summary[name] = {"prefetch": prefetch, "modeled_ns": result["timing"]["modeled_ns"],
                         "fast_requests": result["requests"]["fast"],
                         "pool": _pool(reports[name])}
    problems += evaluate(reports, page_bytes)
    summary["problems"] = problems
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("prefetch_hit: " + ("PASS" if not problems else "FAIL " + "; ".join(problems)))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())