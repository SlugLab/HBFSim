"""CPU tests for the GPU prefetch check (tests/gpu/prefetch_hit_check.py) and its
place in tests/gpu/run_arch_smoke.py.

Requirement: after hbfsim_prefetch_async on a page of an HBM-cached pool, a
later read of that page is served from the modeled cache (one more hit, one
fewer miss, no extra link bytes), and prefetching a page that is never read
advances the pool link by exactly the prefetched bytes."""
from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _load("prefetch_hit_check", REPO / "tests" / "gpu" / "prefetch_hit_check.py")
smoke = _load("run_arch_smoke", REPO / "tests" / "gpu" / "run_arch_smoke.py")


def pool(**counters):
    base = {"id": 0, "requests": 2, "demand_requests": 2, "prefetch_requests": 0,
            "bytes": 8192, "link_bytes": 8192, "cache_hits": 0, "cache_inflight_hits": 0,
            "cache_misses": 2, "prefetch_already_present": 0}
    base.update(counters)
    return {"schema": "hbfsim-arch-pool-report-v1", "pools": [base]}


GOOD = {
    "none": pool(),
    "read": pool(requests=2, demand_requests=1, prefetch_requests=1, cache_hits=1,
                 cache_misses=1),
    "unread": pool(requests=3, prefetch_requests=1, link_bytes=12288, bytes=12288),
}


def test_consistent_reports_pass():
    assert check.evaluate(GOOD, 4096) == []


def test_an_inflight_hit_counts_as_served_from_the_cache():
    reports = dict(GOOD, read=pool(requests=2, demand_requests=1, prefetch_requests=1,
                                   cache_inflight_hits=1, cache_misses=1))
    assert check.evaluate(reports, 4096) == []


def test_a_prefetched_page_read_as_a_miss_fails():
    reports = dict(GOOD, read=pool(requests=3, prefetch_requests=1, link_bytes=12288))
    problems = check.evaluate(reports, 4096)
    assert any("cache" in p for p in problems), problems


def test_a_prefetch_that_reserves_nothing_fails():
    reports = dict(GOOD, unread=pool())
    problems = check.evaluate(reports, 4096)
    assert any("prefetch_requests" in p for p in problems), problems
    assert any("link_bytes" in p for p in problems), problems


def test_case_arguments_name_the_prefetched_span():
    assert check.case_args(None) == []
    assert check.case_args((4096, 4096)) == ["--prefetch-offset", "4096",
                                            "--prefetch-bytes", "4096"]


def test_smoke_runs_the_prefetch_check_after_the_export_check(tmp_path):
    proc = subprocess.run([sys.executable, str(REPO / "tests" / "gpu" / "run_arch_smoke.py"),
                           "--dry-run", "--out", str(tmp_path / "smoke"), "--olmoe", "/m"],
                          text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    names = [line.split("]")[0].lstrip("[") for line in lines]
    assert names.index("prefetch_api") < names.index("prefetch_hit") < names.index("matrix")
    line = next(l for l in lines if l.startswith("[prefetch_hit]"))
    assert "prefetch_hit_check.py" in line and "--out" in line


def test_missing_prefetch_export_is_a_failure():
    assert smoke.prefetch_api_status("")[0] == "FAIL"
    assert smoke.prefetch_api_status("/x/libhbfsim_launch_gate.so")[0] == "PASS"


def test_the_adapter_finds_the_gate_export(tmp_path):
    """With the launch gate preloaded (as run_with_bpftime.sh does), the vLLM
    adapter's feature detection finds hbfsim_prefetch_async, so prefetch
    policies are no longer recorded as API_UNAVAILABLE; without a CUDA context
    the call is refused with HBFSIM_PREFETCH_NO_CONTEXT (-2) and counted."""
    import json
    import os

    import pytest

    gate = pathlib.Path(os.environ.get("HBFSIM_BUILD_DIR", REPO / "build")) / "libhbfsim_launch_gate.so"
    if not gate.is_file():
        pytest.skip(f"launch gate not built: {gate}")
    program = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(REPO / 'adapters' / 'vllm')!r})\n"
        "import arch_placement as ap\n"
        "api = ap._default_prefetch_api()\n"
        "engine = ap.PrefetchEngine({(0, 1): [(0x10000, 4096)]}, 'same_layer', api,\n"
        "                           stream_getter=lambda: 0)\n"
        "engine.on_route(0, [1])\n"
        "print(json.dumps({'status': None if api is None else api(0x10000, 4096, None),\n"
        "                  'stats': engine.stats}))\n")
    env = dict(os.environ, LD_PRELOAD=str(gate), CUDA_VISIBLE_DEVICES="",
               HBFSIM_COVERAGE_PATH=str(tmp_path / "coverage.jsonl"))
    env.pop("HBFSIM_VLLM_EXTENSION", None)
    proc = subprocess.run([sys.executable, "-c", program], text=True, capture_output=True,
                          check=False, env=env)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["stats"]["api_status"] == "AVAILABLE"
    assert result["stats"]["prefetch_calls"] == 1 and result["stats"]["api_errors"] == 1
    assert result["status"] == -2

def test_runs_name_the_profile_so_the_pass_keeps_the_helper(tmp_path, monkeypatch):
    # The prefetch check needs the per-access helper (settle mode has no HBM
    # cache): the runs name their profile in HBFSIM_FAST_PROFILE, and the PTX
    # pass picks the helper for the HBM-cached a1 (include/hbfsim/fast_impl.hpp).
    seen = []

    class Stop(Exception):
        pass

    class Runner:
        @staticmethod
        def run_case(*args, **kwargs):
            import os
            seen.append(os.environ.get("HBFSIM_FAST_PROFILE"))
            raise Stop

    monkeypatch.delenv("HBFSIM_FAST_PROFILE", raising=False)
    monkeypatch.setattr(check, "_runner", lambda: Runner)
    profile = REPO / "configs" / "profiles" / "arch" / "a1.json"
    try:
        check.main(["--out", str(tmp_path), "--build-dir", str(tmp_path),
                    "--bpftime-build-dir", str(tmp_path), "--profile", str(profile)])
    except Stop:
        pass
    assert seen == [str(profile.resolve())]
