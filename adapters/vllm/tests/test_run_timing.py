"""run_timing.sh: the environment it hands to the bpftime wrapper.

The script is copied into a temporary tree whose prepare_triton_ptx.py and
scripts/run_with_bpftime.sh are stand-ins, so nothing runs on the GPU.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import stat
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT = HERE.parent / "run_timing.sh"


def _tree(tmp_path: pathlib.Path) -> dict[str, pathlib.Path]:
    root = tmp_path / "repo"
    (root / "adapters" / "vllm").mkdir(parents=True)
    (root / "scripts").mkdir()
    shutil.copy2(SCRIPT, root / "adapters" / "vllm" / "run_timing.sh")
    (root / "adapters" / "vllm" / "prepare_triton_ptx.py").write_text("")
    seen = tmp_path / "seen-env"
    wrapper = root / "scripts" / "run_with_bpftime.sh"
    wrapper.write_text("#!/usr/bin/env bash\n"
                       f"env > {seen}\n")
    wrapper.chmod(0o755)
    cache = tmp_path / "cache"
    (cache / "triton").mkdir(parents=True)
    build = tmp_path / "build"
    build.mkdir()
    return {"root": root, "seen": seen, "cache": cache, "build": build}


def _run(tree: dict[str, pathlib.Path], *args: str, **env: str | None) -> dict[str, str]:
    environment = {k: v for k, v in os.environ.items()
                   if not k.startswith("HBFSIM_")}
    environment.update({"HBFSIM_BUILD_DIR": str(tree["build"]),
                        "HBFSIM_VLLM_CACHE": str(tree["cache"]),
                        "HBFSIM_TRITON_PTX_STAGE": str(tree["cache"] / "stage")})
    for name, value in env.items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = value
    proc = subprocess.run(["bash", str(tree["root"] / "adapters" / "vllm" / "run_timing.sh"),
                           "--model", "m", *args], env=environment, text=True,
                          capture_output=True, check=False, cwd=tree["root"].parent)
    assert proc.returncode == 0, proc.stderr
    seen = dict(line.split("=", 1) for line in tree["seen"].read_text().splitlines()
                if "=" in line)
    seen["__stderr__"] = proc.stderr
    return seen


def test_compiled_modules_are_cached_under_the_vllm_cache_by_default(tmp_path):
    tree = _tree(tmp_path)
    seen = _run(tree, HBFSIM_MODULE_CACHE_DIR=None)
    cache = tree["cache"] / "modules"
    assert seen.get("HBFSIM_MODULE_CACHE_DIR") == str(cache)
    assert cache.is_dir()
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700


def test_an_explicit_module_cache_directory_is_kept(tmp_path):
    tree = _tree(tmp_path)
    mine = tmp_path / "mine"
    mine.mkdir(mode=0o700)
    seen = _run(tree, HBFSIM_MODULE_CACHE_DIR=str(mine))
    assert seen.get("HBFSIM_MODULE_CACHE_DIR") == str(mine)
    assert not (tree["cache"] / "modules").exists()


def test_an_empty_module_cache_directory_turns_the_cache_off(tmp_path):
    tree = _tree(tmp_path)
    seen = _run(tree, HBFSIM_MODULE_CACHE_DIR="")
    assert "HBFSIM_MODULE_CACHE_DIR" not in seen
    assert not (tree["cache"] / "modules").exists()


def test_a_default_cache_directory_others_can_write_is_not_used(tmp_path):
    # The agent loads cache entries as GPU code: a directory another user can
    # write could hold a planted module.
    tree = _tree(tmp_path)
    cache = tree["cache"] / "modules"
    cache.mkdir()
    cache.chmod(0o777)
    seen = _run(tree, HBFSIM_MODULE_CACHE_DIR=None)
    assert "HBFSIM_MODULE_CACHE_DIR" not in seen
    assert "module cache" in seen["__stderr__"]


def test_a_relative_vllm_cache_gives_no_module_cache(tmp_path):
    # The agent refuses a relative HBFSIM_MODULE_CACHE_DIR and stops the run.
    tree = _tree(tmp_path)
    (tmp_path / "relative-cache" / "triton").mkdir(parents=True)
    seen = _run(tree, HBFSIM_MODULE_CACHE_DIR=None, HBFSIM_VLLM_CACHE="relative-cache")
    assert "HBFSIM_MODULE_CACHE_DIR" not in seen


def test_placement_is_canonical_without_evaluation_scripts(tmp_path):
    tree = _tree(tmp_path)
    root = tree["root"]
    shutil.copy2(HERE.parents[2] / "scripts/placement.py", root / "scripts")
    shutil.copy2(HERE.parent / "hbfsim_placement.py", root / "adapters/vllm")
    profiles = root / "configs/profiles/arch"
    profiles.mkdir(parents=True)
    shutil.copy2(HERE.parents[2] / "configs/profiles/arch/a1.json", profiles)
    seen = _run(tree, "--placement", "d", HBFSIM_PLACEMENT="c")
    assert seen["HBFSIM_PLACEMENT"] == "daisy-chain"
    assert seen["HBFSIM_FAST_PROFILE"] == str(profiles / "a1.json")


def test_accesses_are_counted_only_for_request_accounting(tmp_path):
    tree = _tree(tmp_path)
    assert "HBFSIM_FAST_ACCESS_COUNT" not in _run(tree)
    assert _run(tree, "--request-accounting")["HBFSIM_FAST_ACCESS_COUNT"] == "1"


def test_coverage_tmpfs_is_published_after_validation(tmp_path):
    tree = _tree(tmp_path)
    wrapper = tree["root"] / "scripts" / "run_with_bpftime.sh"
    with wrapper.open("a") as script:
        script.write('printf "checked\\n" > "$HBFSIM_COVERAGE_PATH"\n')
    seen = _run(tree, "--coverage-tmpfs")
    path = pathlib.Path(seen["HBFSIM_COVERAGE_PATH"])
    assert path.is_relative_to("/dev/shm") and not path.exists()
    assert (tmp_path / "coverage.jsonl").read_text() == "checked\n"


def test_hybrid_overrides_inherited_fast_profile_before_ptx_staging(tmp_path):
    seen = _run(_tree(tmp_path), "--comprehensive-ratio", "0.1",
                HBFSIM_FAST_IMPL="settle", HBFSIM_FAST_PROFILE="stale")
    assert seen["HBFSIM_FAST_IMPL"] == "helper"
    assert "HBFSIM_FAST_PROFILE" not in seen
