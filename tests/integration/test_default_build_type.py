#!/usr/bin/env python3
"""A configure without CMAKE_BUILD_TYPE builds optimised, with assertions on.

An empty build type compiles without any -O flag; the launch gate, the vLLM
extension and the PTX pass then run unoptimised on every kernel launch.  The
CPU tests check with assert(), so Release must not define NDEBUG.

usage: test_default_build_type.py <cmake> <source-dir>
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile

OPTIONS = ["-DHBFSIM_ENABLE_CUDA=OFF", "-DHBFSIM_ENABLE_MQSIM=OFF", "-DBUILD_TESTING=OFF"]


def configure(cmake: str, source: pathlib.Path, build: pathlib.Path, *extra: str) -> None:
    proc = subprocess.run([cmake, "-S", str(source), "-B", str(build), "-G", "Ninja",
                           *OPTIONS, *extra], text=True, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(f"configure failed:\n{proc.stdout}{proc.stderr}")


def cached(build: pathlib.Path, name: str) -> str | None:
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line.startswith(f"{name}:"):
            return line.split("=", 1)[1]
    return None


def compile_flags(build: pathlib.Path) -> list[str]:
    text = (build / "build.ninja").read_text()
    rules = list((build / "CMakeFiles").glob("rules.ninja")) + \
        list(build.glob("CMakeFiles/*/rules.ninja"))
    for rule in rules:
        text += rule.read_text()
    return re.findall(r"^\s*FLAGS = (.*)$", text, flags=re.MULTILINE)


def main() -> int:
    cmake, source = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
    failures = []
    with tempfile.TemporaryDirectory(prefix="hbfsim-build-type-") as root:
        default = pathlib.Path(root) / "default"
        configure(cmake, source, default)
        if cached(default, "CMAKE_BUILD_TYPE") != "Release":
            failures.append(f"default CMAKE_BUILD_TYPE is {cached(default, 'CMAKE_BUILD_TYPE')!r}, "
                            "expected 'Release'")
        flags = compile_flags(default)
        if not flags:
            failures.append("no compile FLAGS found in build.ninja")
        if not all(re.search(r"(^|\s)-O[1-3s]?(\s|$)", line) for line in flags):
            failures.append(f"a compile line has no -O flag: {flags[:3]}")
        if any("-DNDEBUG" in line for line in flags):
            failures.append("Release defines NDEBUG: assert() in the tests would not run")
        debug = pathlib.Path(root) / "debug"
        configure(cmake, source, debug, "-DCMAKE_BUILD_TYPE=Debug")
        if cached(debug, "CMAKE_BUILD_TYPE") != "Debug":
            failures.append("an explicit -DCMAKE_BUILD_TYPE=Debug was not kept")
    for failure in failures:
        print(f"FAIL: {failure}")
    if not failures:
        print("default build type: Release, assertions on; explicit build type kept")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
