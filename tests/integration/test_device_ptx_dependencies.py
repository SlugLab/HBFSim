#!/usr/bin/env python3
"""The device-helper PTX files are rebuilt when any header they include changes.

The helper PTX (generated/hbf_device.ptx, embedded into the runtime) and the
test PTX files that compile src/cuda_runtime/device/hbf_device.cu are made by
custom nvcc commands. If such a command lists only some of the headers as
dependencies, editing another one (for example include/hbfsim/arch_pool.hpp)
leaves the old helper in an incremental build: the build succeeds, the CPU
tests see the new header, and the GPU runs the old code.

For every such output in the build, this test computes the project headers
that hbf_device.cu includes (transitively, from the sources, skipping blocks
of build options that are off) and checks that
ninja knows each of them as an input of the output (explicit, implicit, or
recorded from a depfile).

usage: test_device_ptx_dependencies.py <ninja> <build-dir> <source-dir>
Exit 77 (skipped) when the build is not a Ninja build.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

OUTPUTS = [
    "generated/hbf_device.ptx",
    "generated/hbf_prefetch.ptx",
    "tests/gpu/wait_stats_live.ptx",
    "tests/gpu/access_accounting_live.ptx",
]
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')
OPTION_IF = re.compile(r'^\s*#\s*if\s+defined\((HBFSIM_ENABLE_\w+)\)\s*&&\s*\1\s*$')


def build_options(build: pathlib.Path) -> dict[str, bool]:
    options: dict[str, bool] = {}
    cache = build / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text().splitlines():
            match = re.match(r"(HBFSIM_ENABLE_\w+):BOOL=(\w+)", line)
            if match:
                options[match.group(1)] = match.group(2).upper() in ("ON", "1", "TRUE", "YES")
    return options


def includes(text: str, options: dict[str, bool]) -> list[str]:
    """Include names outside '#if defined(HBFSIM_ENABLE_X) && HBFSIM_ENABLE_X'
    blocks whose option is off in this build; every other conditional is
    taken as active (both branches count)."""
    names: list[str] = []
    stack: list[bool | None] = []  # None = a conditional this scan does not decide
    for line in text.splitlines():
        stripped = line.strip()
        option = OPTION_IF.match(line)
        if option:
            stack.append(options.get(option.group(1), True))
            continue
        if re.match(r"#\s*if", stripped):
            stack.append(None)
            continue
        if re.match(r"#\s*else", stripped) and stack and stack[-1] is not None:
            stack[-1] = not stack[-1]
            continue
        if re.match(r"#\s*endif", stripped) and stack:
            stack.pop()
            continue
        match = INCLUDE.match(line)
        if match and all(active is not False for active in stack):
            names.append(match.group(1))
    return names


def project_headers(source: pathlib.Path, options: dict[str, bool]) -> set[pathlib.Path]:
    roots = [source / "include", source / "src" / "cuda_runtime" / "device"]
    start = source / "src" / "cuda_runtime" / "device" / "hbf_device.cu"
    seen: set[pathlib.Path] = set()
    todo = [start]
    while todo:
        current = todo.pop()
        for name in includes(current.read_text(errors="replace"), options):
            for base in [current.parent, *roots]:
                candidate = (base / name).resolve()
                if candidate.is_file():
                    if candidate not in seen:
                        seen.add(candidate)
                        todo.append(candidate)
                    break
    return seen


def ninja_inputs(ninja: str, build: pathlib.Path, output: str) -> set[pathlib.Path]:
    inputs: set[pathlib.Path] = set()
    query = subprocess.run([ninja, "-C", str(build), "-t", "query", output],
                           text=True, capture_output=True)
    section = None
    for line in query.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("input:"):
            section = "input"
            continue
        if stripped.startswith("outputs:"):
            section = None
            continue
        if section == "input" and stripped:
            path = stripped.split()[-1]
            inputs.add((build / path).resolve())
    deps = subprocess.run([ninja, "-C", str(build), "-t", "deps", output],
                          text=True, capture_output=True)
    for line in deps.stdout.splitlines()[1:]:
        stripped = line.strip()
        if stripped:
            inputs.add((build / stripped).resolve())
    return inputs


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 64
    ninja, build, source = argv[1], pathlib.Path(argv[2]), pathlib.Path(argv[3]).resolve()
    if not (build / "build.ninja").is_file():
        print("SKIP: not a Ninja build")
        return 77
    headers = project_headers(source, build_options(build))
    checked = 0
    missing: list[str] = []
    for output in OUTPUTS:
        if not (build / output).is_file():
            continue
        checked += 1
        inputs = ninja_inputs(ninja, build, output)
        for header in sorted(headers):
            if header not in inputs:
                missing.append(f"{output}: {header.relative_to(source)}")
    for line in missing:
        print(f"not a dependency: {line}")
    print(f"{checked} device PTX outputs, {len(headers)} project headers, "
          f"{len(missing)} missing dependencies")
    if checked == 0:
        print("SKIP: no device PTX output built")
        return 77
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
