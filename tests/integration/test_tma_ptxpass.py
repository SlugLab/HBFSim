#!/usr/bin/env python3
"""TMA transform on the eight PTX fixtures.

1. transform_tma (through ptx_tma_transform_driver) rewrites every fixture,
   and ptxas assembles the result in relocatable mode against the helper
   prototypes in tests/fixtures/ptx/tma_helper_prototypes.ptx.
2. ptxpass_hbf (transform_ptx) does not splice that output while the device
   helpers are missing: every tensor copy stays native and is reported as
   unsupported with the reason "tma_device_helpers_pending", so the launch
   gate refuses the kernel.

Usage: test_tma_ptxpass.py <driver> <ptxas> <sm_target> <ptxpass_hbf>
"""

import json
import pathlib
import re
import subprocess
import sys
import tempfile

TENSOR_PREFIXES = (
    "cp.async.bulk.tensor.",
    "cp.reduce.async.bulk.tensor.",
    "cp.async.bulk.prefetch.tensor.",
)
PENDING = " [tma_device_helpers_pending]"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def with_prototypes(ptx: str, prototypes: str) -> str:
    match = re.search(r"^\s*\.address_size[^\n]*\n", ptx, re.MULTILINE)
    require(match is not None, "fixture has no .address_size line")
    return ptx[: match.end()] + prototypes + ptx[match.end():]


def tensor_statements(ptx: str) -> int:
    return sum(
        1
        for line in ptx.splitlines()
        if line.strip().startswith(TENSOR_PREFIXES)
        or (line.strip().startswith("@") and
            line.strip().split(None, 1)[-1].startswith(TENSOR_PREFIXES))
    )


SKIP = 77  # ctest SKIP_RETURN_CODE


def ptxas_release(ptxas: pathlib.Path) -> tuple:
    output = subprocess.run([str(ptxas), "--version"], check=True,
                            capture_output=True, text=True).stdout
    match = re.search(r"release (\d+)\.(\d+)", output)
    require(match is not None, f"cannot read the release of {ptxas}")
    return (int(match.group(1)), int(match.group(2)))


def main() -> int:
    driver = pathlib.Path(sys.argv[1]).resolve()
    ptxas = pathlib.Path(sys.argv[2]).resolve()
    target = sys.argv[3]
    ptxpass = pathlib.Path(sys.argv[4]).resolve()
    release = ptxas_release(ptxas)
    if release < (13, 0):
        print(f"SKIP: the fixtures declare PTX .version 9.0, which needs ptxas "
              f"from CUDA 13.0 or newer; {ptxas} is release "
              f"{release[0]}.{release[1]}. Configure with "
              f"-DHBFSIM_TMA_PTXAS=<CUDA 13 ptxas> to run this test.")
        return SKIP
    prototypes = pathlib.Path(
        "tests/fixtures/ptx/tma_helper_prototypes.ptx").read_text()
    cases = (
        ("tests/fixtures/ptx/tma_sm120.ptx", "tma_sm120", target, 3),
        ("tests/fixtures/ptx/tensormap_update_sm120a.ptx",
         "tensormap_update_sm120a", "sm_120a", 5),
        ("tests/fixtures/ptx/tma_im2col_multicast_sm120.ptx",
         "tma_im2col_multicast_sm120", target, 3),
        ("tests/fixtures/ptx/tensormap_copy_sm120a.ptx",
         "tensormap_copy_sm120a", "sm_120a", 5),
        ("tests/fixtures/ptx/tma_reduce_sm120.ptx",
         "tma_reduce_sm120", target, 4),
        ("tests/fixtures/ptx/tma_prefetch_sm120.ptx",
         "tma_prefetch_sm120", target, 5),
        ("tests/fixtures/ptx/tma_cta_group2_sm120a.ptx",
         "tma_cta_group2_sm120a", "sm_120a", 3),
        ("tests/fixtures/ptx/tma_im2col_store_sm120.ptx",
         "tma_im2col_store_sm120", target, 5),
    )
    with tempfile.TemporaryDirectory(prefix="hbfsim-tma-ptx-") as directory:
        for index, (fixture_path, kernel, architecture, rewritten) in enumerate(cases):
            fixture = pathlib.Path(fixture_path).read_text()
            output_path = pathlib.Path(directory) / f"transformed-{index}.ptx"
            completed = subprocess.run(
                [str(driver), fixture_path, kernel, str(output_path)],
                text=True, capture_output=True, check=True,
            )
            fields = dict(
                line.split(" ", 1) if " " in line else (line, "")
                for line in completed.stdout.splitlines()
            )
            require(fields.get("rejection", "") == "",
                    f"{kernel}: rejected: {fields.get('rejection')}")
            require(fields.get("modified") == "1", f"{kernel}: not modified")
            require(int(fields["rewritten"]) == rewritten,
                    f"{kernel}: rewritten {fields['rewritten']} != {rewritten}")
            output = output_path.read_text()
            require("__hbfsim_tma_issue" in output, f"{kernel}: no issue call")
            if index in (0, 1, 2, 3, 6):
                require("HBFSim conjunctive TMA barrier poll" in output,
                        f"{kernel}: no conjunctive poll")
            if index == 1:
                for name in ("__hbfsim_tensormap_replace_begin",
                             "__hbfsim_tensormap_replace_commit",
                             "__hbfsim_tensormap_acquire"):
                    require(name in output, f"{kernel}: no {name}")
            if index == 2:
                for text in ("cvt.u32.u16", "_offset_0_32", "_mask32"):
                    require(text in output, f"{kernel}: no {text}")
            if index == 3:
                for name in ("__hbfsim_tensormap_copy_begin",
                             "__hbfsim_tensormap_copy_commit"):
                    require(name in output, f"{kernel}: no {name}")
            if index == 4:
                require("_reduction], 0;" in output, f"{kernel}: reduction")
                require("HBFSim TMA bulk-group full wait" in output,
                        f"{kernel}: no full wait")
            if index == 5:
                require("_direction], 2;" in output, f"{kernel}: direction")
                require("HBFSim TMA bulk-group read wait" in output,
                        f"{kernel}: no read wait")
                require("HBFSim TMA bulk-group full wait" in output,
                        f"{kernel}: no full wait")
            if index == 6:
                require("_cta_group], 2;" in output, f"{kernel}: cta_group")
                require("cta_group::2" not in output,
                        f"{kernel}: native cta_group::2 kept")
                require("_software trap;" in output, f"{kernel}: no trap")
            if index == 7:
                require("_direction], 1;" in output, f"{kernel}: direction")
                require("_access], 3;" in output, f"{kernel}: access mode")
                require("HBFSim TMA bulk-group read wait" in output,
                        f"{kernel}: no read wait")
            assembled_ptx = pathlib.Path(directory) / f"assembled-{index}.ptx"
            cubin_path = pathlib.Path(directory) / f"transformed-{index}.o"
            assembled_ptx.write_text(with_prototypes(output, prototypes))
            subprocess.run(
                [str(ptxas), "-c", f"--gpu-name={architecture}",
                 str(assembled_ptx), "--output-file", str(cubin_path)],
                check=True,
            )
            require(cubin_path.stat().st_size > 0, f"{kernel}: empty object")

            request = {"input": {"full_ptx": fixture, "to_patch_kernel": kernel}}
            passed = subprocess.run(
                [str(ptxpass)], input=json.dumps(request), text=True,
                capture_output=True, check=True,
            )
            response = json.loads(passed.stdout)
            require("__hbfsim_tma" not in response["output_ptx"],
                    f"{kernel}: TMA helper calls spliced without helpers")
            opcodes = response["coverage"]["unsupported_opcodes"]
            tensor = [op for op in opcodes if op.startswith(TENSOR_PREFIXES)]
            require(len(tensor) == tensor_statements(fixture) and tensor,
                    f"{kernel}: tensor entries {tensor}")
            require(all(op.endswith(PENDING) for op in tensor),
                    f"{kernel}: tensor entries without pending reason {tensor}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
