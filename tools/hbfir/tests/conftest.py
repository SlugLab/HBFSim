"""Shared fixtures for the HBF-IR tests.

Toolchain paths come from hbfir.toolchain (override with HBFIR_CUDA and
HBFIR_LLVM_BIN). A fixture skips when its compiler is missing, so the pure
Python tests still run on a machine without CUDA or LLVM.
"""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]  # tools/hbfir
sys.path.insert(0, str(ROOT))

from hbfir import toolchain  # noqa: E402

TOY = ROOT / "kernels" / "toy.cu"


@pytest.fixture(scope="session")
def toy_ptx(tmp_path_factory):
    if not toolchain.have_cuda():
        pytest.skip("nvcc/ptxas not found")
    out = tmp_path_factory.mktemp("ptx") / "toy.ptx"
    toolchain.cuda_to_ptx(TOY, out, arch="sm_120")
    return out.read_text()


def _toy_ll(tmp_path_factory, arch):
    if not toolchain.have_llvm_amdgpu():
        pytest.skip("LLVM with the AMDGPU target not found")
    out = tmp_path_factory.mktemp("ll") / f"toy.{arch}.ll"
    toolchain.hip_to_llvm(TOY, out, arch=arch)
    return out.read_text()


@pytest.fixture(scope="session")
def toy_ll_gfx942(tmp_path_factory):
    return _toy_ll(tmp_path_factory, "gfx942")


@pytest.fixture(scope="session")
def toy_ll_gfx1201(tmp_path_factory):
    return _toy_ll(tmp_path_factory, "gfx1201")
