"""Locate and drive the external compilers (nvcc/ptxas, clang/opt/llc/lld).

Override the tool locations with HBFIR_CUDA (CUDA root) and
HBFIR_LLVM_BIN (an LLVM bin directory whose llc has the AMDGPU target).
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
from dataclasses import dataclass

CUDA = pathlib.Path(os.environ.get("HBFIR_CUDA", "/usr/local/cuda-13.0"))
LLVM_BIN = pathlib.Path(os.environ.get("HBFIR_LLVM_BIN", "/usr/lib/llvm-20/bin"))


def _cuda(tool: str) -> str | None:
    p = CUDA / "bin" / tool
    return str(p) if p.exists() else shutil.which(tool)


def _llvm(tool: str) -> str | None:
    p = LLVM_BIN / tool
    return str(p) if p.exists() else None


def have_cuda() -> bool:
    return bool(_cuda("nvcc") and _cuda("ptxas"))


def have_llvm_amdgpu() -> bool:
    tools = [_llvm(t) for t in ("clang", "opt", "llc", "ld.lld", "llvm-objdump", "llvm-readelf")]
    if not all(tools):
        return False
    out = subprocess.run([_llvm("llc"), "--version"], capture_output=True, text=True).stdout
    return "amdgcn" in out


def _run(cmd, **kw):
    res = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    return res


def _check(res, what):
    if res.returncode != 0:
        raise RuntimeError(f"{what} failed ({res.returncode}):\n{res.stderr}\n{res.stdout}")
    return res


def cuda_to_ptx(src, out, arch="sm_120"):
    return _check(_run([_cuda("nvcc"), "-ptx", f"-arch={arch}", "-O3", src, "-o", out]), "nvcc -ptx")


def ptxas(ptx, cubin, arch="sm_120", verbose=False):
    cmd = [_cuda("ptxas"), f"-arch={arch}", "-O3", ptx, "-o", cubin]
    if verbose:
        cmd.insert(1, "-v")
    return _run(cmd)


def hip_to_llvm(src, out, arch="gfx942"):
    return _check(_run([_llvm("clang"), "-x", "hip", "--cuda-device-only", "-nogpulib", "-nogpuinc",
                        f"--offload-arch={arch}", "-O2", "-emit-llvm", "-S", src, "-o", out]),
                  "clang -x hip")


@dataclass
class CodeObject:
    path: pathlib.Path
    disasm: str
    symbols: str
    elf_machine: str


def amdgpu_compile(ll, workdir, arch="gfx942") -> CodeObject:
    """opt (always-inline, sroa, globaldce) -> llc -O2 -> ld.lld -shared -> objdump."""
    ll = pathlib.Path(ll)
    wd = pathlib.Path(workdir)
    stem = ll.stem
    opt_ll = wd / f"{stem}.opt.ll"
    obj = wd / f"{stem}.o"
    hsaco = wd / f"{stem}.hsaco"
    _check(_run([_llvm("opt"), "-passes=always-inline,sroa,globaldce", ll, "-S", "-o", opt_ll]), "opt")
    _check(_run([_llvm("llc"), "-O2", "-mtriple=amdgcn-amd-amdhsa", f"-mcpu={arch}", "-filetype=obj",
                 opt_ll, "-o", obj]), "llc")
    _check(_run([_llvm("ld.lld"), "-shared", obj, "-o", hsaco]), "ld.lld")
    dis = _check(_run([_llvm("llvm-objdump"), "-d", "--triple=amdgcn-amd-amdhsa", f"--mcpu={arch}", hsaco]),
                 "llvm-objdump").stdout
    syms = _check(_run([_llvm("llvm-readelf"), "-s", hsaco]), "readelf -s").stdout
    hdr = _check(_run([_llvm("llvm-readelf"), "-h", hsaco]), "readelf -h").stdout
    mach = re.search(r"Machine:\s+(\S+)", hdr)
    return CodeObject(hsaco, dis, syms, mach.group(1) if mach else "?")
