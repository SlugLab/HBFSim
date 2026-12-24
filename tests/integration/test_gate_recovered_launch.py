#!/usr/bin/env python3
"""CPU test: the gate leaves launches of recovered kernels to the bpftime agent.

A kernel recovered from machine code can take other parameters than its original: one struct becomes many scalars. The
runtime entries of the launch gate see the original's arguments and cannot judge the recovered kernel with them; the
agent's driver hook has the byte map and asks the gate with the right arguments. So for a function announced by
hbfsim_defer_recovered_cuda_function_v1 the runtime entry forwards the call without a decision of its own.

CUDA unloads its images while the process exits, after the static objects of this library are gone. Withdrawing a
function then must not touch destroyed tables.
"""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "reproduction_gate_cpu"


class Dim(C.Structure):
    _fields_ = [("x", C.c_uint), ("y", C.c_uint), ("z", C.c_uint)]


def child(case):
    tmp = Path(os.environ["HBFSIM_FAKE_CUDA_DIR"])
    fake = C.CDLL(str(tmp / "libcudart.so.12"), mode=os.RTLD_GLOBAL | os.RTLD_NOW)
    gate = C.CDLL(os.environ["HBFSIM_GATE_DSO"], mode=os.RTLD_GLOBAL | os.RTLD_NOW)
    libc = C.CDLL(None)
    defer = getattr(gate, "hbfsim_defer_recovered_cuda_function_v1", None)
    if defer is None:
        print("the gate has no hbfsim_defer_recovered_cuda_function_v1")
        return 1
    defer.argtypes = [C.c_void_p]
    unbind = gate.hbfsim_unbind_original_cuda_function
    unbind.argtypes, unbind.restype = [C.c_void_p, C.c_void_p], None
    kernel, other = 0x5000, 0x6000
    if case == "exit":
        # Handlers run last in, first out: these run after the gate's static objects are destroyed.
        for handle in range(0x5000, 0x5000 + 64 * 16, 16):
            libc.__cxa_atexit(C.cast(unbind, C.c_void_p), C.c_void_p(handle), None)
        for handle in range(0x5000, 0x5000 + 64 * 16, 16):
            assert defer(handle) == 0
        return 0
    libc.dlvsym.argtypes, libc.dlvsym.restype = [C.c_void_p, C.c_char_p, C.c_char_p], C.c_void_p
    Launch = C.CFUNCTYPE(C.c_int, C.c_void_p, Dim, Dim, C.c_void_p, C.c_size_t, C.c_void_p)
    entries = {"kernel": Launch(libc.dlvsym(gate._handle, b"__cudaLaunchKernel", b"libcudart.so.13")),
               "symbol": Launch(libc.dlvsym(gate._handle, b"cudaLaunchKernel", b"libcudart.so.12"))}
    calls = {"kernel": fake.fake_private_calls, "symbol": fake.fake_public_calls}
    one, coverage = Dim(1, 1, 1), Path(os.environ["HBFSIM_COVERAGE_PATH"])

    def decisions():
        gate.hbfsim_coverage_flush_v1()
        return len([x for x in coverage.read_text().splitlines() if x.strip()]) if coverage.exists() else 0

    def launched(entry, function):
        """(result, launches that reached CUDA, decisions of the gate) of one launch."""
        reached, seen = calls[entry](), decisions()
        result = entries[entry](function, one, one, None, 0, None)
        return result, calls[entry]() - reached, decisions() - seen

    fake.fake_reset(0)
    assert defer(None) != 0, "no function"
    for entry in entries:
        assert launched(entry, kernel) == (0, 1, 1), "an ordinary launch is decided at the runtime entry"
        assert defer(kernel) == 0
        assert launched(entry, kernel) == (0, 1, 0), "a recovered kernel is left to the agent"
        assert launched(entry, other) == (0, 1, 1), "other kernels are not"
        unbind(kernel, None)
        assert launched(entry, kernel) == (0, 1, 1), "a withdrawn function is decided here again"
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--cc", default="cc")
    parser.add_argument("--child")
    args = parser.parse_args()
    if args.child:
        return child(args.child)
    with tempfile.TemporaryDirectory(prefix="hbfsim-gate-recovered-") as tmp:
        tmp = Path(tmp)
        # As in test_gate_runtime_launch_cost.py; here a host stub resolves to itself.
        (tmp / "fake_cudart.c").write_text(
            (FIXTURE / "fake_cudart.c").read_text().replace("{ (void)f; *out = 0; return 1; }", "{ *out = (void*)f; return 0; }") +
            "int fake_cudaDeviceSynchronize13(void) { return 801; }\n"
            '__asm__(".symver fake_cudaDeviceSynchronize13,cudaDeviceSynchronize@libcudart.so.13");\n')
        (tmp / "cudart.map").write_text((FIXTURE / "cudart.map").read_text().replace(
            "libcudart.so.13 { global: __cudaLaunchKernel;", "libcudart.so.13 { global: __cudaLaunchKernel; cudaDeviceSynchronize;"))
        for argv in ([args.cc, "-shared", "-fPIC", "-Wl,-soname,libcuda.so.1", str(FIXTURE / "fake_cuda.c"), "-o", str(tmp / "libcuda.so.1")],
                     [args.cc, "-shared", "-fPIC", "-Wl,-soname,libcudart.so.12", "-Wl,--version-script=" + str(tmp / "cudart.map"),
                      str(tmp / "fake_cudart.c"), "-o", str(tmp / "libcudart.so.12")]):
            subprocess.run(argv, check=True)
        (tmp / "libcudart.so.13").symlink_to("libcudart.so.12")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HBFSIM_FAKE_CUDA_DIR=str(tmp), HBFSIM_GATE_DSO=str(args.gate.resolve()),
                   HBFSIM_INSTRUMENTATION_POLICY="partial", HBFSIM_COVERAGE_PATH=str(tmp / "coverage.jsonl"),
                   LD_LIBRARY_PATH=str(tmp) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
        env.pop("HBFSIM_PASS_MANIFEST_PATH", None)
        failed = 0
        for case in ("launch", "exit"):
            done = subprocess.run([sys.executable, __file__, "--child", case], env=env, text=True, capture_output=True, timeout=60)
            print(case, "PASS" if done.returncode == 0 else f"FAIL {done.returncode}", done.stdout[-600:], done.stderr[-1500:])
            failed += done.returncode != 0
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
