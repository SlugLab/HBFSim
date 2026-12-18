#!/usr/bin/env python3
"""CPU regression: per-launch host cost of the launch gate's runtime wrapper.

Every cudaLaunchKernel of a PyTorch/vLLM kernel goes through the gate's
cudaLaunchKernel wrapper.  The wrapper must not run a linear symbol-table
search (dladdr) for each launch: on a Qwen3-30B request that search took
about half of the host time of the instrumented generation (perf, 2026-12-18).

The test builds an inert fake driver and a versioned fake cudart, preloads a
shim that counts dladdr calls, loads the real gate DSO and launches a host
stub through the wrapper N times under the partial instrumentation policy.
It checks that every launch reaches the fake cudart once and that the launches
after the first one make no dladdr call.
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

SHIM = r'''
#define _GNU_SOURCE
#include <dlfcn.h>
static unsigned long calls;
int dladdr(const void *address, Dl_info *info)
{
    static int (*real)(const void *, Dl_info *);
    if (!real) real = (int (*)(const void *, Dl_info *))dlsym(RTLD_NEXT, "dladdr");
    ++calls;
    return real(address, info);
}
unsigned long shim_dladdr_calls(void) { return calls; }
'''


class Dim(C.Structure):
    _fields_ = [("x", C.c_uint), ("y", C.c_uint), ("z", C.c_uint)]


def child(launches):
    tmp = Path(os.environ["HBFSIM_FAKE_CUDA_DIR"])
    shim = C.CDLL(str(tmp / "libdladdr_count.so"), mode=os.RTLD_GLOBAL)
    shim.shim_dladdr_calls.restype = C.c_ulong
    fake = C.CDLL(str(tmp / "libcudart.so.12"), mode=os.RTLD_GLOBAL | os.RTLD_NOW)
    gate = C.CDLL(os.environ["HBFSIM_GATE_DSO"], mode=os.RTLD_GLOBAL | os.RTLD_NOW)
    libc = C.CDLL(None)
    libc.dlvsym.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
    libc.dlvsym.restype = C.c_void_p
    Launch = C.CFUNCTYPE(C.c_int, C.c_void_p, Dim, Dim, C.c_void_p, C.c_size_t, C.c_void_p)
    address = libc.dlvsym(gate._handle, b"cudaLaunchKernel", b"libcudart.so.12")
    assert address, "gate exports no cudaLaunchKernel@libcudart.so.12"
    launch = Launch(address)
    fake.fake_reset.argtypes = [C.c_int]
    # A host stub inside a shared library, as PyTorch's are.
    stub = C.cast(fake.fake_public_calls, C.c_void_p).value
    one = Dim(1, 1, 1)
    fake.fake_reset(0)
    first = launch(stub, one, one, None, 0, None)
    before = shim.shim_dladdr_calls()
    results = [launch(stub, one, one, None, 0, None) for _ in range(launches)]
    after = shim.shim_dladdr_calls()
    out = {"first_result": first, "results_nonzero": sum(1 for r in results if r != 0),
           "launches": launches, "reached_cudart": fake.fake_public_calls(),
           "dladdr_calls_after_first": after - before}
    print(json.dumps(out))
    ok = (first == 0 and out["results_nonzero"] == 0 and
          out["reached_cudart"] == launches + 1 and out["dladdr_calls_after_first"] == 0)
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--cc", default="cc")
    parser.add_argument("--launches", type=int, default=1000)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        return child(args.launches)
    with tempfile.TemporaryDirectory(prefix="hbfsim-gate-launch-cost-") as tmp:
        tmp = Path(tmp)
        (tmp / "shim.c").write_text(SHIM)
        # The fixture's cudart lacks cudaDeviceSynchronize@libcudart.so.13,
        # which the gate imports; add it to a copy.
        (tmp / "fake_cudart.c").write_text(
            (FIXTURE / "fake_cudart.c").read_text() +
            "int fake_cudaDeviceSynchronize13(void) { return 801; }\n"
            "__asm__(\".symver fake_cudaDeviceSynchronize13,"
            "cudaDeviceSynchronize@libcudart.so.13\");\n")
        (tmp / "cudart.map").write_text(
            (FIXTURE / "cudart.map").read_text().replace(
                "libcudart.so.13 { global: __cudaLaunchKernel;",
                "libcudart.so.13 { global: __cudaLaunchKernel; cudaDeviceSynchronize;"))
        commands = [
            [args.cc, "-shared", "-fPIC", "-Wl,-soname,libcuda.so.1",
             str(FIXTURE / "fake_cuda.c"), "-o", str(tmp / "libcuda.so.1")],
            [args.cc, "-shared", "-fPIC", "-Wl,-soname,libcudart.so.12",
             "-Wl,--version-script=" + str(tmp / "cudart.map"),
             str(tmp / "fake_cudart.c"), "-o", str(tmp / "libcudart.so.12")],
            [args.cc, "-shared", "-fPIC", str(tmp / "shim.c"), "-o",
             str(tmp / "libdladdr_count.so"), "-ldl"],
        ]
        for argv in commands:
            subprocess.run(argv, check=True)
        (tmp / "libcudart.so.13").symlink_to("libcudart.so.12")
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES="", HBFSIM_FAKE_CUDA_DIR=str(tmp),
                   HBFSIM_GATE_DSO=str(args.gate.resolve()),
                   HBFSIM_INSTRUMENTATION_POLICY="partial",
                   LD_PRELOAD=str(tmp / "libdladdr_count.so"),
                   LD_LIBRARY_PATH=str(tmp) + ":" + env.get("LD_LIBRARY_PATH", ""))
        for name in ("HBFSIM_PASS_MANIFEST_PATH", "HBFSIM_COVERAGE_PATH"):
            env.pop(name, None)
        done = subprocess.run([sys.executable, __file__, "--child",
                               "--launches", str(args.launches)],
                              env=env, text=True, capture_output=True, timeout=120)
        sys.stdout.write(done.stdout)
        sys.stderr.write(done.stderr[-4000:])
        print("gate_runtime_launch_cost:", "PASS" if done.returncode == 0 else "FAIL")
        return done.returncode


if __name__ == "__main__":
    raise SystemExit(main())
