"""Minimal CUDA driver-API runner over ctypes (no pycuda / cupy needed).

Loads a cubin, sets module globals, launches a kernel and times it with CUDA
events. To serialize with other GPU tests, set HBFIR_GPU_LOCK or
HBFSIM_GPU_LOCK to the same lock file before starting Python.
"""
from __future__ import annotations

import contextlib
import ctypes
import fcntl
import os

LOCK = os.environ.get("HBFIR_GPU_LOCK", os.environ.get("HBFSIM_GPU_LOCK", ""))

_cu = None


class CudaError(RuntimeError):
    pass


def _lib():
    global _cu
    if _cu is None:
        _cu = ctypes.CDLL("libcuda.so.1")
    return _cu


def _check(rc, what):
    if rc != 0:
        s = ctypes.c_char_p()
        _lib().cuGetErrorString(rc, ctypes.byref(s))
        raise CudaError(f"{what}: CUDA error {rc} ({s.value.decode() if s.value else '?'})")


def gpu_available() -> bool:
    try:
        cu = _lib()
    except OSError:
        return False
    if cu.cuInit(0) != 0:
        return False
    n = ctypes.c_int()
    return cu.cuDeviceGetCount(ctypes.byref(n)) == 0 and n.value > 0


@contextlib.contextmanager
def gpu_lock(path: str = LOCK):
    if not path:
        yield
        return
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class Gpu:
    def __init__(self, device: int = 0):
        cu = _lib()
        self.cu = cu
        _check(cu.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        _check(cu.cuDeviceGet(ctypes.byref(dev), device), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        _check(cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), dev), "cuDevicePrimaryCtxRetain")
        _check(cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
        self.ev0, self.ev1 = ctypes.c_void_p(), ctypes.c_void_p()
        _check(cu.cuEventCreate(ctypes.byref(self.ev0), 0), "cuEventCreate")
        _check(cu.cuEventCreate(ctypes.byref(self.ev1), 0), "cuEventCreate")
        self.cache: dict = {}

    def load(self, image: bytes):
        mod = ctypes.c_void_p()
        _check(self.cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(image)), "cuModuleLoadData")
        return mod

    def function(self, mod, name: str):
        f = ctypes.c_void_p()
        _check(self.cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode()), f"cuModuleGetFunction {name}")
        return f

    def global_ptr(self, mod, name: str):
        p, n = ctypes.c_uint64(), ctypes.c_size_t()
        rc = self.cu.cuModuleGetGlobal_v2(ctypes.byref(p), ctypes.byref(n), mod, name.encode())
        if rc != 0:
            return None
        return p.value

    def alloc(self, nbytes: int) -> int:
        p = ctypes.c_uint64()
        _check(self.cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(nbytes)), "cuMemAlloc")
        return p.value

    def free(self, ptr: int):
        self.cu.cuMemFree_v2(ctypes.c_uint64(ptr))

    def htod(self, dst: int, data: bytes | memoryview):
        buf = ctypes.c_char_p(bytes(data))
        _check(self.cu.cuMemcpyHtoD_v2(ctypes.c_uint64(dst), buf, ctypes.c_size_t(len(data))), "cuMemcpyHtoD")

    def dtoh(self, src: int, nbytes: int) -> bytes:
        buf = ctypes.create_string_buffer(nbytes)
        _check(self.cu.cuMemcpyDtoH_v2(buf, ctypes.c_uint64(src), ctypes.c_size_t(nbytes)), "cuMemcpyDtoH")
        return buf.raw

    def memset32(self, dst: int, value: int, count: int):
        _check(self.cu.cuMemsetD32_v2(ctypes.c_uint64(dst), ctypes.c_uint(value), ctypes.c_size_t(count)),
               "cuMemsetD32")

    def sync(self):
        _check(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")

    def launch(self, func, grid: int, block: int, args: list, shmem: int = 0) -> float:
        """Launch on the legacy stream; return elapsed microseconds (CUDA events)."""
        cargs = [a if isinstance(a, ctypes._SimpleCData) else ctypes.c_uint64(a) for a in args]
        params = (ctypes.c_void_p * len(cargs))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in cargs])
        cu = self.cu
        _check(cu.cuEventRecord(self.ev0, None), "cuEventRecord")
        _check(cu.cuLaunchKernel(func, grid, 1, 1, block, 1, 1, shmem, None, params, None), "cuLaunchKernel")
        _check(cu.cuEventRecord(self.ev1, None), "cuEventRecord")
        _check(cu.cuEventSynchronize(self.ev1), "cuEventSynchronize")
        ms = ctypes.c_float()
        _check(cu.cuEventElapsedTime(ctypes.byref(ms), self.ev0, self.ev1), "cuEventElapsedTime")
        return ms.value * 1000.0
