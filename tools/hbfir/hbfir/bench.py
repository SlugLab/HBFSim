"""Toy workloads, PTX variants, and one-case runner (used by tests and bench).

Each case's input buffer is the registered range: the host keeps one u32
state word per 4 KiB page of it, bumps __hbf_epoch every launch (so every
page can be claimed again) and reads back __hbf_claims / __hbf_max_stall.
"""
from __future__ import annotations

import ctypes
import hashlib
import pathlib
import statistics
from dataclasses import dataclass, field

import numpy as np

from . import toolchain
from .instrument import Options, instrument
from .ptx_backend import emit_ptx
from .ptx_frontend import parse_ptx

PAGE = 4096
STEPS = 64


@dataclass
class Case:
    kernel: str
    grid: int
    block: int
    inputs: np.ndarray
    out_n: int
    scalars: list
    pages_touched: int
    serial_claims: int  # first touches on one thread's critical path


def _chain_input(steps):
    # next[x] = x + 1024: each hop lands on the next 4 KiB page, same offset.
    return (np.arange((steps + 1) * 1024, dtype=np.uint32) + 1024)


CASES = {
    "chain1": Case("hbf_chain", 1, 1, _chain_input(STEPS), 1, [ctypes.c_int(STEPS)], STEPS, STEPS),
    "chain32": Case("hbf_chain", 1, 32, _chain_input(STEPS), 32, [ctypes.c_int(STEPS)], STEPS, STEPS),
    "mlp4": Case("hbf_mlp4", 1, 1, np.arange(4 * 1024, dtype=np.uint32), 1, [ctypes.c_uint(1024)], 4, 1),
    "stream": Case("hbf_stream", (1 << 24) // 256, 256, np.arange(1 << 24, dtype=np.float32), 1 << 24,
                   [ctypes.c_uint(1 << 24)], (1 << 26) // PAGE, 1),
    "cpasync_chain1": Case("hbf_cpasync_chain", 1, 1, _chain_input(STEPS), 1, [ctypes.c_int(STEPS)],
                           STEPS, STEPS),
    # Two-stage pipeline: tile k+1 is in flight while the thread waits for
    # tile k, so pairs of first touches overlap: STEPS / 2 serial latencies.
    "cpasync_pipe": Case("hbf_cpasync_pipe", 1, 32, np.arange(STEPS * 1024, dtype=np.uint32), 32,
                         [ctypes.c_int(STEPS), ctypes.c_uint(1024)], STEPS, STEPS // 2),
}

VARIANTS = (["native"] + [f"{c}-{w}" for c in ("thread", "wave") for w in ("spin", "sleep", "compute")]
            + ["thread-spin-eager", "thread-compute-eager"])


@dataclass
class Variant:
    name: str
    lat_ns: int = 0


@dataclass
class Result:
    case: str
    variant: str
    lat_ns: int
    times_us: list = field(default_factory=list)
    output_sha: str = ""
    claims: int = 0
    max_stall_ns: int = 0

    @property
    def median_us(self) -> float:
        return statistics.median(self.times_us)


def build_images(ptx_text: str, workdir) -> dict[str, bytes]:
    """Assemble every variant of the toy PTX module to a sm_120 cubin."""
    wd = pathlib.Path(workdir)
    m = parse_ptx(ptx_text)
    images = {}
    for v in VARIANTS:
        if v == "native":
            text = emit_ptx(m)
        else:
            claim, wait, *acc = v.split("-")
            opts = Options(claim=claim, wait=wait, account=acc[0] if acc else "lazy")
            text = emit_ptx(instrument(m, opts)[0])
        p = wd / f"{v}.ptx"
        p.write_text(text)
        res = toolchain.ptxas(p, wd / f"{v}.cubin", arch="sm_120")
        if res.returncode != 0:
            raise RuntimeError(f"ptxas {v}: {res.stderr}")
        images[v] = (wd / f"{v}.cubin").read_bytes()
    return images


def _case_buffers(gpu, name: str, case: Case):
    key = ("case", name)
    if key not in gpu.cache:
        inp = gpu.alloc(case.inputs.nbytes)
        gpu.htod(inp, case.inputs.tobytes())
        out = gpu.alloc(case.out_n * 4)
        pages = -(-case.inputs.nbytes // PAGE)
        state = gpu.alloc(pages * 4)
        gpu.memset32(state, 0, pages)
        gpu.cache[key] = {"in": inp, "out": out, "state": state, "pages": pages, "epoch": 0}
    return gpu.cache[key]


def _module(gpu, images, variant: str):
    key = ("mod", variant, id(images))
    if key not in gpu.cache:
        gpu.cache[key] = gpu.load(images[variant])
    return gpu.cache[key]


def _set(gpu, mod, name, value, fmt):
    p = gpu.global_ptr(mod, name)
    if p is not None:
        gpu.htod(p, np.array([value], dtype=fmt).tobytes())
    return p


def run_case(gpu, images, case: Case | str, variant: Variant, reps: int = 10, warmup: int = 2) -> Result:
    name = case if isinstance(case, str) else next(k for k, v in CASES.items() if v is case)
    case = CASES[name]
    bufs = _case_buffers(gpu, name, case)
    mod = _module(gpu, images, variant.name)
    func = gpu.function(mod, case.kernel)
    res = Result(name, variant.name, variant.lat_ns)
    args = [bufs["in"], bufs["out"], *case.scalars]
    for i in range(warmup + reps):
        gpu.memset32(bufs["out"], 0, case.out_n)
        bufs["epoch"] += 1
        _set(gpu, mod, "__hbf_lo", bufs["in"], np.uint64)
        _set(gpu, mod, "__hbf_span", case.inputs.nbytes, np.uint64)
        _set(gpu, mod, "__hbf_state", bufs["state"], np.uint64)
        _set(gpu, mod, "__hbf_lat", variant.lat_ns, np.uint64)
        _set(gpu, mod, "__hbf_epoch", bufs["epoch"], np.uint32)
        _set(gpu, mod, "__hbf_claims", 0, np.uint32)
        _set(gpu, mod, "__hbf_max_stall", 0, np.uint64)
        gpu.sync()
        us = gpu.launch(func, case.grid, case.block, args)
        if i >= warmup:
            res.times_us.append(us)
    out = gpu.dtoh(bufs["out"], case.out_n * 4)
    res.output_sha = hashlib.sha256(out).hexdigest()
    pc = gpu.global_ptr(mod, "__hbf_claims")
    if pc is not None:
        res.claims = int(np.frombuffer(gpu.dtoh(pc, 4), dtype=np.uint32)[0])
        ps = gpu.global_ptr(mod, "__hbf_max_stall")
        res.max_stall_ns = int(np.frombuffer(gpu.dtoh(ps, 8), dtype=np.uint64)[0])
    return res
