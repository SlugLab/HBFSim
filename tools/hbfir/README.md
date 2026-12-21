# HBF-IR: a minimal IR and pass for HBFSim-style load instrumentation (AMD portability PoC)

Status: proof of concept, standalone (Python 3 + pytest, no HBFSim build
dependency). Nothing under src/ or third_party/ is touched; HBFSim's real
PTX pass (src/ptxpass_hbf) is unchanged and remains the production path.

Purpose: show that the per-load work HBFSim does on PTX can be expressed once,
target-neutrally, and lowered to both NVIDIA PTX and AMDGPU (amdgcn) code.

## Pipeline

    toy.cu --nvcc -ptx--------> PTX ----------\                     /--> PTX --ptxas--> sm_120 cubin (NVIDIA GPU)
                                               > HBF-IR --pass--> HBF-IR
    toy.cu --clang -x hip ----> AMDGPU LLVM IR/                     \--> LLVM IR --opt/llc/lld--> gfx942 / gfx1201 code object
                                                                         (compile + disassemble only; no AMD GPU here)

- hbfir/ir.py: data model and text format (the IR definition is in its docstring).
- hbfir/ptx_frontend.py, hbfir/amdgpu_frontend.py: classify loads, cp.async
  copy/commit/wait, stores, boundaries; everything else stays opaque text,
  so frontend -> backend without instrumentation is byte-identical.
- hbfir/instrument.py: the one target-neutral pass.
- hbfir/ptx_backend.py, hbfir/amdgpu_backend.py: lowerings and the
  PTX-to-AMDGPU primitive mapping table (in the amdgpu_backend docstring).
- hbfir/cuda_runner.py, hbfir/bench.py: ctypes CUDA driver runner and toy cases.

## Semantics (simplified HBFSim FAST mode)

Per global load / cp.async source read: read the clock; if the address lies
in the registered hull and the page state word is older than this launch's
epoch, claim the page with one atomic max (thread mode) or one atomic per
distinct page per wave (wave mode: ballot, find-first-set, readlane/shfl);
the claiming access is ready at issue time + L, others at 0. Wait at the
first consumer (first later instruction naming a destination register, else
the next boundary), or at cp.async.wait_group for the groups it completes.
Wait flavours: spin (busy-wait on the clock), sleep (nanosleep / s_sleep
loop), compute (no wait; computed stall published at exit, once per warp).
Every wait is warp-uniform: on NVIDIA the lanes first agree on the warp's
largest remaining time (redux.sync.max), because a per-lane nanosleep wait
lets the other lanes run ahead under independent thread scheduling; AMD
waves run in lockstep (the computed stall uses wave.reduce.umax).
The claim's account step (claimed flag, counter, ready time) is placed at
the consumer by default (--account lazy): on AMDGPU a returning atomic is
retired by the in-order vmcnt counter, so reading it right after the claim
would also wait for every earlier load.

Not modeled (HBFSim has them): per-page latency table, pool queue, HBM
cache tags, refetch, request sizes, aggregate metadata, L2 eviction policy,
TMA / bulk copies (refused as unsupported), atomics and reductions, .func
device functions, multiple disjoint ranges (one hull + per-page sentinel).

## Host protocol (both targets)

Module globals: __hbf_lo, __hbf_span (hull), __hbf_state (u32 per page;
0xffffffff = never claimable), __hbf_lat (PTX: ns; AMDGPU: steady-counter
ticks, rate from hipDeviceAttributeWallClockRate), __hbf_epoch (bump every
launch), outputs __hbf_claims and __hbf_max_stall.

## Commands

    cd tools/hbfir
    python3 -m pytest -q tests                 # GPU tests use the configured file lock
    python3 -m hbfir ir x.ptx --instrumented    # print HBF-IR
    python3 -m hbfir instrument x.ptx -o y.ptx --claim wave --wait sleep
    python3 -m hbfir instrument x.gfx942.ll -o y.ll

Tool paths: HBFIR_CUDA (default /usr/local/cuda-13.0), HBFIR_LLVM_BIN
(default /usr/lib/llvm-20/bin), HBFIR_GPU_LOCK (defaults to the environment
variable HBFSIM_GPU_LOCK). Set the latter to the lock file used by CTest
when sharing a GPU. An empty path disables locking.
