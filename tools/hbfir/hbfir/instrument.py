"""The target-neutral HBF-IR instrumentation pass (simplified HBFSim FAST mode).

For every global load (and every cp.async source read) the pass inserts,
immediately before the access:

    timer_read   %hbf.t<k>   (compute mode: real time + stall so far)
    claim_page   %hbf.c<k>   claim token for the first touch of a 4 KiB page of
                             a registered range in this launch (thread mode:
                             one atomic max per thread, the token is the old
                             page word; wave mode: one atomic per distinct
                             page per wave, the token is the claimed flag)
    account      %hbf.r<k>   ready time = claimed ? issue time + L : 0; also
                             counts the claim. Placed just before the stall
                             that consumes it ("lazy", default) or right after
                             the claim ("eager").

and then makes the thread wait for the ready time where the loaded data is
first needed:

  * an ordinary load: before the first later instruction of the same block
    that names one of its destination registers, or before the next block
    boundary (branch, return, barrier, call, fence, scope brace,
    cp.async.wait, end of block);
  * a cp.async copy: its ready time joins the open async group (fold_group);
    commit_group shifts the groups; cp.async.wait_group n waits for the groups
    it completes (all but the n newest), wait_all for all of them.

How the thread waits is the --wait option:
  spin     busy-wait on the device clock (HBFSim "fast_consume" wait)
  sleep    sleep in bounded steps until the ready time (nanosleep / s_sleep)
  compute  do not wait; add max(ready - now, 0) to a per-thread stall counter
           and publish the largest stall at exit (HBFSim computed stall)

Simplifications against HBFSim's real pass (documented in README.md): one
registered hull, one latency L for every page, no pool queue, no HBM-cache
tags, no refetch, no aggregate metadata, atomics/reductions not instrumented,
device functions (.func) not instrumented.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from . import ir

CLAIM_MODES = ("thread", "wave")
WAIT_MODES = ("spin", "sleep", "compute")
ACCOUNT_MODES = ("lazy", "eager")


@dataclass
class Options:
    claim: str = "thread"
    wait: str = "spin"
    page_shift: int = 12  # 4 KiB pages
    allow_unsupported: bool = False
    # Where the account op of an ordinary load goes. "eager": right after the
    # claim, before the load. "lazy" (default): just before the stall that
    # consumes the load, so nothing waits for the claim's atomic result
    # before the load issues. On AMDGPU a returning atomic is retired by
    # s_waitcnt vmcnt, which counts in issue order, so an eager account also
    # waits for every earlier load and serializes independent loads.
    # cp.async copies always account eagerly (fold_group needs the value).
    account: str = "lazy"

    def __post_init__(self):
        if self.account not in ACCOUNT_MODES:
            raise ValueError(f"account must be one of {ACCOUNT_MODES}")
        if self.claim not in CLAIM_MODES:
            raise ValueError(f"claim must be one of {CLAIM_MODES}")
        if self.wait not in WAIT_MODES:
            raise ValueError(f"wait must be one of {WAIT_MODES}")


@dataclass
class Report:
    loads: int = 0
    async_copies: int = 0
    stalls: int = 0
    unsupported: list = field(default_factory=list)
    rmw_not_instrumented: int = 0


class UnsupportedInstruction(Exception):
    pass


def _wait_op(names, opts, clear=False):
    attrs = {"on": list(names), "how": opts.wait}
    if clear:
        attrs["clear"] = True
    if opts.wait == "sleep":
        attrs.pop("how")
        return ir.Instr(ir.WAIT_SLEEP, "", attrs)
    return ir.Instr(ir.STALL, "", attrs)


def _kernel(k: ir.Kernel, opts: Options, rep: Report):
    waits = [i for i in k.instrs() if i.kind == ir.ASYNC_WAIT]
    has_async = any(i.kind in (ir.ASYNC_COPY, ir.ASYNC_COMMIT, ir.ASYNC_WAIT) for i in k.instrs())
    depth = (1 + max([w.attrs.get("n", 0) for w in waits] or [0])) if has_async else 0
    k.attrs.update(instrumented=True, claim=opts.claim, wait=opts.wait, async_depth=depth,
                   page_shift=opts.page_shift)
    idx = 0
    for bi, b in enumerate(k.blocks):
        out: list[ir.Instr] = []
        if bi == 0:
            out.append(ir.Instr(ir.KERNEL_ENTRY, "", {"wait": opts.wait, "claim": opts.claim,
                                                       "async_depth": depth}))
        pending: dict[str, str] = {}  # register -> ready-time name, in issue order
        unacc: dict[str, ir.Instr] = {}  # lazy mode: ready-time name -> its account op

        def wait(names):
            for n in names:
                if n in unacc:
                    out.append(unacc.pop(n))
            out.append(_wait_op(names, opts))
            rep.stalls += 1

        def flush():
            names = list(dict.fromkeys(pending.values()))
            if names:
                wait(names)
            out.extend(unacc.values())  # loads without destination registers
            unacc.clear()
            pending.clear()

        for ins in b.instrs:
            if ins.kind == ir.UNSUPPORTED:
                if not opts.allow_unsupported:
                    raise UnsupportedInstruction(
                        f"{k.name}: {ins.attrs.get('reason', '')}: {ins.text.strip()}")
                rep.unsupported.append(ins.text.strip())
                out.append(ins)
                continue
            if ins.attrs.get("phi"):
                out.append(ins)
                continue
            if ins.attrs.get("rmw"):
                rep.rmw_not_instrumented += 1
            if ins.attrs.get("boundary") or ins.kind == ir.ASYNC_WAIT:
                flush()
            else:
                order = list(ins.attrs.get("uses", [])) + list(ins.attrs.get("defs", []))
                hit = list(dict.fromkeys(pending[r] for r in order if r in pending))
                if hit:
                    wait(hit)
                    for r in [r for r, v in pending.items() if v in hit]:
                        del pending[r]
            if ins.kind in (ir.LOAD, ir.ASYNC_COPY):
                n = idx
                idx += 1
                t, c, r = f"%hbf.t{n}", f"%hbf.c{n}", f"%hbf.r{n}"
                claim = {"dst": c, "addr": ins.attrs["addr"], "guard": ins.attrs.get("guard"),
                         "mode": opts.claim, "page_shift": opts.page_shift,
                         "space": ins.attrs.get("space", "global")}
                if "ptr_type" in ins.attrs:
                    claim["ptr_type"] = ins.attrs["ptr_type"]
                acc = ir.Instr(ir.ACCOUNT, "", {"dst": r, "time": t, "claimed": c, "load": n,
                                                 "mode": opts.claim})
                out += [ir.Instr(ir.TIMER_READ, "", {"dst": t}), ir.Instr(ir.CLAIM_PAGE, "", claim)]
                if ins.kind == ir.ASYNC_COPY:
                    out += [acc, ir.Instr(ir.FOLD_GROUP, "", {"src": r}), ins]
                    rep.async_copies += 1
                else:
                    if opts.account == "eager":
                        out.append(acc)
                    else:
                        unacc[r] = acc
                    out.append(ins)
                    for d in ins.attrs.get("defs", []):
                        pending[d] = r
                    rep.loads += 1
                continue
            if ins.kind == ir.ASYNC_COMMIT:
                out.append(ins)
                out.append(ir.Instr(ir.COMMIT_GROUP, "", {"depth": depth}))
                continue
            if ins.kind == ir.ASYNC_WAIT:
                if ins.attrs.get("all"):
                    out.append(ir.Instr(ir.COMMIT_GROUP, "", {"depth": depth}))
                slots = [f"@g{j}" for j in range(ins.attrs.get("n", 0) + 1, depth + 1)]
                if slots:
                    out.append(_wait_op(slots, opts, clear=True))
                    rep.stalls += 1
                out.append(ins)
                continue
            if ins.attrs.get("exit") and opts.wait == "compute":
                out.append(ir.Instr(ir.KERNEL_EXIT, "", {"guard": ins.attrs.get("guard")}))
            out.append(ins)
        flush()
        b.instrs = out


def instrument(module: ir.Module, opts: Options | None = None) -> tuple[ir.Module, Report]:
    opts = opts or Options()
    m = copy.deepcopy(module)
    rep = Report()
    for k in m.kernels():
        _kernel(k, opts, rep)
    return m, rep
