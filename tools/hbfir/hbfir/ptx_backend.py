"""HBF-IR -> PTX.

Opaque instructions are re-emitted unchanged; instrumentation ops are lowered
inline (no .func calls) so ptxas schedules them with the kernel. Instrumented
modules get seven .global state variables after .address_size, which the host
sets before each launch (cuModuleGetGlobal):

  __hbf_lo, __hbf_span   registered hull [lo, lo + span) in device addresses
  __hbf_state            device pointer to one u32 per page of the hull;
                         the host stores 0xffffffff for pages outside every
                         registered range (they can never be claimed)
  __hbf_lat              modeled first-touch latency L, nanoseconds
  __hbf_epoch            launch number (> every stored state except 0xffffffff)
  __hbf_claims           out: number of first-touch claims in the launch
  __hbf_max_stall        out (compute mode): largest per-thread stall, ns

Device clock: %globaltimer (ns). Sleep: nanosleep.u32 t sleeps in [0, 2t]
(PTX ISA), so the loop sleeps half the remaining time and re-checks.
Warp width: 32 (vote/shfl masks are .b32).
"""
from __future__ import annotations

import re

from . import ir

GLOBALS = [
    "",
    "// HBF-IR instrumentation state, set by the host before each launch",
    ".visible .global .align 8 .u64 __hbf_lo;",
    ".visible .global .align 8 .u64 __hbf_span;",
    ".visible .global .align 8 .u64 __hbf_state;",
    ".visible .global .align 8 .u64 __hbf_lat;",
    ".visible .global .align 8 .u64 __hbf_max_stall;",
    ".visible .global .align 4 .u32 __hbf_epoch;",
    ".visible .global .align 4 .u32 __hbf_claims;",
]

SCALARS_64 = ["lo", "span", "state", "lat", "a", "d", "pg", "sa", "now", "need", "rem", "x64", "v", "w", "stall"]
SCALARS_32 = ["epoch", "old", "rem32", "m", "x", "ld", "lp", "lane", "f", "fb", "pg32", "act"]
SCALARS_P = ["pin", "pw", "todo", "mine", "isl", "pn", "fbp", "gn", "nm", "lf"]

REGDECL_RE = re.compile(r"^\s*\.reg\s+\.(\w+)\s+(.*?);")
ADDR_RE = re.compile(r"^\[\s*([%\w$.]+)\s*(?:\+\s*(-?\w+))?\s*\]$")
SLEEP_CAP_NS = 1_000_000


def token(name: str) -> str:
    """Thread-mode claim token register: %hbf.c3 -> %hbf_o3 (b32 old page word)."""
    return "%hbf_o" + name.rsplit("c", 1)[1]


def reg(name: str) -> str:
    """IR value name -> PTX register: %hbf.t3 -> %hbf_t3, @g2 -> %hbf_g2."""
    if name.startswith("@g"):
        return "%hbf_g" + name[2:]
    return name.replace(".", "_")


def _reg_widths(decls: list[str]) -> tuple[dict, dict]:
    exact, prefix = {}, {}
    for d in decls:
        m = REGDECL_RE.match(d)
        if not m:
            continue
        t = m.group(1)
        bits = 1 if t == "pred" else int(re.sub(r"\D", "", t) or 0)
        for name in m.group(2).split(","):
            name = name.strip()
            pm = re.match(r"^(%[\w$]+)<\d+>$", name)
            if pm:
                prefix[pm.group(1)] = bits
            else:
                exact[name] = bits
    return exact, prefix


class _Lowerer:
    def __init__(self, k: ir.Kernel):
        self.k = k
        self.labels = 0
        self.exact, self.prefix = _reg_widths(k.decls)
        self.shift = k.attrs.get("page_shift", 12)
        self.depth = k.attrs.get("async_depth", 0)
        self.compute = k.attrs.get("wait") == "compute"

    def label(self) -> str:
        self.labels += 1
        return f"$hbf_L{self.labels}"

    def width(self, r: str) -> int:
        if r in self.exact:
            return self.exact[r]
        return self.prefix.get(re.sub(r"\d+$", "", r), 64)

    # -- address of a claim operand into a 64-bit register
    def addr(self, operand: str) -> tuple[list[str], str]:
        m = ADDR_RE.match(operand.strip())
        if not m:
            raise ValueError(f"unsupported address operand {operand!r}")
        base, off = m.group(1), m.group(2)
        out = []
        if base.startswith("%"):
            if self.width(base) == 32:
                out.append(f"cvt.u64.u32 %hbf_a, {base};")
                base = "%hbf_a"
        else:
            out.append(f"mov.u64 %hbf_a, {base};")
            base = "%hbf_a"
        if off:
            out.append(f"add.s64 %hbf_a, {base}, {off};")
            base = "%hbf_a"
        return out, base

    def in_range(self, op: ir.Instr) -> list[str]:
        out, a = self.addr(op.attrs["addr"])
        out += [f"sub.s64 %hbf_d, {a}, %hbf_lo;",
                "setp.lt.u64 %hbf_pin, %hbf_d, %hbf_span;"]
        g = op.attrs.get("guard")
        if g:
            if g.startswith("!"):
                out += [f"not.pred %hbf_gn, {g[1:]};", "and.pred %hbf_pin, %hbf_pin, %hbf_gn;"]
            else:
                out.append(f"and.pred %hbf_pin, %hbf_pin, {g};")
        return out

    def claim_thread(self, op) -> list[str]:
        # Token: the page word before the atomic max (the epoch when the
        # address is outside the hull, i.e. "not first"). Nothing reads it
        # until the account op, so the load is not held up by the atomic.
        o = token(op.attrs["dst"])
        return self.in_range(op) + [
            f"shr.u64 %hbf_pg, %hbf_d, {op.attrs.get('page_shift', self.shift)};",
            "shl.b64 %hbf_pg, %hbf_pg, 2;",
            "add.s64 %hbf_sa, %hbf_state, %hbf_pg;",
            f"mov.u32 {o}, %hbf_epoch;",
            f"@%hbf_pin atom.global.max.u32 {o}, [%hbf_sa], %hbf_epoch;",
        ]

    def claim_wave(self, op) -> list[str]:
        # One atomic per distinct page per warp: elect the lowest lane that
        # still has an unclaimed page, broadcast its page, let it claim for
        # every lane on the same page, repeat until no lane is left.
        c = reg(op.attrs["dst"])
        loop, done = self.label(), self.label()
        return self.in_range(op) + [
            f"shr.u64 %hbf_pg, %hbf_d, {op.attrs.get('page_shift', self.shift)};",
            "cvt.u32.u64 %hbf_pg32, %hbf_pg;",
            "activemask.b32 %hbf_act;",
            "mov.u32 %hbf_lane, %laneid;",
            "mov.pred %hbf_todo, %hbf_pin;",
            f"setp.ne.u32 {c}, 0, 0;",
            f"{loop}:",
            "vote.sync.ballot.b32 %hbf_m, %hbf_todo, %hbf_act;",
            "setp.eq.u32 %hbf_pn, %hbf_m, 0;",
            f"@%hbf_pn bra {done};",
            "brev.b32 %hbf_x, %hbf_m;",
            "clz.b32 %hbf_ld, %hbf_x;",
            "shfl.sync.idx.b32 %hbf_lp, %hbf_pg32, %hbf_ld, 31, %hbf_act;",
            "setp.eq.and.u32 %hbf_mine, %hbf_pg32, %hbf_lp, %hbf_todo;",
            "setp.eq.u32 %hbf_isl, %hbf_lane, %hbf_ld;",
            "mov.u32 %hbf_old, %hbf_epoch;",
            "cvt.u64.u32 %hbf_x64, %hbf_lp;",
            "shl.b64 %hbf_x64, %hbf_x64, 2;",
            "add.s64 %hbf_sa, %hbf_state, %hbf_x64;",
            "@%hbf_isl atom.global.max.u32 %hbf_old, [%hbf_sa], %hbf_epoch;",
            "setp.lt.u32 %hbf_lf, %hbf_old, %hbf_epoch;",
            "@%hbf_lf red.global.add.u32 [__hbf_claims], 1;",
            "selp.u32 %hbf_f, 1, 0, %hbf_lf;",
            "shfl.sync.idx.b32 %hbf_fb, %hbf_f, %hbf_ld, 31, %hbf_act;",
            "setp.ne.u32 %hbf_fbp, %hbf_fb, 0;",
            f"@%hbf_mine mov.pred {c}, %hbf_fbp;",
            "not.pred %hbf_nm, %hbf_mine;",
            "and.pred %hbf_todo, %hbf_todo, %hbf_nm;",
            f"bra {loop};",
            f"{done}:",
        ]

    def need(self, names: list[str]) -> tuple[list[str], str]:
        regs = [reg(n) for n in names]
        if len(regs) == 1:
            return [], regs[0]
        out = [f"max.u64 %hbf_need, {regs[0]}, {regs[1]};"]
        out += [f"max.u64 %hbf_need, %hbf_need, {r};" for r in regs[2:]]
        return out, "%hbf_need"

    def uniform_remaining(self, need: str) -> list[str]:
        # The warp's largest remaining time (u32 ns, capped at ~4.29 s) into
        # %hbf_rem32 / %hbf_rem for every active lane. A SIMT load returns for
        # all lanes at once, so the warp waits for its slowest lane. Waiting
        # per lane is not equivalent on sm_120: when only the claiming lane
        # runs the nanosleep loop, the other lanes run ahead (measured on
        # chain32, L = 2..16 us: 104..196 us added instead of 128..1024 us;
        # bar.warp.sync after the loop did not change it). AMD waves run in
        # lockstep, so the AMDGPU lowering needs no equivalent for waits.
        return ["activemask.b32 %hbf_act;",
                "mov.u64 %hbf_now, %globaltimer;",
                f"setp.lt.u64 %hbf_pw, {need}, %hbf_now;",
                f"sub.u64 %hbf_rem, {need}, %hbf_now;",
                "selp.b64 %hbf_rem, 0, %hbf_rem, %hbf_pw;",
                "min.u64 %hbf_rem, %hbf_rem, 4294967295;",
                "cvt.u32.u64 %hbf_rem32, %hbf_rem;",
                "redux.sync.max.u32 %hbf_rem32, %hbf_rem32, %hbf_act;",
                "cvt.u64.u32 %hbf_rem, %hbf_rem32;"]

    def wait(self, op) -> list[str]:
        out, need = self.need(op.attrs["on"])
        how = "sleep" if op.kind == ir.WAIT_SLEEP else op.attrs["how"]
        if how == "compute":
            # Computed stall (virtual time = real time + stall): the wait it
            # would have done is the remaining time against virtual time.
            out += ["mov.u64 %hbf_now, %globaltimer;",
                    "add.u64 %hbf_v, %hbf_now, %hbf_stall;",
                    f"setp.lt.u64 %hbf_pw, {need}, %hbf_v;",
                    f"sub.u64 %hbf_rem, {need}, %hbf_v;",
                    "selp.b64 %hbf_rem, 0, %hbf_rem, %hbf_pw;",
                    "min.u64 %hbf_rem, %hbf_rem, 4294967295;",
                    "cvt.u32.u64 %hbf_rem32, %hbf_rem;",
                    "activemask.b32 %hbf_act;",
                    "redux.sync.max.u32 %hbf_rem32, %hbf_rem32, %hbf_act;",
                    "cvt.u64.u32 %hbf_rem, %hbf_rem32;",
                    "add.u64 %hbf_stall, %hbf_stall, %hbf_rem;"]
        else:
            out += self.uniform_remaining(need)
            out.append("add.u64 %hbf_need, %hbf_now, %hbf_rem;")
            if how == "spin":
                top = self.label()
                out += [f"{top}:",
                        "mov.u64 %hbf_now, %globaltimer;",
                        "setp.lt.u64 %hbf_pw, %hbf_now, %hbf_need;",
                        f"@%hbf_pw bra {top};"]
            elif how == "sleep":
                top, done = self.label(), self.label()
                out += [f"{top}:",
                        "mov.u64 %hbf_now, %globaltimer;",
                        "setp.lt.u64 %hbf_pw, %hbf_now, %hbf_need;",
                        f"@!%hbf_pw bra {done};",
                        "sub.u64 %hbf_rem, %hbf_need, %hbf_now;",
                        "shr.u64 %hbf_rem, %hbf_rem, 1;",
                        f"min.u64 %hbf_rem, %hbf_rem, {SLEEP_CAP_NS};",
                        "cvt.u32.u64 %hbf_rem32, %hbf_rem;",
                        "nanosleep.u32 %hbf_rem32;",
                        f"bra {top};",
                        f"{done}:"]
            else:
                raise ValueError(how)
        if op.attrs.get("clear"):
            out += [f"mov.u64 {reg(n)}, 0;" for n in op.attrs["on"]]
        return out

    def lower(self, op: ir.Instr) -> list[str]:
        a = op.attrs
        if op.kind == ir.KERNEL_ENTRY:
            out = ["ld.global.u64 %hbf_lo, [__hbf_lo];",
                   "ld.global.u64 %hbf_span, [__hbf_span];",
                   "ld.global.u64 %hbf_state, [__hbf_state];",
                   "ld.global.u64 %hbf_lat, [__hbf_lat];",
                   "ld.global.u32 %hbf_epoch, [__hbf_epoch];",
                   "mov.u64 %hbf_stall, 0;"]
            out += [f"mov.u64 %hbf_g{j}, 0;" for j in range(self.depth + 1)] if self.depth else []
            return out
        if op.kind == ir.TIMER_READ:
            out = [f"mov.u64 {reg(a['dst'])}, %globaltimer;"]
            if self.compute:  # virtual time = real time + stall so far
                out.append(f"add.u64 {reg(a['dst'])}, {reg(a['dst'])}, %hbf_stall;")
            return out
        if op.kind == ir.CLAIM_PAGE:
            return self.claim_wave(op) if a["mode"] == "wave" else self.claim_thread(op)
        if op.kind == ir.ACCOUNT:
            c = reg(a["claimed"])
            out = []
            if a.get("mode", "thread") == "thread":
                out += [f"setp.lt.u32 {c}, {token(a['claimed'])}, %hbf_epoch;",
                        f"@{c} red.global.add.u32 [__hbf_claims], 1;"]
            out += [f"add.u64 %hbf_x64, {reg(a['time'])}, %hbf_lat;",
                    f"selp.b64 {reg(a['dst'])}, %hbf_x64, 0, {c};"]
            return out
        if op.kind == ir.FOLD_GROUP:
            return [f"max.u64 %hbf_g0, %hbf_g0, {reg(a['src'])};"]
        if op.kind == ir.COMMIT_GROUP:
            d = a["depth"]
            out = [f"max.u64 %hbf_g{d}, %hbf_g{d}, %hbf_g{d - 1};"]
            out += [f"mov.b64 %hbf_g{j}, %hbf_g{j - 1};" for j in range(d - 1, 0, -1)]
            out.append("mov.b64 %hbf_g0, 0;")
            return out
        if op.kind in (ir.STALL, ir.WAIT_SLEEP):
            return self.wait(op)
        if op.kind == ir.KERNEL_EXIT:
            # One same-address atomic per thread serializes (measured: stream,
            # 2^24 threads: 10.1 ms vs 45 us native when every thread
            # published; 343 vs 192 us when every lane with a non-zero stall
            # did). Publish the warp's largest stall once, from the lowest lane
            # that exits here, and only when it is non-zero.
            out = ["activemask.b32 %hbf_act;"]
            g = a.get("guard")
            if g:
                if g.startswith("!"):
                    out += [f"not.pred %hbf_gn, {g[1:]};",
                            "vote.sync.ballot.b32 %hbf_m, %hbf_gn, %hbf_act;"]
                else:
                    out.append(f"vote.sync.ballot.b32 %hbf_m, {g}, %hbf_act;")
            else:
                out.append("mov.b32 %hbf_m, %hbf_act;")
            out += ["min.u64 %hbf_w, %hbf_stall, 4294967295;",
                    "cvt.u32.u64 %hbf_rem32, %hbf_w;",
                    "redux.sync.max.u32 %hbf_rem32, %hbf_rem32, %hbf_act;",
                    "brev.b32 %hbf_x, %hbf_m;",
                    "clz.b32 %hbf_ld, %hbf_x;",
                    "mov.u32 %hbf_lane, %laneid;",
                    "setp.eq.u32 %hbf_pw, %hbf_lane, %hbf_ld;",
                    "setp.ne.and.u32 %hbf_pw, %hbf_rem32, 0, %hbf_pw;",
                    "cvt.u64.u32 %hbf_w, %hbf_rem32;",
                    "@%hbf_pw red.global.max.u64 [__hbf_max_stall], %hbf_w;"]
            return out
        raise ValueError(f"no PTX lowering for {op.kind}")

    def decls(self) -> list[str]:
        n = 1 + max([int(m.group(1)) for i in self.k.instrs() if i.kind == ir.ACCOUNT
                     for m in [re.match(r"%hbf\.r(\d+)$", i.attrs["dst"])]] or [-1])
        out = ["\t// HBF-IR instrumentation registers",
               "\t.reg .b64 " + ", ".join(f"%hbf_{s}" for s in SCALARS_64) + ";",
               "\t.reg .b32 " + ", ".join(f"%hbf_{s}" for s in SCALARS_32) + ";",
               "\t.reg .pred " + ", ".join(f"%hbf_{s}" for s in SCALARS_P) + ";"]
        if n:
            out += [f"\t.reg .b64 %hbf_t<{n}>;", f"\t.reg .b64 %hbf_r<{n}>;", f"\t.reg .pred %hbf_c<{n}>;",
                    f"\t.reg .b32 %hbf_o<{n}>;"]
        if self.depth:
            out.append(f"\t.reg .b64 %hbf_g<{self.depth + 1}>;")
        return out


def _emit_kernel(k: ir.Kernel) -> list[str]:
    out = list(k.head) + list(k.decls)
    low = _Lowerer(k) if k.attrs.get("instrumented") else None
    if low:
        out += low.decls()
    for b in k.blocks:
        if b.text is not None:
            out.append(b.text)
        for ins in b.instrs:
            if ins.is_op:
                out += ["\t" + s if not s.endswith(":") else s for s in low.lower(ins)]
            else:
                out.append(ins.text)
    out += k.tail
    return out


def emit_ptx(m: ir.Module) -> str:
    instrumented = any(k.attrs.get("instrumented") for k in m.kernels())
    lines: list[str] = []
    placed = False
    for item in m.items:
        if isinstance(item, str):
            lines.append(item)
            if instrumented and not placed and item.strip().startswith(".address_size"):
                lines += GLOBALS
                placed = True
        else:
            if instrumented and not placed:
                raise ValueError("instrumented PTX module has no .address_size line")
            lines += _emit_kernel(item)
    return "\n".join(lines)
