"""HBF-IR -> AMDGPU LLVM IR (amdgcn-amd-amdhsa).

Opaque instructions are re-emitted unchanged. Instrumentation ops become SSA
instructions plus calls to small alwaysinline helpers appended to the module
(the same shape as bpftime's ROCm path, which links an LLVM IR payload into
the kernel). hbfir.toolchain.amdgpu_compile runs opt -passes=always-inline,
sroa,globaldce, so the helpers are inlined before llc.

Target mapping (PTX -> AMDGPU):
  %globaltimer (ns)          -> llvm.readsteadycounter: s_memrealtime on gfx9,
                                s_sendmsg_rtn_b64 REALTIME on gfx11+/gfx12. It
                                counts at a fixed device-specific rate (query
                                hipDeviceAttributeWallClockRate), so the host
                                writes __hbf_lat in counter ticks, not ns.
  nanosleep.u32 t            -> llvm.amdgcn.s.sleep(i32 imm): a wave-wide sleep
                                of about 64 * imm clocks; immediate only, so
                                the loop sleeps a fixed step and re-checks.
  atom.global.max.u32        -> atomicrmw umax syncscope("agent")
  vote.sync.ballot.b32       -> llvm.amdgcn.ballot.i64 (wave64) / .i32 (wave32)
  shfl.sync.idx.b32          -> llvm.amdgcn.readlane.i32
  %laneid                    -> mbcnt.lo(-1, 0) [+ mbcnt.hi(-1, .) on wave64]
  cp.async groups            -> not lowered (the AMDGPU frontend never emits
                                them; global_load_lds is the analogue)
"""
from __future__ import annotations

import re

from . import ir

GLOBALS = [
    "; HBF-IR instrumentation state, set by the host before each launch",
    "@__hbf_lo = addrspace(1) externally_initialized global i64 0, align 8",
    "@__hbf_span = addrspace(1) externally_initialized global i64 0, align 8",
    "@__hbf_state = addrspace(1) externally_initialized global ptr addrspace(1) null, align 8",
    "@__hbf_lat = addrspace(1) externally_initialized global i64 0, align 8",
    "@__hbf_max_stall = addrspace(1) externally_initialized global i64 0, align 8",
    "@__hbf_epoch = addrspace(1) externally_initialized global i32 0, align 4",
    "@__hbf_claims = addrspace(1) externally_initialized global i32 0, align 4",
]

# Thread-mode claim: returns the token (old page word, or the epoch when the
# address is outside the hull). The token is not read here, so LLVM places
# the s_waitcnt for the atomic's return at the account op, not before the load.
CLAIM_THREAD = """\
define internal i32 @__hbf_claim_thread(i64 %a, i64 %lo, i64 %span, ptr addrspace(1) %st, i32 %ep, i64 %shift) alwaysinline nounwind {
entry:
  %d = sub i64 %a, %lo
  %in = icmp ult i64 %d, %span
  br i1 %in, label %claim, label %out
claim:
  %pg = lshr i64 %d, %shift
  %slot = getelementptr i32, ptr addrspace(1) %st, i64 %pg
  %old = atomicrmw umax ptr addrspace(1) %slot, i32 %ep syncscope("agent") monotonic, align 4
  br label %out
out:
  %r = phi i32 [ %ep, %entry ], [ %old, %claim ]
  ret i32 %r
}"""

ACCOUNT_THREAD = """\
define internal i64 @__hbf_account_thread(i32 %tok, i32 %ep, i64 %t, i64 %lat) alwaysinline nounwind {
entry:
  %first = icmp ult i32 %tok, %ep
  br i1 %first, label %count, label %out
count:
  %n = atomicrmw add ptr addrspace(1) @__hbf_claims, i32 1 syncscope("agent") monotonic, align 4
  br label %out
out:
  %x = add i64 %t, %lat
  %r = select i1 %first, i64 %x, i64 0
  ret i64 %r
}"""

# {W}: wave width in bits (i64 on wave64, i32 on wave32).
CLAIM_WAVE = """\
define internal i1 @__hbf_claim_wave(i64 %a, i64 %lo, i64 %span, ptr addrspace(1) %st, i32 %ep, i64 %shift) convergent alwaysinline nounwind {
entry:
  %d = sub i64 %a, %lo
  %in = icmp ult i64 %d, %span
  %pg64 = lshr i64 %d, %shift
  %pg = trunc i64 %pg64 to i32
  %lanelo = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
{LANE}
  br label %loop
loop:
  %todo = phi i1 [ %in, %entry ], [ %todo.next, %join ]
  %first = phi i1 [ false, %entry ], [ %first.next, %join ]
  %mask = call {W} @llvm.amdgcn.ballot.{W}(i1 %todo)
  %none = icmp eq {W} %mask, 0
  br i1 %none, label %done, label %body
body:
  %ldw = call {W} @llvm.cttz.{W}({W} %mask, i1 true)
{LEADER}
  %lp = call i32 @llvm.amdgcn.readlane.i32(i32 %pg, i32 %ld)
  %same = icmp eq i32 %pg, %lp
  %mine = and i1 %todo, %same
  %isl = icmp eq i32 %lane, %ld
  br i1 %isl, label %lead, label %join
lead:
  %lp64 = zext i32 %lp to i64
  %slot = getelementptr i32, ptr addrspace(1) %st, i64 %lp64
  %old = atomicrmw umax ptr addrspace(1) %slot, i32 %ep syncscope("agent") monotonic, align 4
  %fl = icmp ult i32 %old, %ep
  br i1 %fl, label %count, label %join
count:
  %n = atomicrmw add ptr addrspace(1) @__hbf_claims, i32 1 syncscope("agent") monotonic, align 4
  br label %join
join:
  %f = phi i1 [ false, %body ], [ false, %lead ], [ true, %count ]
  %fi = zext i1 %f to i32
  %fb = call i32 @llvm.amdgcn.readlane.i32(i32 %fi, i32 %ld)
  %fbp = icmp ne i32 %fb, 0
  %first.next = select i1 %mine, i1 %fbp, i1 %first
  %nm = xor i1 %mine, true
  %todo.next = and i1 %todo, %nm
  br label %loop
done:
  ret i1 %first
}"""

WAIT_SPIN = """\
define internal void @__hbf_wait_spin(i64 %need) alwaysinline nounwind {
entry:
  br label %loop
loop:
  %now = call i64 @llvm.readsteadycounter()
  %more = icmp ult i64 %now, %need
  br i1 %more, label %loop, label %done
done:
  ret void
}"""

WAIT_SLEEP = """\
define internal void @__hbf_wait_sleep(i64 %need) alwaysinline nounwind {
entry:
  br label %loop
loop:
  %now = call i64 @llvm.readsteadycounter()
  %more = icmp ult i64 %now, %need
  br i1 %more, label %nap, label %done
nap:
  call void @llvm.amdgcn.s.sleep(i32 2)
  br label %loop
done:
  ret void
}"""

# Wave-uniform computed stall: every lane adds the wave's largest wait (u32
# ticks), as the spin/sleep waits hold the whole wave.
STALL_COMPUTE = """\
define internal i64 @__hbf_stall_compute(i64 %need, i64 %stall) convergent alwaysinline nounwind {
entry:
  %now = call i64 @llvm.readsteadycounter()
  %v = add i64 %now, %stall
  %gt = icmp ugt i64 %need, %v
  %w = sub i64 %need, %v
  %w0 = select i1 %gt, i64 %w, i64 0
  %wc = call i64 @llvm.umin.i64(i64 %w0, i64 4294967295)
  %w32 = trunc i64 %wc to i32
  %wm = call i32 @llvm.amdgcn.wave.reduce.umax.i32(i32 %w32, i32 0)
  %wm64 = zext i32 %wm to i64
  %s = add i64 %stall, %wm64
  ret i64 %s
}"""

EXIT_PUBLISH = """\
define internal void @__hbf_exit_publish(i64 %s) alwaysinline nounwind {
entry:
  %nz = icmp ne i64 %s, 0
  br i1 %nz, label %pub, label %out
pub:
  %old = atomicrmw umax ptr addrspace(1) @__hbf_max_stall, i64 %s syncscope("agent") monotonic, align 8
  br label %out
out:
  ret void
}"""

DECLARES = {
    "llvm.readsteadycounter": "declare i64 @llvm.readsteadycounter()",
    "llvm.amdgcn.s.sleep": "declare void @llvm.amdgcn.s.sleep(i32 immarg)",
    "llvm.umax.i64": "declare i64 @llvm.umax.i64(i64, i64)",
    "llvm.umin.i64": "declare i64 @llvm.umin.i64(i64, i64)",
    "llvm.amdgcn.wave.reduce.umax.i32": "declare i32 @llvm.amdgcn.wave.reduce.umax.i32(i32, i32 immarg)",
    "llvm.amdgcn.ballot.i64": "declare i64 @llvm.amdgcn.ballot.i64(i1)",
    "llvm.amdgcn.ballot.i32": "declare i32 @llvm.amdgcn.ballot.i32(i1)",
    "llvm.cttz.i64": "declare i64 @llvm.cttz.i64(i64, i1 immarg)",
    "llvm.cttz.i32": "declare i32 @llvm.cttz.i32(i32, i1 immarg)",
    "llvm.amdgcn.readlane.i32": "declare i32 @llvm.amdgcn.readlane.i32(i32, i32)",
    "llvm.amdgcn.mbcnt.lo": "declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32)",
    "llvm.amdgcn.mbcnt.hi": "declare i32 @llvm.amdgcn.mbcnt.hi(i32, i32)",
}

SANITIZE = [r"\bmemory\([^)]*\)", r"\bnosync\b", r"\bnofree\b", r"\bwillreturn\b", r"\bmustprogress\b",
            r'"amdgpu-no-[\w-]+"']


def claim_wave_helper(wave: int) -> str:
    if wave == 64:
        w = "i64"
        lane = "  %lane = call i32 @llvm.amdgcn.mbcnt.hi(i32 -1, i32 %lanelo)"
        leader = "  %ld = trunc i64 %ldw to i32"
    elif wave == 32:
        w = "i32"
        lane = "  %lane = add i32 %lanelo, 0"
        leader = "  %ld = add i32 %ldw, 0"
    else:
        raise ValueError(f"wave size {wave}")
    return CLAIM_WAVE.replace("{W}", w).replace("{LANE}", lane).replace("{LEADER}", leader)


class _Lowerer:
    def __init__(self, k: ir.Kernel, wave: int, helpers: dict):
        self.k = k
        self.wave = wave
        self.helpers = helpers
        self.n = 0
        self.compute = k.attrs.get("wait") == "compute"

    def uniq(self, stem: str) -> str:
        self.n += 1
        return f"%hbf.{stem}{self.n}"

    def use(self, name: str, text: str):
        self.helpers.setdefault(name, text)

    def need(self, names):
        for x in names:
            if x.startswith("@g"):
                raise NotImplementedError("async copy groups have no AMDGPU lowering in this PoC")
        if len(names) == 1:
            return [], names[0]
        out, cur = [], names[0]
        for x in names[1:]:
            nxt = self.uniq("need")
            out.append(f"  {nxt} = call i64 @llvm.umax.i64(i64 {cur}, i64 {x})")
            cur = nxt
        return out, cur

    def lower(self, op: ir.Instr) -> list[str]:
        a = op.attrs
        if op.kind == ir.KERNEL_ENTRY:
            out = ["  %hbf.lo = load i64, ptr addrspace(1) @__hbf_lo, align 8",
                   "  %hbf.span = load i64, ptr addrspace(1) @__hbf_span, align 8",
                   "  %hbf.state = load ptr addrspace(1), ptr addrspace(1) @__hbf_state, align 8",
                   "  %hbf.lat = load i64, ptr addrspace(1) @__hbf_lat, align 8",
                   "  %hbf.epoch = load i32, ptr addrspace(1) @__hbf_epoch, align 4"]
            if self.compute:
                out += ["  %hbf.stallp = alloca i64, align 8, addrspace(5)",
                        "  store i64 0, ptr addrspace(5) %hbf.stallp, align 8"]
            return out
        if op.kind == ir.TIMER_READ:
            if not self.compute:
                return [f"  {a['dst']} = call i64 @llvm.readsteadycounter()"]
            raw, s = self.uniq("tr"), self.uniq("ts")
            return [f"  {raw} = call i64 @llvm.readsteadycounter()",
                    f"  {s} = load i64, ptr addrspace(5) %hbf.stallp, align 8",
                    f"  {a['dst']} = add i64 {raw}, {s}"]
        if op.kind == ir.CLAIM_PAGE:
            if a.get("guard"):
                raise NotImplementedError("guarded loads do not occur in LLVM IR")
            addr = self.uniq("a")
            ptype = a.get("ptr_type", "ptr addrspace(1)")
            wave = a["mode"] == "wave"
            fn = "__hbf_claim_wave" if wave else "__hbf_claim_thread"
            self.use(fn, claim_wave_helper(self.wave) if wave else CLAIM_THREAD)
            return [f"  {addr} = ptrtoint {ptype} {a['addr']} to i64",
                    f"  {a['dst']} = call {'i1' if wave else 'i32'} @{fn}(i64 {addr}, i64 %hbf.lo, i64 %hbf.span, "
                    f"ptr addrspace(1) %hbf.state, i32 %hbf.epoch, i64 {a.get('page_shift', 12)})"]
        if op.kind == ir.ACCOUNT:
            if a.get("mode", "thread") == "thread":
                self.use("__hbf_account_thread", ACCOUNT_THREAD)
                return [f"  {a['dst']} = call i64 @__hbf_account_thread(i32 {a['claimed']}, i32 %hbf.epoch, "
                        f"i64 {a['time']}, i64 %hbf.lat)"]
            x = self.uniq("x")
            return [f"  {x} = add i64 {a['time']}, %hbf.lat",
                    f"  {a['dst']} = select i1 {a['claimed']}, i64 {x}, i64 0"]
        if op.kind in (ir.STALL, ir.WAIT_SLEEP):
            out, need = self.need(a["on"])
            how = "sleep" if op.kind == ir.WAIT_SLEEP else a["how"]
            if how == "spin":
                self.use("__hbf_wait_spin", WAIT_SPIN)
                out.append(f"  call void @__hbf_wait_spin(i64 {need})")
            elif how == "sleep":
                self.use("__hbf_wait_sleep", WAIT_SLEEP)
                out.append(f"  call void @__hbf_wait_sleep(i64 {need})")
            else:
                self.use("__hbf_stall_compute", STALL_COMPUTE)
                s0, s1 = self.uniq("so"), self.uniq("sn")
                out += [f"  {s0} = load i64, ptr addrspace(5) %hbf.stallp, align 8",
                        f"  {s1} = call i64 @__hbf_stall_compute(i64 {need}, i64 {s0})",
                        f"  store i64 {s1}, ptr addrspace(5) %hbf.stallp, align 8"]
            return out
        if op.kind == ir.KERNEL_EXIT:
            e = self.uniq("e")
            self.use("__hbf_exit_publish", EXIT_PUBLISH)
            return [f"  {e} = load i64, ptr addrspace(5) %hbf.stallp, align 8",
                    f"  call void @__hbf_exit_publish(i64 {e})"]
        raise NotImplementedError(f"no AMDGPU lowering for {op.kind}")


def _attr_groups(items) -> dict[str, str]:
    out = {}
    for line in items:
        if isinstance(line, str):
            m = re.match(r"^attributes\s+#(\d+)\s*=\s*\{(.*)\}\s*$", line)
            if m:
                out[m.group(1)] = m.group(2)
    return out


def emit_amdgpu(m: ir.Module) -> str:
    wave = m.target.get("wave") or 64
    groups = _attr_groups(m.items)
    next_group = 1 + max([int(g) for g in groups] or [0])
    helpers: dict[str, str] = {}
    extra_attrs: list[str] = []
    lines: list[str] = []
    for item in m.items:
        if isinstance(item, str):
            lines.append(item)
            continue
        k = item
        head = list(k.head)
        low = None
        if k.attrs.get("instrumented"):
            low = _Lowerer(k, wave, helpers)
            g = k.attrs.get("attr_group")
            if g is not None:
                body = groups.get(g, "")
                for pat in SANITIZE:
                    body = re.sub(pat, "", body)
                body = re.sub(r"\s+", " ", body).strip()
                pre, _, post = head[0].rpartition(f"#{g}")
                head[0] = f"{pre}#{next_group}{post}"
                extra_attrs.append(f"attributes #{next_group} = {{ {body} }}")
                next_group += 1
        lines += head
        for b in k.blocks:
            if b.text is not None:
                lines.append(b.text)
            for ins in b.instrs:
                lines += low.lower(ins) if ins.is_op else [ins.text]
        lines += k.tail
    if not helpers and not extra_attrs:
        return "\n".join(lines)
    text_so_far = "\n".join(lines)
    declared = set(re.findall(r"^declare\b[^@]*@([\w.$-]+)\(", text_so_far, re.M))
    body = "\n\n".join(helpers.values())
    needed = [d for name, d in DECLARES.items()
              if name not in declared and re.search(r"@" + re.escape(name) + r"\(", body + text_so_far)]
    trailer = "" if lines and lines[-1] == "" else None
    if trailer is not None:
        lines.pop()
    lines += ["", "; ---- HBF-IR instrumentation (hbfir.amdgpu_backend) ----", *GLOBALS, "",
              body, "", *needed, *extra_attrs]
    if trailer is not None:
        lines.append("")
    return "\n".join(lines)
