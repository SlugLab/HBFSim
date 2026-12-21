"""PTX -> HBF-IR.

Handles what nvcc emits for straight-line code and simple loops: .entry
kernels, labels, guarded instructions, ld.global / generic ld, cp.async with
commit_group / wait_group / wait_all, stores, and everything else as opaque
"other" text. Device functions (.func) and module-level text are kept as raw
lines and are not instrumented.
"""
from __future__ import annotations

import re

from . import ir

ENTRY_RE = re.compile(r"^\s*(?:\.(?:visible|weak|extern)\s+)*\.entry\s+([A-Za-z_$][\w$]*)")
LABEL_RE = re.compile(r"^\s*([A-Za-z_$][\w$]*)\s*:\s*(?://.*)?$")
REG_RE = re.compile(r"%[A-Za-z_$][\w$]*")
GUARD_RE = re.compile(r"^@(!?)(%[\w$]+)\s+")
DECL_RE = re.compile(r"^\s*\.(reg|shared|local)\b")
TARGET_RE = re.compile(r"^\s*\.target\s+([\w,\s]+)")

TYPE_BYTES = {
    "b8": 1, "u8": 1, "s8": 1,
    "b16": 2, "u16": 2, "s16": 2, "f16": 2, "bf16": 2,
    "b32": 4, "u32": 4, "s32": 4, "f32": 4, "f16x2": 4, "bf16x2": 4,
    "b64": 8, "u64": 8, "s64": 8, "f64": 8,
    "b128": 16,
}
SPACES = ("global", "shared", "local", "param", "const", "tex")
NO_DEST = {"st", "stu", "bra", "brx", "ret", "exit", "bar", "barrier", "membar", "fence", "red", "cp",
           "prefetch", "prefetchu", "trap", "brkpt", "nanosleep", "pmevent", "call", "stmatrix",
           "griddepcontrol", "discard", "applypriority"}
BOUNDARY = {"bra", "brx", "ret", "exit", "bar", "barrier", "call", "membar", "fence", "trap", "mbarrier"}


def split_operands(s: str) -> list[str]:
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "[{(":
            depth += 1
        elif ch in "]})":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def _space(parts: list[str]) -> str | None:
    for p in parts[1:]:
        base = p.split("::")[0]
        if base in SPACES:
            return base
    return None


def _bytes(parts: list[str]) -> int:
    vec = 1
    size = 0
    for p in parts[1:]:
        if p in ("v2", "v4", "v8"):
            vec = int(p[1:])
        elif p in TYPE_BYTES:
            size = TYPE_BYTES[p]
    return vec * size


def classify(text: str) -> ir.Instr:
    """Classify one PTX body line (instruction, directive, comment or brace)."""
    code = text.split("//", 1)[0].strip()
    if not code:
        return ir.Instr(ir.OTHER, text, {"defs": [], "uses": []})
    if code in ("{", "}"):
        return ir.Instr(ir.OTHER, text, {"defs": [], "uses": [], "boundary": True})
    if code.startswith("."):
        return ir.Instr(ir.OTHER, text, {"defs": [], "uses": []})
    guard = None
    gm = GUARD_RE.match(code)
    if gm:
        guard = ("!" if gm.group(1) else "") + gm.group(2)
        code = code[gm.end():]
    code = code.rstrip(";").strip()
    opcode, _, rest = code.partition(" ")
    parts = opcode.split(".")
    ops = split_operands(rest.strip())
    guard_regs = [guard.lstrip("!")] if guard else []
    base = parts[0]

    def regs(xs):
        r = []
        for x in xs:
            r += REG_RE.findall(x)
        return r

    attrs: dict = {}
    if base in NO_DEST:
        defs, uses = [], regs(ops) + guard_regs
    else:
        defs, uses = regs(ops[:1]), regs(ops[1:]) + guard_regs
    attrs["defs"], attrs["uses"] = defs, uses
    if guard:
        attrs["guard"] = guard

    if base in ("ld", "ldu"):
        sp = _space(parts)
        if sp in (None, "global"):
            attrs.update(addr=ops[1], bytes=_bytes(parts), space=sp or "generic")
            return ir.Instr(ir.LOAD, text, attrs)
        return ir.Instr(ir.OTHER, text, attrs)
    if base in ("st", "stu") and _space(parts) in (None, "global"):
        return ir.Instr(ir.STORE, text, attrs)
    if base == "cp" and len(parts) > 1 and parts[1] == "async":
        sub = parts[2] if len(parts) > 2 else ""
        if sub == "commit_group":
            return ir.Instr(ir.ASYNC_COMMIT, text, attrs)
        if sub == "wait_group":
            attrs["n"] = int(ops[0])
            return ir.Instr(ir.ASYNC_WAIT, text, attrs)
        if sub == "wait_all":
            attrs.update(n=0, all=True)
            return ir.Instr(ir.ASYNC_WAIT, text, attrs)
        if sub in ("ca", "cg"):
            attrs.update(addr=ops[1], bytes=int(ops[2], 0), space="global")
            return ir.Instr(ir.ASYNC_COPY, text, attrs)
        attrs["reason"] = "cp.async." + sub + " (bulk / mbarrier-completed async copy)"
        return ir.Instr(ir.UNSUPPORTED, text, attrs)
    if base == "cp" and len(parts) > 1 and parts[1] == "reduce":
        attrs["reason"] = "cp.reduce.async"
        return ir.Instr(ir.UNSUPPORTED, text, attrs)
    if base in ("tex", "tld4", "suld"):
        attrs["reason"] = base + " (texture / surface read)"
        return ir.Instr(ir.UNSUPPORTED, text, attrs)
    if base in BOUNDARY:
        attrs["boundary"] = True
    if base in ("ret", "exit"):
        attrs["exit"] = True
    if base in ("atom", "red"):
        attrs["rmw"] = True  # not instrumented in the PoC
    return ir.Instr(ir.OTHER, text, attrs)


def _parse_kernel(name: str, lines: list[str], i: int) -> tuple[ir.Kernel, int]:
    k = ir.Kernel(name=name)
    # Signature up to and including the opening brace line.
    while True:
        k.head.append(lines[i])
        if lines[i].strip() == "{":
            i += 1
            break
        i += 1
    # Declarations: .reg/.shared/.local lines, comments and blanks before the
    # first instruction or label.
    while i < len(lines):
        s = lines[i].strip()
        if DECL_RE.match(lines[i]) or s == "" or s.startswith("//"):
            k.decls.append(lines[i])
            i += 1
            continue
        break
    block = ir.Block(None, None)
    k.blocks.append(block)
    depth = 0
    while i < len(lines):
        line = lines[i]
        s = line.split("//", 1)[0].strip()
        if s == "}" and depth == 0:
            k.tail.append(line)
            return k, i + 1
        if s == "{":
            depth += 1
        elif s == "}":
            depth -= 1
        lm = LABEL_RE.match(line)
        if lm:
            block = ir.Block(lm.group(1), line)
            k.blocks.append(block)
        else:
            block.instrs.append(classify(line))
        i += 1
    raise ValueError(f"unterminated kernel {name}")


def parse_ptx(text: str) -> ir.Module:
    lines = text.split("\n")
    arch = None
    m = ir.Module(target={})
    i = 0
    while i < len(lines):
        line = lines[i]
        tm = TARGET_RE.match(line)
        if tm and arch is None:
            arch = tm.group(1).split(",")[0].strip()
        em = ENTRY_RE.match(line)
        if em and not line.rstrip().endswith(";"):
            k, i = _parse_kernel(em.group(1), lines, i)
            m.items.append(k)
            continue
        m.items.append(line)
        i += 1
    m.target = {"isa": "ptx", "arch": arch, "wave": 32}
    return m
