"""AMDGPU LLVM IR (amdgcn-amd-amdhsa) -> HBF-IR.

Accepts the textual LLVM IR clang emits for small HIP kernels: one-line
"define ... amdgpu_kernel ... {" headers, numbered or named blocks, and
loads/stores through ptr / ptr addrspace(1). Everything else is opaque.
Non-kernel functions and module-level text are kept as raw lines.

The wave size is read from the kernel's target-features
(+wavefrontsize64 / +wavefrontsize32): gfx9 CDNA parts are wave64, gfx10+
RDNA parts default to wave32.
"""
from __future__ import annotations

import re

from . import ir

DEFINE_RE = re.compile(r"^define\b.*\bamdgpu_kernel\b.*?@([\w.$-]+)\(.*\{\s*$")
LABEL_RE = re.compile(r"^([\w.$-]+):(\s*;.*)?$")
VAL_RE = re.compile(r"%[-\w$.]+")
LOAD_RE = re.compile(
    r"^\s*(%[-\w$.]+)\s*=\s*load\s+(?:atomic\s+)?(?:volatile\s+)?(.+?),\s*ptr(?:\s+addrspace\((\d+)\))?\s+(%[-\w$.]+|@[-\w$.]+)")
STORE_RE = re.compile(r"^\s*store\s+(?:atomic\s+)?(?:volatile\s+)?.+?,\s*ptr(?:\s+addrspace\((\d+)\))?\s+")
TERM_RE = re.compile(r"^\s*(br|ret|switch|unreachable|indirectbr|resume|callbr)\b")
ATTR_REF_RE = re.compile(r"#(\d+)")
CPU_RE = re.compile(r'"target-cpu"="([\w]+)"')

SCALAR_BYTES = {"i1": 1, "i8": 1, "i16": 2, "i32": 4, "i64": 8, "i128": 16,
                "half": 2, "bfloat": 2, "float": 4, "double": 8, "ptr": 8}


def type_bytes(t: str) -> int:
    t = t.strip()
    vm = re.match(r"<\s*(\d+)\s*x\s*(.+?)\s*>$", t)
    if vm:
        return int(vm.group(1)) * type_bytes(vm.group(2))
    if t.startswith("ptr addrspace("):
        n = int(re.search(r"\d+", t).group())
        return 4 if n in (2, 3, 5, 6) else 8
    return SCALAR_BYTES.get(t, 0)


def _strip_comment(line: str) -> str:
    # LLVM line comments start with ';' outside strings; clang output has no
    # ';' inside the instruction text of the kernels we accept.
    return line.split(";", 1)[0]


def classify(line: str) -> ir.Instr:
    code = _strip_comment(line)
    s = code.strip()
    if not s:
        return ir.Instr(ir.OTHER, line, {"defs": [], "uses": []})
    defs = []
    rhs = s
    dm = re.match(r"^(%[-\w$.]+)\s*=\s*(.*)$", s)
    if dm:
        defs = [dm.group(1)]
        rhs = dm.group(2)
    uses = [v for v in VAL_RE.findall(rhs)]
    attrs: dict = {"defs": defs, "uses": uses}
    lm = LOAD_RE.match(code)
    if lm:
        space = {None: "generic", "0": "generic", "1": "global"}.get(lm.group(3))
        if space:
            attrs.update(addr=lm.group(4), bytes=type_bytes(lm.group(2)), space=space,
                         ptr_type="ptr" if lm.group(3) in (None, "0") else f"ptr addrspace({lm.group(3)})")
            return ir.Instr(ir.LOAD, line, attrs)
        return ir.Instr(ir.OTHER, line, attrs)
    sm = STORE_RE.match(code)
    if sm and sm.group(1) in (None, "0", "1"):
        return ir.Instr(ir.STORE, line, attrs)
    if rhs.startswith("phi "):
        attrs["phi"] = True
    if TERM_RE.match(code) or "@llvm.amdgcn.s.barrier" in code or s.startswith("fence "):
        attrs["boundary"] = True
    if s == "ret" or s.startswith("ret "):
        attrs["exit"] = True
    return ir.Instr(ir.OTHER, line, attrs)


def _attr_groups(lines: list[str]) -> dict[str, str]:
    groups = {}
    for line in lines:
        m = re.match(r"^attributes\s+#(\d+)\s*=\s*\{(.*)\}\s*$", line)
        if m:
            groups[m.group(1)] = m.group(2)
    return groups


def parse_amdgpu(text: str) -> ir.Module:
    lines = text.split("\n")
    groups = _attr_groups(lines)
    m = ir.Module(target={})
    arch = wave = None
    i = 0
    while i < len(lines):
        line = lines[i]
        dm = DEFINE_RE.match(line)
        if not dm:
            m.items.append(line)
            i += 1
            continue
        k = ir.Kernel(name=dm.group(1), head=[line])
        ref = ATTR_REF_RE.findall(line.split(")", 1)[-1])
        if ref:
            k.attrs["attr_group"] = ref[-1]
            body = groups.get(ref[-1], "")
            cm = CPU_RE.search(body)
            if cm:
                arch = arch or cm.group(1)
            if "+wavefrontsize64" in body:
                wave = wave or 64
            elif "+wavefrontsize32" in body:
                wave = wave or 32
        block = ir.Block(None, None)
        k.blocks.append(block)
        i += 1
        while lines[i].strip() != "}":
            lm = LABEL_RE.match(lines[i])
            if lm:
                block = ir.Block(lm.group(1), lines[i])
                k.blocks.append(block)
            else:
                block.instrs.append(classify(lines[i]))
            i += 1
        k.tail.append(lines[i])
        m.items.append(k)
        i += 1
    if wave is None and arch:
        wave = 64 if arch.startswith("gfx9") else 32
    m.target = {"isa": "amdgpu", "arch": arch, "wave": wave}
    return m
