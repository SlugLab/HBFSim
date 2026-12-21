"""HBF-IR data model and its line-oriented text format.

HBF-IR does not model a whole ISA. A frontend keeps every target instruction
as opaque text and attaches only the facts the HBFSim instrumentation needs:

  source instruction kinds (what the frontend recognised)
    global_load   addr, bytes, space ("global" | "generic"), defs, uses, guard
    async_copy    addr (global source), bytes; joins the open async group
    async_commit  closes the open async group
    async_wait    n: wait until at most n committed groups are in flight
                  (all=True: commit the open group first, then n = 0)
    store         a global store (not instrumented in this PoC)
    other         anything else; boundary=True for branches, returns,
                  barriers, calls, fences and labels-adjacent scope braces
    unsupported   an instruction the pass must refuse (TMA bulk copies,
                  mbarrier-completed copies, async reductions)

  every source instruction carries defs/uses: the register (or SSA value)
  names it writes and reads. "use(value)" in the PoC plan is this list.

  instrumentation ops (inserted by hbfir.instrument, lowered by a backend)
    kernel_entry  load the instrumentation state once per thread
    timer_read    dst <- constant-rate device clock (compute mode: + stall)
    claim_page    dst <- claim token: "this access may be the first touch of
                  its page in this launch" (addr, guard, mode = thread | wave,
                  page_shift). thread: the old page word of one atomic max;
                  wave: the claimed flag (one atomic per page per wave)
    account       dst <- claimed ? time + L : 0, the modeled ready time of
                  one load; counts the claim (mode says how to read the token)
    fold_group    open async group need <- max(need, src)
    commit_group  shift the async group needs (depth slots)
    stall         how = spin: busy-wait on the clock until max(on) is reached
                  how = compute: add max(on) - now to a per-thread stall
                  counter, no wait (HBFSim's computed-stall variant)
    wait_sleep    sleep in bounded steps until max(on) is reached
    kernel_exit   compute mode: publish the thread's stall (atomic max)

  value names used by instrumentation ops: %hbf.t<k> (issue time of access
  k), %hbf.c<k> (claimed predicate), %hbf.r<k> (ready time); async group
  slots are "@g<i>" (g0 is the open group, g1 the newest committed one).

Text format (one record per line, JSON attributes, opaque text after " | "):

  hbfir 1 {"isa": "ptx", "arch": "sm_120", "wave": 32}
  raw | <module-level line>
  kernel {"name": ..., <kernel attrs>}
    head | <signature line>
    decl | <declaration line>
    block {"label": "$L__BB0_3", "text": "$L__BB0_3:"}
      <kind> {<attrs>} | <target text>
    tail | }
  endkernel
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

# Source instruction kinds.
LOAD = "global_load"
ASYNC_COPY = "async_copy"
ASYNC_COMMIT = "async_commit"
ASYNC_WAIT = "async_wait"
STORE = "store"
OTHER = "other"
UNSUPPORTED = "unsupported"
SOURCE_KINDS = (LOAD, ASYNC_COPY, ASYNC_COMMIT, ASYNC_WAIT, STORE, OTHER, UNSUPPORTED)

# Instrumentation ops.
KERNEL_ENTRY = "kernel_entry"
TIMER_READ = "timer_read"
CLAIM_PAGE = "claim_page"
ACCOUNT = "account"
FOLD_GROUP = "fold_group"
COMMIT_GROUP = "commit_group"
STALL = "stall"
WAIT_SLEEP = "wait_sleep"
KERNEL_EXIT = "kernel_exit"
INSTR_OPS = (KERNEL_ENTRY, TIMER_READ, CLAIM_PAGE, ACCOUNT, FOLD_GROUP, COMMIT_GROUP,
             STALL, WAIT_SLEEP, KERNEL_EXIT)

ALL_KINDS = SOURCE_KINDS + INSTR_OPS


@dataclass
class Instr:
    kind: str
    text: str = ""  # opaque target text; "" for instrumentation ops
    attrs: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in ALL_KINDS:
            raise ValueError(f"unknown HBF-IR kind {self.kind!r}")

    @property
    def is_op(self) -> bool:
        return self.kind in INSTR_OPS

    def mentions(self) -> set[str]:
        return set(self.attrs.get("defs", ())) | set(self.attrs.get("uses", ()))


@dataclass
class Block:
    label: str | None
    text: str | None  # the original label line (None for the entry block)
    instrs: list[Instr] = field(default_factory=list)


@dataclass
class Kernel:
    name: str
    head: list[str] = field(default_factory=list)
    decls: list[str] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)
    tail: list[str] = field(default_factory=list)
    attrs: dict = field(default_factory=dict)

    def instrs(self):
        for b in self.blocks:
            yield from b.instrs


@dataclass
class Module:
    target: dict
    items: list = field(default_factory=list)  # str (opaque line) | Kernel, in source order

    def kernels(self) -> list[Kernel]:
        return [i for i in self.items if isinstance(i, Kernel)]


# ---------------------------------------------------------------- text format

def _dump(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(", ", ": "))


def _line(tag: str, text: str) -> str:
    return f"{tag} |" + (f" {text}" if text else "")


def to_text(m: Module) -> str:
    out = [f"hbfir 1 {_dump(m.target)}"]
    for item in m.items:
        if isinstance(item, str):
            out.append(_line("raw", item))
            continue
        k = item
        out.append(f"kernel {_dump(dict(k.attrs, name=k.name))}")
        out += ["  " + _line("head", h) for h in k.head]
        out += ["  " + _line("decl", d) for d in k.decls]
        for b in k.blocks:
            out.append(f"  block {_dump({'label': b.label, 'text': b.text})}")
            for ins in b.instrs:
                out.append(f"    {ins.kind} {_dump(ins.attrs)}" + (f" | {ins.text}" if ins.text else ""))
        out += ["  " + _line("tail", t) for t in k.tail]
        out.append("endkernel")
    return "\n".join(out) + "\n"


def _payload(rest: str) -> str:
    # rest starts right after "<tag> |"
    return rest[1:] if rest.startswith(" ") else rest


def from_text(text: str) -> Module:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines or not lines[0].startswith("hbfir 1 "):
        raise ValueError("not an HBF-IR v1 text")
    dec = json.JSONDecoder()
    m = Module(target=json.loads(lines[0][len("hbfir 1 "):]))
    k: Kernel | None = None
    for raw in lines[1:]:
        s = raw.lstrip(" ")
        tag, _, rest = s.partition(" ")
        if tag in ("raw", "head", "decl", "tail") and s.startswith(tag + " |"):
            payload = _payload(s[len(tag) + 2:])
            if tag == "raw":
                m.items.append(payload)
            else:
                getattr(k, {"head": "head", "decl": "decls", "tail": "tail"}[tag]).append(payload)
        elif tag == "kernel":
            attrs = json.loads(rest)
            k = Kernel(name=attrs.pop("name"), attrs=attrs)
        elif tag == "endkernel":
            m.items.append(k)
            k = None
        elif tag == "block":
            a = json.loads(rest)
            k.blocks.append(Block(a["label"], a["text"]))
        elif tag in ALL_KINDS:
            attrs, end = dec.raw_decode(rest)
            tail = rest[end:]
            txt = tail[3:] if tail.startswith(" | ") else ""
            k.blocks[-1].instrs.append(Instr(tag, txt, attrs))
        else:
            raise ValueError(f"bad HBF-IR line: {raw!r}")
    return m
