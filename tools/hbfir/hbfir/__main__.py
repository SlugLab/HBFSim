"""Command line: python3 -m hbfir {ir,instrument} ...

  python3 -m hbfir ir toy.ptx                      # print HBF-IR text
  python3 -m hbfir instrument toy.ptx -o out.ptx --claim wave --wait sleep
  python3 -m hbfir instrument toy.gfx942.ll -o out.ll   # AMDGPU LLVM IR
"""
import argparse
import pathlib
import sys

from . import ir
from .amdgpu_backend import emit_amdgpu
from .amdgpu_frontend import parse_amdgpu
from .instrument import CLAIM_MODES, WAIT_MODES, Options, instrument
from .ptx_backend import emit_ptx
from .ptx_frontend import parse_ptx


def load(path: pathlib.Path) -> ir.Module:
    text = path.read_text()
    if path.suffix == ".ptx":
        return parse_ptx(text)
    if path.suffix == ".ll":
        return parse_amdgpu(text)
    if path.suffix == ".hbfir":
        return ir.from_text(text)
    raise SystemExit(f"unknown input kind {path.suffix} (want .ptx, .ll or .hbfir)")


def emit(m: ir.Module) -> str:
    return emit_ptx(m) if m.target["isa"] == "ptx" else emit_amdgpu(m)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hbfir")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ir = sub.add_parser("ir", help="print the HBF-IR of a PTX / AMDGPU LLVM IR file")
    p_ir.add_argument("input", type=pathlib.Path)
    p_ir.add_argument("--instrumented", action="store_true")
    p_in = sub.add_parser("instrument", help="instrument and re-emit for the same target")
    p_in.add_argument("input", type=pathlib.Path)
    p_in.add_argument("-o", "--output", type=pathlib.Path, required=True)
    for p in (p_ir, p_in):
        p.add_argument("--claim", choices=CLAIM_MODES, default="thread")
        p.add_argument("--wait", choices=WAIT_MODES, default="spin")
        p.add_argument("--page-shift", type=int, default=12)
    a = ap.parse_args(argv)
    m = load(a.input)
    opts = Options(claim=a.claim, wait=a.wait, page_shift=a.page_shift)
    if a.cmd == "ir":
        if a.instrumented:
            m, _ = instrument(m, opts)
        sys.stdout.write(ir.to_text(m))
        return 0
    out, rep = instrument(m, opts)
    a.output.write_text(emit(out))
    print(f"loads={rep.loads} async_copies={rep.async_copies} stalls={rep.stalls} "
          f"rmw_not_instrumented={rep.rmw_not_instrumented}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
