"""HBF-IR data model, text format and frontends (round trips, classification)."""
from hbfir import ir
from hbfir.amdgpu_backend import emit_amdgpu
from hbfir.amdgpu_frontend import parse_amdgpu
from hbfir.ptx_backend import emit_ptx
from hbfir.ptx_frontend import parse_ptx


def _handbuilt():
    k = ir.Kernel(
        name="k",
        head=[".visible .entry k(", "\t.param .u64 k_param_0", ")", "{"],
        decls=["\t.reg .b64 %rd<4>;"],
        blocks=[
            ir.Block(None, None, [
                ir.Instr(ir.OTHER, "\tld.param.u64 %rd1, [k_param_0];", {"defs": ["%rd1"], "uses": []}),
                ir.Instr(ir.LOAD, "\tld.global.u64 %rd2, [%rd1+8];",
                         {"defs": ["%rd2"], "uses": ["%rd1"], "addr": "[%rd1+8]", "bytes": 8, "space": "global"}),
                ir.Instr(ir.STALL, "", {"on": ["%hbf.r0"], "how": "spin"}),
            ]),
            ir.Block("$L1", "$L1: // with | a bar", [
                ir.Instr(ir.OTHER, "\tret;", {"defs": [], "uses": [], "boundary": True}),
            ]),
        ],
        tail=["}"],
        attrs={"note": "x | y"},
    )
    return ir.Module(target={"isa": "ptx", "arch": "sm_120", "wave": 32},
                     items=[".version 9.0", "", k, "// end"])


def test_text_round_trip_handbuilt():
    m = _handbuilt()
    text = ir.to_text(m)
    assert text.startswith("hbfir 1 ")
    assert ir.from_text(text) == m


def test_ptx_round_trip_is_byte_identical(toy_ptx):
    m = parse_ptx(toy_ptx)
    assert emit_ptx(m) == toy_ptx


def test_ptx_ir_text_round_trip(toy_ptx):
    m = parse_ptx(toy_ptx)
    assert ir.from_text(ir.to_text(m)) == m


def _count(kernel, kind, **attrs):
    n = 0
    for ins in kernel.instrs():
        if ins.kind == kind and all(ins.attrs.get(a) == v for a, v in attrs.items()):
            n += 1
    return n


def test_ptx_frontend_classifies_toy(toy_ptx):
    m = parse_ptx(toy_ptx)
    ks = {k.name: k for k in m.kernels()}
    assert set(ks) == {"hbf_chain", "hbf_stream", "hbf_mlp4", "hbf_cpasync_chain", "hbf_cpasync_pipe"}
    assert m.target == {"isa": "ptx", "arch": "sm_120", "wave": 32}
    # nvcc unrolls the chain loop 16 + 8 + 4 + 1.
    assert _count(ks["hbf_chain"], ir.LOAD) == 29
    assert _count(ks["hbf_stream"], ir.LOAD) == 1
    assert _count(ks["hbf_mlp4"], ir.LOAD) == 4
    assert _count(ks["hbf_cpasync_chain"], ir.ASYNC_COPY) == 29
    assert _count(ks["hbf_cpasync_chain"], ir.ASYNC_COMMIT) == 29
    assert _count(ks["hbf_cpasync_chain"], ir.ASYNC_WAIT, n=0) == 29
    assert _count(ks["hbf_cpasync_pipe"], ir.ASYNC_COPY) == 6
    assert _count(ks["hbf_cpasync_pipe"], ir.ASYNC_WAIT, n=1) == 5
    # ld.param / ld.shared are not global loads.
    assert _count(ks["hbf_cpasync_chain"], ir.LOAD) == 0
    (ld,) = [i for i in ks["hbf_stream"].instrs() if i.kind == ir.LOAD]
    assert ld.attrs["addr"] == "[%rd6]"
    assert ld.attrs["bytes"] == 4
    assert ld.attrs["space"] == "global"
    assert ld.attrs["defs"] == ["%f1"]
    cp = next(i for i in ks["hbf_cpasync_chain"].instrs() if i.kind == ir.ASYNC_COPY)
    assert cp.attrs["addr"] == "[%rd3]" and cp.attrs["bytes"] == 4


def test_ptx_frontend_flags_unsupported():
    src = "\n".join([
        ".version 9.0", ".target sm_120", ".address_size 64", "",
        ".visible .entry k(", "\t.param .u64 k_param_0", ")", "{",
        "\t.reg .b64 %rd<4>;", "\t.reg .b32 %r<4>;",
        "\tcp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1], 16, [%r2];",
        "\tret;", "}", ""])
    m = parse_ptx(src)
    (k,) = m.kernels()
    assert _count(k, ir.UNSUPPORTED) == 1


def test_amdgpu_round_trip_is_byte_identical(toy_ll_gfx942):
    m = parse_amdgpu(toy_ll_gfx942)
    assert emit_amdgpu(m) == toy_ll_gfx942
    assert ir.from_text(ir.to_text(m)) == m


def test_amdgpu_frontend_classifies_toy(toy_ll_gfx942, toy_ll_gfx1201):
    m = parse_amdgpu(toy_ll_gfx942)
    assert m.target == {"isa": "amdgpu", "arch": "gfx942", "wave": 64}
    ks = {k.name: k for k in m.kernels()}
    assert set(ks) == {"hbf_chain", "hbf_stream", "hbf_mlp4"}
    assert _count(ks["hbf_chain"], ir.LOAD) == 1
    assert _count(ks["hbf_stream"], ir.LOAD) == 1
    assert _count(ks["hbf_mlp4"], ir.LOAD) == 4
    # The implicit-argument load from addrspace(4) is not a global load.
    ld = next(i for i in ks["hbf_stream"].instrs() if i.kind == ir.LOAD)
    assert ld.attrs["space"] == "global" and ld.attrs["bytes"] == 4
    assert parse_amdgpu(toy_ll_gfx1201).target == {"isa": "amdgpu", "arch": "gfx1201", "wave": 32}
