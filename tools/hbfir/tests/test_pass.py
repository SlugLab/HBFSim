"""The target-neutral instrumentation pass: which ops it inserts, and where."""
import pytest

from hbfir import ir
from hbfir.instrument import Options, UnsupportedInstruction, instrument
from hbfir.ptx_frontend import parse_ptx

HEAD = [".version 9.0", ".target sm_120", ".address_size 64", "",
        ".visible .entry k(", "\t.param .u64 k_param_0", ")", "{",
        "\t.reg .pred %p<4>;", "\t.reg .b32 %r<16>;", "\t.reg .b64 %rd<16>;", ""]


def ptx(*body):
    return "\n".join(HEAD + ["\t" + b if not b.endswith(":") else b for b in body] + ["}", ""])


def kinds(block):
    return [i.kind for i in block.instrs]


def only_kernel(m):
    (k,) = m.kernels()
    return k


def test_load_gets_claim_before_and_stall_at_first_use_eager():
    m = parse_ptx(ptx(
        "ld.param.u64 %rd1, [k_param_0];",
        "ld.global.u32 %r1, [%rd1];",
        "ld.global.u32 %r2, [%rd1+4096];",
        "add.s32 %r3, %r1, 1;",
        "add.s32 %r4, %r3, %r2;",
        "st.global.u32 [%rd1], %r4;",
        "ret;"))
    out, rep = instrument(m, Options(claim="thread", wait="spin", account="eager"))
    k = only_kernel(out)
    (b,) = k.blocks
    assert kinds(b) == [
        ir.KERNEL_ENTRY,
        ir.OTHER,                                       # ld.param
        ir.TIMER_READ, ir.CLAIM_PAGE, ir.ACCOUNT, ir.LOAD,  # load 0
        ir.TIMER_READ, ir.CLAIM_PAGE, ir.ACCOUNT, ir.LOAD,  # load 1
        ir.STALL, ir.OTHER,                             # first use of %r1
        ir.STALL, ir.OTHER,                             # first use of %r2
        ir.STORE, ir.OTHER]                             # nothing pending at ret
    stalls = [i for i in b.instrs if i.kind == ir.STALL]
    assert stalls[0].attrs["on"] == ["%hbf.r0"] and stalls[0].attrs["how"] == "spin"
    assert stalls[1].attrs["on"] == ["%hbf.r1"]
    claim = next(i for i in b.instrs if i.kind == ir.CLAIM_PAGE)
    assert claim.attrs["addr"] == "[%rd1]" and claim.attrs["mode"] == "thread"
    assert claim.attrs["page_shift"] == 12
    acc = next(i for i in b.instrs if i.kind == ir.ACCOUNT)
    assert acc.attrs == {"dst": "%hbf.r0", "time": "%hbf.t0", "claimed": "%hbf.c0", "load": 0, "mode": "thread"}
    assert rep.loads == 2 and rep.stalls == 2
    # The input module is not modified.
    assert ir.ACCOUNT not in [i.kind for i in only_kernel(m).instrs()]


def test_lazy_account_moves_to_the_consumer():
    # Default placement: the claim's atomic result is first needed at the
    # consumer, so the claim does not wait for the atomic before the load
    # issues (on AMDGPU a returning atomic is retired by an in-order vmcnt
    # wait that would also wait for every earlier load).
    m = parse_ptx(ptx(
        "ld.param.u64 %rd1, [k_param_0];",
        "ld.global.u32 %r1, [%rd1];",
        "ld.global.u32 %r2, [%rd1+4096];",
        "add.s32 %r3, %r1, %r2;",
        "ret;"))
    out, _ = instrument(m, Options())
    (b,) = only_kernel(out).blocks
    assert kinds(b) == [
        ir.KERNEL_ENTRY, ir.OTHER,
        ir.TIMER_READ, ir.CLAIM_PAGE, ir.LOAD,
        ir.TIMER_READ, ir.CLAIM_PAGE, ir.LOAD,
        ir.ACCOUNT, ir.ACCOUNT, ir.STALL, ir.OTHER,
        ir.OTHER]
    assert [i.attrs["load"] for i in b.instrs if i.kind == ir.ACCOUNT] == [0, 1]


def test_unused_load_waits_before_branch_and_guard_is_kept():
    m = parse_ptx(ptx(
        "ld.param.u64 %rd1, [k_param_0];",
        "setp.eq.u32 %p1, %r9, 0;",
        "@%p1 ld.global.u32 %r1, [%rd1];",
        "@%p1 bra $L__BB0_2;",
        "add.s32 %r5, %r1, 1;",
        "$L__BB0_2:",
        "ret;"))
    out, _ = instrument(m, Options())
    b0 = only_kernel(out).blocks[0]
    ks = kinds(b0)
    i_bra = max(i for i, ins in enumerate(b0.instrs) if ins.text.strip().startswith("@%p1 bra"))
    assert ks[i_bra - 1] == ir.STALL
    claim = next(i for i in b0.instrs if i.kind == ir.CLAIM_PAGE)
    assert claim.attrs["guard"] == "%p1"


def test_cp_async_groups():
    m = parse_ptx(ptx(
        "ld.param.u64 %rd1, [k_param_0];",
        "cp.async.ca.shared.global [%r1], [%rd1], 4, 4;",
        "cp.async.commit_group;",
        "cp.async.ca.shared.global [%r2], [%rd2], 4, 4;",
        "cp.async.commit_group;",
        "cp.async.wait_group 1;",
        "ld.shared.u32 %r3, [%r1];",
        "cp.async.wait_all;",
        "ret;"))
    out, rep = instrument(m, Options())
    k = only_kernel(out)
    (b,) = k.blocks
    assert k.attrs["async_depth"] == 2
    assert kinds(b) == [
        ir.KERNEL_ENTRY, ir.OTHER,
        ir.TIMER_READ, ir.CLAIM_PAGE, ir.ACCOUNT, ir.FOLD_GROUP, ir.ASYNC_COPY,
        ir.ASYNC_COMMIT, ir.COMMIT_GROUP,
        ir.TIMER_READ, ir.CLAIM_PAGE, ir.ACCOUNT, ir.FOLD_GROUP, ir.ASYNC_COPY,
        ir.ASYNC_COMMIT, ir.COMMIT_GROUP,
        ir.STALL, ir.ASYNC_WAIT,             # wait_group 1: everything but the newest group
        ir.OTHER,
        ir.COMMIT_GROUP, ir.STALL, ir.ASYNC_WAIT,  # wait_all commits the open group first
        ir.OTHER]
    st = [i for i in b.instrs if i.kind == ir.STALL]
    assert st[0].attrs["on"] == ["@g2"] and st[0].attrs["clear"] is True
    assert st[1].attrs["on"] == ["@g1", "@g2"]
    assert rep.async_copies == 2


@pytest.mark.parametrize("wait,kind", [("sleep", ir.WAIT_SLEEP), ("compute", ir.STALL)])
def test_wait_flavours(wait, kind):
    m = parse_ptx(ptx(
        "ld.param.u64 %rd1, [k_param_0];",
        "ld.global.u32 %r1, [%rd1];",
        "add.s32 %r3, %r1, 1;",
        "@%p2 ret;",
        "ret;"))
    out, _ = instrument(m, Options(wait=wait))
    (b,) = only_kernel(out).blocks
    w = [i for i in b.instrs if i.kind == kind]
    assert len(w) == 1
    if wait == "compute":
        assert w[0].attrs["how"] == "compute"
        exits = [i for i in b.instrs if i.kind == ir.KERNEL_EXIT]
        assert [e.attrs.get("guard") for e in exits] == ["%p2", None]
    else:
        assert ir.KERNEL_EXIT not in kinds(b)


def test_wave_claim_mode_and_unsupported():
    m = parse_ptx(ptx("ld.param.u64 %rd1, [k_param_0];", "ld.global.u32 %r1, [%rd1];", "ret;"))
    out, _ = instrument(m, Options(claim="wave"))
    claim = next(i for i in only_kernel(out).instrs() if i.kind == ir.CLAIM_PAGE)
    assert claim.attrs["mode"] == "wave"
    bad = parse_ptx(ptx("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1], 16, [%r2];",
                        "ret;"))
    with pytest.raises(UnsupportedInstruction):
        instrument(bad, Options())


def test_pass_is_target_neutral(toy_ll_gfx942):
    from hbfir.amdgpu_frontend import parse_amdgpu
    m = parse_amdgpu(toy_ll_gfx942)
    out, rep = instrument(m, Options())
    k = next(k for k in out.kernels() if k.name == "hbf_mlp4")
    (b,) = k.blocks
    # Four loads issued back to back, then one stall for the first add
    # (it names two loads) and one stall for each later add.
    st = [i.attrs["on"] for i in b.instrs if i.kind == ir.STALL]
    assert st == [["%hbf.r1", "%hbf.r0"], ["%hbf.r2"], ["%hbf.r3"]]
    chain = next(k for k in out.kernels() if k.name == "hbf_chain")
    loop = next(bb for bb in chain.blocks if any(i.kind == ir.LOAD for i in bb.instrs))
    # The chain load is consumed only by phis in the next iteration: wait before the branch.
    assert [i.kind for i in loop.instrs][-2:] == [ir.STALL, ir.OTHER]
