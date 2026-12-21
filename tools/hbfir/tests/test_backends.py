"""Backends: the PTX output assembles for sm_120; the AMDGPU output compiles to
a gfx942 / gfx1201 code object whose disassembly shows the inserted code."""
import re

import pytest

from hbfir import toolchain
from hbfir.amdgpu_backend import emit_amdgpu
from hbfir.amdgpu_frontend import parse_amdgpu
from hbfir.instrument import Options, instrument
from hbfir.ptx_backend import emit_ptx
from hbfir.ptx_frontend import parse_ptx

MODES = [(c, w) for c in ("thread", "wave") for w in ("spin", "sleep", "compute")]


@pytest.mark.parametrize("claim,wait", MODES)
def test_ptx_backend_assembles(toy_ptx, tmp_path, claim, wait):
    out, _ = instrument(parse_ptx(toy_ptx), Options(claim=claim, wait=wait))
    text = emit_ptx(out)
    assert "%globaltimer" in text and "atom.global.max.u32" in text
    assert ".visible .global .align 8 .u64 __hbf_lo;" in text
    if wait == "sleep":
        assert "nanosleep.u32" in text
    if claim == "wave":
        assert "vote.sync.ballot.b32" in text and "shfl.sync.idx.b32" in text
    # Every wait is warp-uniform: the lanes agree on the warp's largest
    # remaining time before they wait or account it.
    assert "redux.sync.max.u32 %hbf_rem32, %hbf_rem32, %hbf_act;" in text
    if wait == "compute":
        # published once per warp (lowest exiting lane), only when non-zero
        assert "@%hbf_pw red.global.max.u64 [__hbf_max_stall], %hbf_w;" in text
    p = tmp_path / "x.ptx"
    p.write_text(text)
    res = toolchain.ptxas(p, tmp_path / "x.cubin", arch="sm_120")
    assert res.returncode == 0, res.stderr


def test_ptx_uninstrumented_assembles(toy_ptx, tmp_path):
    p = tmp_path / "x.ptx"
    p.write_text(emit_ptx(parse_ptx(toy_ptx)))
    assert toolchain.ptxas(p, tmp_path / "x.cubin").returncode == 0


def _compile(ll_text, tmp_path, arch, name):
    p = tmp_path / f"{name}.ll"
    p.write_text(ll_text)
    return toolchain.amdgpu_compile(p, tmp_path, arch=arch)


def _kernel_disasm(dis, kernel):
    m = re.search(r"^[0-9a-f]+ <%s>:\n(.*?)(?=^[0-9a-f]+ <|\Z)" % re.escape(kernel), dis, re.S | re.M)
    assert m, f"kernel {kernel} not in disassembly"
    return m.group(1)


def test_amdgpu_uninstrumented_has_no_timer(toy_ll_gfx942, tmp_path):
    obj = _compile(emit_amdgpu(parse_amdgpu(toy_ll_gfx942)), tmp_path, "gfx942", "plain")
    assert "s_memrealtime" not in obj.disasm and "global_atomic" not in obj.disasm


@pytest.mark.parametrize("claim,wait", MODES)
def test_amdgpu_gfx942_backend(toy_ll_gfx942, tmp_path, claim, wait):
    out, _ = instrument(parse_amdgpu(toy_ll_gfx942), Options(claim=claim, wait=wait))
    text = emit_amdgpu(out)
    obj = _compile(text, tmp_path, "gfx942", f"{claim}-{wait}")
    assert obj.elf_machine == "EM_AMDGPU"
    for sym in ("__hbf_lo", "__hbf_state", "__hbf_lat", "__hbf_epoch", "__hbf_claims"):
        assert sym in obj.symbols
    d = _kernel_disasm(obj.disasm, "hbf_mlp4")
    assert "s_memrealtime" in d                  # timer_read / stall
    assert "global_atomic_umax" in d             # claim_page
    assert "global_atomic_add" in d              # first-touch counter
    if wait == "sleep":
        assert "s_sleep" in d
    if wait == "compute":
        assert "global_atomic_umax_x2" in d      # kernel_exit publishes the stall
        assert "llvm.amdgcn.wave.reduce.umax" in text  # wave-uniform computed stall
    if claim == "wave":
        # wave64: 64-bit exec masks and the find-first-one on a 64-bit ballot.
        assert "v_readlane_b32" in d
        assert re.search(r"s_ff1_i32_b64|s_flbit_i32_b64", d)
        assert "llvm.amdgcn.ballot.i64" in text


@pytest.mark.parametrize("account", ["eager", "lazy"])
def test_amdgpu_independent_loads_stay_in_flight(toy_ll_gfx942, tmp_path, account):
    # hbf_mlp4 issues four independent loads. With the claim result consumed
    # eagerly, every claim's atomic is followed by s_waitcnt vmcnt(0), which
    # (vmcnt retires in order) also waits for the previous data load.
    out, _ = instrument(parse_amdgpu(toy_ll_gfx942), Options(account=account))
    obj = _compile(emit_amdgpu(out), tmp_path, "gfx942", f"acc-{account}")
    d = _kernel_disasm(obj.disasm, "hbf_mlp4").splitlines()
    loads = [i for i, s in enumerate(d) if "global_load_dword" in s]
    assert len(loads) == 4
    between = d[loads[0]:loads[-1]]
    serialized = any("s_waitcnt vmcnt(0)" in s for s in between)
    assert serialized == (account == "eager")


def test_amdgpu_gfx1201_wave32(toy_ll_gfx1201, tmp_path):
    out, _ = instrument(parse_amdgpu(toy_ll_gfx1201), Options(claim="wave", wait="sleep"))
    text = emit_amdgpu(out)
    assert "llvm.amdgcn.ballot.i32" in text and "llvm.amdgcn.ballot.i64" not in text
    obj = _compile(text, tmp_path, "gfx1201", "w32")
    d = _kernel_disasm(obj.disasm, "hbf_mlp4")
    assert "v_readlane_b32" in d and "s_sleep" in d
    assert "global_atomic_max_u32" in d or "global_atomic_umax" in d
    # gfx12 has no s_memrealtime; the steady counter comes from s_sendmsg_rtn.
    assert "s_sendmsg_rtn_b64" in d


@pytest.mark.parametrize("claim,wait", MODES)
def test_amdgpu_gfx1201_all_modes_compile(toy_ll_gfx1201, tmp_path, claim, wait):
    out, _ = instrument(parse_amdgpu(toy_ll_gfx1201), Options(claim=claim, wait=wait))
    obj = _compile(emit_amdgpu(out), tmp_path, "gfx1201", f"{claim}-{wait}")
    d = _kernel_disasm(obj.disasm, "hbf_chain")
    assert "s_sendmsg_rtn_b64" in d
