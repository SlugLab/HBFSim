"""EQ1's eq1_target must be accepted by the timing-future transform.

The futures transform (src/ptxpass_hbf/ptx_ir.cpp, single straight-line
statement region) rejects any statement inside the function body that contains
'{', '}' or ':' or starts with a directive other than .reg.  A vector store such
as st.global.v2.u32 [..], {%r2, %r11}; is enough to make the whole kernel fall
back, which would leave the hbf_future arm of EQ1 unrunnable.

Needs nvcc (env NVCC or on PATH); the plugin check additionally needs
HBFSIM_BUILD_DIR pointing at a CUDA build with HBFSIM_ENABLE_TIMING_FUTURES=ON.
"""
import ctypes, json, os, pathlib, re, shutil, subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[4]
SRC = ROOT / "benchmarks" / "cuda" / "eq1_stall.cu"
NVCC = os.environ.get("NVCC") or shutil.which("nvcc")

pytestmark = pytest.mark.skipif(not NVCC, reason="nvcc not available")


def build_ptx(tmp_path, steps, loads):
    out = tmp_path / f"eq1-s{steps}-r{loads}.ptx"
    subprocess.run([NVCC, "--ptx", "-std=c++20", "-O3", "--gpu-architecture=compute_120",
                    "-DEQ1_KERNEL_ONLY=1", f"-DEQ1_WORK_STEPS={steps}", f"-DEQ1_LOADS={loads}",
                    str(SRC), "-o", str(out)], check=True, capture_output=True)
    return out.read_text()


def body_statements(ptx, kernel):
    start = ptx.index(f".entry {kernel}(")
    open_brace = ptx.index("{", ptx.index(")", start))
    close = ptx.index("\n}", open_brace)
    body = re.sub(r"//[^\n]*", "", ptx[open_brace + 1:close])
    return [s.strip() for s in body.split(";") if s.strip()]


@pytest.mark.parametrize("steps,loads", [(0, 1), (64, 4)])
def test_eq1_target_is_one_straight_line_region(tmp_path, steps, loads):
    bad = [s for s in body_statements(build_ptx(tmp_path, steps, loads), "eq1_target")
           if not s.startswith(".reg") and (re.search(r"[{}:]", s) or s.startswith("."))]
    assert bad == []


@pytest.mark.skipif(not os.environ.get("HBFSIM_BUILD_DIR"), reason="needs HBFSIM_BUILD_DIR")
def test_future_transform_accepts_eq1_target(tmp_path):
    build = pathlib.Path(os.environ["HBFSIM_BUILD_DIR"])
    cache = build / "CMakeCache.txt"
    if cache.is_file() and "HBFSIM_ENABLE_TIMING_FUTURES:BOOL=OFF" in cache.read_text().splitlines():
        pytest.skip("this build disables timing futures")
    lib = ctypes.CDLL(str(build / "libptxpass_hbf.so"))
    req = json.dumps({"input": {"full_ptx": build_ptx(tmp_path, 64, 4), "to_patch_kernel": "eq1_target",
                                "transform_mode": "timing_load_future_v1"}}).encode()
    buf = ctypes.create_string_buffer(64 * 1024 * 1024)
    rc = lib.process_input(req, len(buf), buf)
    result = json.loads(buf.value.decode())
    assert rc == 0, result
    assert "error" not in result
