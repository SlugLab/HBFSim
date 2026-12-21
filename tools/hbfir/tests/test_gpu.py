"""Run instrumented PTX on the local NVIDIA GPU (skipped without one).

These tests take the GPU lock themselves (hbfir.cuda_runner.gpu_lock, the
same flock(2) file HBFSim's GPU tests use); do not wrap them in flock(1).
"""
import pytest

from hbfir import cuda_runner, toolchain
from hbfir.bench import CASES, Variant, build_images, run_case

pytestmark = pytest.mark.skipif(not cuda_runner.gpu_available(), reason="no NVIDIA GPU / libcuda")


@pytest.fixture(scope="module")
def gpu():
    with cuda_runner.gpu_lock():
        yield cuda_runner.Gpu()


@pytest.fixture(scope="module")
def images(toy_ptx, tmp_path_factory):
    return build_images(toy_ptx, tmp_path_factory.mktemp("img"))


def _added_us(gpu, images, case, lat_ns, **kw):
    native = run_case(gpu, images, case, Variant("native"), reps=5)
    inst = run_case(gpu, images, case, Variant("thread-spin", lat_ns=lat_ns), reps=5)
    assert inst.output_sha == native.output_sha
    return inst, (inst.median_us - native.median_us)


@pytest.mark.parametrize("case", sorted(CASES))
def test_zero_delay_output_matches_native(gpu, images, case):
    native = run_case(gpu, images, CASES[case], Variant("native"), reps=1)
    for v in ("thread-spin", "wave-spin", "thread-sleep", "thread-compute"):
        r = run_case(gpu, images, CASES[case], Variant(v, lat_ns=0), reps=1)
        assert r.output_sha == native.output_sha, v
        assert r.claims == CASES[case].pages_touched, v


def test_chain_adds_steps_times_latency(gpu, images):
    case = CASES["chain1"]
    inst, added = _added_us(gpu, images, case, 2000)
    expect = case.serial_claims * 2.0
    assert 0.9 * expect <= added <= 1.3 * expect + 20, (added, expect)


def test_independent_loads_overlap(gpu, images):
    case = CASES["mlp4"]
    inst, added = _added_us(gpu, images, case, 8000)
    # Four first touches issued back to back and consumed together cost about
    # one latency, not four.
    assert 7.0 <= added <= 16.0, added


def test_cp_async_chain_waits_at_wait_group(gpu, images):
    case = CASES["cpasync_chain1"]
    inst, added = _added_us(gpu, images, case, 2000)
    expect = case.serial_claims * 2.0
    assert 0.9 * expect <= added <= 1.3 * expect + 20, (added, expect)


def test_sleep_wait_matches_spin(gpu, images):
    case = CASES["chain1"]
    native = run_case(gpu, images, case, Variant("native"), reps=5)
    sl = run_case(gpu, images, case, Variant("thread-sleep", lat_ns=8000), reps=5)
    expect = case.serial_claims * 8.0
    added = sl.median_us - native.median_us
    assert sl.output_sha == native.output_sha
    assert 0.9 * expect <= added <= 1.3 * expect + 20, (added, expect)


def test_computed_stall_reports_delay_without_waiting(gpu, images):
    case = CASES["chain1"]
    native = run_case(gpu, images, case, Variant("native"), reps=5)
    cs = run_case(gpu, images, case, Variant("thread-compute", lat_ns=8000), reps=5)
    expect_ns = case.serial_claims * 8000
    assert cs.output_sha == native.output_sha
    assert 0.8 * expect_ns <= cs.max_stall_ns <= 1.05 * expect_ns, cs.max_stall_ns
    assert cs.median_us - native.median_us < 0.1 * expect_ns / 1000


@pytest.mark.parametrize("variant", ["thread-spin", "thread-sleep", "wave-sleep"])
def test_warp_waits_as_a_whole(gpu, images, variant):
    # 32 lanes walk the same pages; one lane claims each page. The warp must
    # wait for the claiming lane (a SIMT load returns for all lanes at once):
    # with independent thread scheduling the other lanes must not run ahead.
    case = CASES["chain32"]
    native = run_case(gpu, images, case, Variant("native"), reps=5)
    r = run_case(gpu, images, case, Variant(variant, lat_ns=8000), reps=5)
    expect = case.serial_claims * 8.0
    added = r.median_us - native.median_us
    assert 0.9 * expect <= added <= 1.3 * expect + 20, (variant, added, expect)


def test_computed_stall_is_warp_uniform(gpu, images):
    case = CASES["chain32"]
    r = run_case(gpu, images, case, Variant("thread-compute", lat_ns=8000), reps=3)
    expect_ns = case.serial_claims * 8000
    assert 0.8 * expect_ns <= r.max_stall_ns <= 1.05 * expect_ns, r.max_stall_ns


@pytest.mark.parametrize("variant", ["thread-compute", "wave-compute"])
def test_computed_stall_publish_is_cheap(gpu, images, variant):
    # The computed stall never waits, and its exit publish is one atomic per
    # warp with a non-zero stall, so a delayed launch costs about what a
    # zero-delay launch costs, and a zero-delay launch about what spin costs.
    case = CASES["stream"]
    spin0 = run_case(gpu, images, case, Variant(variant.split("-")[0] + "-spin", lat_ns=0), reps=5)
    comp0 = run_case(gpu, images, case, Variant(variant, lat_ns=0), reps=5)
    comp8 = run_case(gpu, images, case, Variant(variant, lat_ns=8000), reps=5)
    assert comp0.median_us <= 1.2 * spin0.median_us, (comp0.median_us, spin0.median_us)
    assert comp8.median_us <= 1.2 * comp0.median_us, (comp8.median_us, comp0.median_us)


def test_wave_claim_counts_each_page_once(gpu, images):
    case = CASES["chain32"]
    r = run_case(gpu, images, case, Variant("wave-spin", lat_ns=2000), reps=1)
    native = run_case(gpu, images, case, Variant("native"), reps=1)
    assert r.output_sha == native.output_sha
    assert r.claims == case.pages_touched
