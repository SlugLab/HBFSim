"""Check one two-token vLLM fused MoE call with seeded BF16 expert weights."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import sys


def resident_experts(arch, count, fraction):
    """The static placements keep a prefix of the experts in HBM."""
    return int(count * fraction) if arch in ("a2", "a4-interleaved") else 0


def routed_pages(routes, resident, expert_bytes, page_bytes):
    """Count distinct registered pages relative to the start of the HBF suffix."""
    pages = set()
    for expert in {e - resident for row in routes for e in row if e >= resident}:
        first = expert * expert_bytes // page_bytes
        last = ((expert + 1) * expert_bytes - 1) // page_bytes
        pages.update(range(first, last + 1))
    return len(pages)


class Stats(ctypes.Structure):
    """hbfsim_stats from hbfsim/api.h."""
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "requests_submitted", "requests_completed", "fast_requests",
        "reference_requests", "fast_modeled_ns")]


def counters(session):
    # The vLLM extension session contains a single hbfsim_context pointer.
    context = ctypes.c_void_p.from_address(session._handle.value)
    get_stats = session._library.hbfsim_get_stats
    get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(Stats)]
    get_stats.restype = ctypes.c_int
    stats = Stats()
    if get_stats(context, ctypes.byref(stats)) != 0:
        raise RuntimeError("could not read HBFSim page counters")
    wait = session.wait_stats()
    if wait.get("status") != "AVAILABLE":
        raise RuntimeError(f"could not read HBFSim wait counters: {wait}")
    return dict(fast_requests=stats.fast_requests, fast_modeled_ns=stats.fast_modeled_ns,
                critical_wait_ns=wait["critical_wait_ns"], realized_wait_ns=wait["realized_wait_ns"])


def run(mode, config, report):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapters/vllm"))
    from run import configure_environment, suppress_static_fatbin_scan
    from hbfsim_placement import hbm_budget_fraction, resolve_profile

    configure_environment(report)
    instrumented = mode != "native"
    profile, resident, page_bytes = None, 0, 4096
    experts = config["num_experts"]
    hidden, inter = config["hidden_size"], config["moe_intermediate_size"]
    top_k = config["num_experts_per_tok"]
    if instrumented:
        profile = resolve_profile(os.environ["HBFSIM_PLACEMENT"], os.environ["HBFSIM_FAST_PROFILE"])
        placement = json.loads(Path(profile).read_text())
        page_bytes = placement["pools"][0]["page_bytes"]
        resident = resident_experts(placement["hbfsim_arch"]["id"], experts,
                                    hbm_budget_fraction(profile))

    binder = None
    with suppress_static_fatbin_scan(instrumented):
        if instrumented:
            from triton_binding import install_triton_binding
            binder = install_triton_binding(report, required=True, required_names=("fused_moe_kernel",))
        import torch
        from vllm.model_executor.layers.fused_moe import fused_moe as fm

    def digest(tensor):
        return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    torch.manual_seed(0)
    device = torch.device("cuda", 0)
    weights = {
        name: (torch.randn(shape, device=device, dtype=torch.float32) * hidden ** -0.5).to(torch.bfloat16)
        for name, shape in (("w13", (experts, 2 * inter, hidden)), ("w2", (experts, hidden, inter)))
    }
    hashes = {name: digest(tensor) for name, tensor in weights.items()}
    sizes = {name: tensor[0].numel() * tensor.element_size() for name, tensor in weights.items()}
    rng = random.Random(2)
    routes = [rng.sample(range(experts), top_k) for _ in range(2)]
    generator = torch.Generator(device="cpu").manual_seed(2)
    inputs = torch.randn((2, hidden), generator=generator).to(device=device, dtype=torch.bfloat16)
    ids = torch.tensor(routes, dtype=torch.int32, device=device)
    scores = torch.softmax(torch.randn((2, top_k), generator=generator), dim=-1).to(device)

    session = None
    cases = []
    dispatch = fm.dispatch_fused_moe_kernel

    def inspect_dispatch(A, B, C, *args, **kwargs):
        kernel = next(name for name, tensor in weights.items() if B.data_ptr() == tensor.data_ptr())
        before = counters(session) if session else {}
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        dispatch(A, B, C, *args, **kwargs)
        stop.record()
        stop.synchronize()
        after = counters(session) if session else {}
        cases.append(dict(kernel=kernel, tokens=2, output_sha256=digest(C),
                          expected_pages=routed_pages(routes, resident, sizes[kernel], page_bytes),
                          launch_ms=[start.elapsed_time(stop)],
                          counters={key: after[key] - value for key, value in before.items()}))

    try:
        if instrumented:
            from hbfsim_loader import NativeTimingSession, TimingConfig
            session = NativeTimingSession(TimingConfig(
                profile_path=profile, report_dir=str(report), timing_model="fast",
                weight_selection="all", instrumentation_policy="partial"))
            for name, tensor in weights.items():
                size = sizes[name]
                session.register_storage(tensor.data_ptr() + resident * size, (experts - resident) * size)
        fm.dispatch_fused_moe_kernel = inspect_dispatch
        output = fm.fused_experts_impl(inputs, weights["w13"], weights["w2"], scores, ids)
        final_hash = digest(output)
        for case in cases:
            case["final_output_sha256"] = final_hash
    finally:
        fm.dispatch_fused_moe_kernel = dispatch
        if session is not None:
            session.close()
    return dict(mode=mode, profile=profile, resident_experts=resident, weights_sha256=hashes,
                triton_exact_bindings=binder.bound_count if binder else 0, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("native", "zero_injected", "nominal"), required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = run(args.mode, json.loads(args.model_config.read_text()), args.out.with_suffix(".report"))
    args.out.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
