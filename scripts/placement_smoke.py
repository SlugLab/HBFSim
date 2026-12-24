"""Run short native, zero-injected and nominal cells after scripts/deploy.sh."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VLLM = ROOT / "adapters/vllm"
# Qwen3-30B-A3B expert geometry. K0 generates seeded tensors, no checkpoint.
SHAPE = dict(num_experts=128, hidden_size=2048, moe_intermediate_size=768,
             num_experts_per_tok=8)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_lone_client(report):
    """The k0 cell is the only client of its pool. The queue on its GPU is then the link's, so it is attached to the
    link and asks nobody (docs/perf/shared-hbf-pool.md). ctest shared_pool_ask_live covers several clients."""
    require("shared_link_launches" in report, "not attached to the shared link")
    require(report["shared_link_launches"] == 0, "a lone client made shared link reservations")


def page_service_ns(pool):
    """Unloaded one-page service, independent of the exposed stall and overlap."""
    def transfer(bandwidth, stacks=1):
        return (pool["page_bytes"] * stacks * 10**9 + bandwidth - 1) // bandwidth
    bandwidth = int(pool["bandwidth_bytes_per_s"] * (1 - pool.get("native_tsv_utilization", 0)))
    stream = transfer(bandwidth, pool["stacks"])
    link = pool.get("link")
    if link:  # the link forwards the page while the stack sends it
        stream = max(stream, transfer(link["bandwidth_bytes_per_s"]))
    return pool["read_latency_ns"] + stream + (link["rtt_ns"] if link else 0)


def check_binding(arch, receipt):
    require(receipt["arch"] == arch, "wrong placement in arch-placement.json")
    total = receipt["selected_bytes"]
    resident = receipt["resident_bytes"]
    require(0 < receipt["registered_bytes"] == total - resident,
            "invalid registered HBF byte count")
    if arch in ("a2", "a4-interleaved"):
        require(receipt["policy"] == "static_hot" and 0 < resident < total,
                "static placement must split the selected weights between HBM and HBF")
    else:
        require(receipt["policy"] == "all" and resident == 0,
                "expected all selected weights registered in HBF")


def check_wait(run, counters, profile, zero):
    require(run["profile"] == str(profile) and run["triton_exact_bindings"] > 0,
            "wrong profile or no Triton binding")
    require(counters, "missing wait counters")
    actual = counters["realized_wait_ns"]
    require(actual == 0 if zero else actual > 0, "unexpected realized wait")
    # The in-kernel wait measures the stall by waiting, so the zero-injected control reports pages only.
    require(zero or counters.get("critical_wait_ns", 0) > 0, "missing modeled stall")


def check_stacks(report):
    """Interleaved pages use eight stacks at half the TSV bandwidth. Only the settle step records the busiest stack."""
    require(report["stacks"] == 8 and report["stack_transfer_ps"] == 42667 and report["pages"] > 0
            and (report["wait_pages"] > 0 or 0 < report["busiest_stack_pages"] < report["pages"]),
            "missing interleaved stack traffic or wrong TSV allocation")


def check_k0(native, zero, nominal, profile):
    require([r["mode"] for r in (native, zero, nominal)] ==
            ["native", "zero_injected", "nominal"], "wrong K0 modes")
    expected = {}
    times = []
    for run in (native, zero, nominal):
        require(run["weights_sha256"] == native["weights_sha256"], "different K0 inputs")
        if run is not native:
            resident = SHAPE["num_experts"] // 2 if profile.stem in ("a2", "a4-interleaved") else 0
            require(run["resident_experts"] == resident, "wrong K0 expert partition")
        cases = {c["kernel"]: c for c in run["cases"]}
        require(len(run["cases"]) == 2 and cases.keys() == {"w13", "w2"},
                "expected w13 and w2")
        times.append(sum(c["launch_ms"][0] for c in cases.values()))
        for kernel, case in cases.items():
            hashes = (case["output_sha256"], case["final_output_sha256"])
            require(case["tokens"] == 2 and all(hashes) and
                    expected.setdefault(kernel, hashes) == hashes, f"{kernel} output mismatch")
            if run is not native:
                stats = case["counters"]
                require(0 < stats.get("fast_requests", 0) == case["expected_pages"],
                        f"{kernel} cold request count disagrees with the routed HBF pages")
                check_wait(run, stats, profile, run is zero)
    return dict(critical_wait_ns=sum(c["counters"]["critical_wait_ns"] for c in nominal["cases"]),
                realized_wait_ns=sum(c["counters"]["realized_wait_ns"] for c in nominal["cases"]),
                nominal_minus_zero_ms=times[2] - times[1], native_ms=times[0])


def check_qwen(native, zero, nominal, profile):
    require(native["mode"] == "baseline", "missing baseline")
    for key in ("prompt_token_ids", "output_token_ids"):
        ids = native[key]
        require(len(ids) == 1 and len(ids[0]) == 2 and ids == zero[key] == nominal[key],
                f"expected one identical pair of {key}")
    for run in (native, zero, nominal):
        require(run["request_terminal_status"] == "success", "generation failed")
        if run is not native:
            require(run["mode"] == "timing", "missing timing run")
            check_wait(run, run["wait_stats"], profile, run is zero)
    result = dict(output_token_ids=native["output_token_ids"],
                critical_wait_ns=nominal["wait_stats"]["critical_wait_ns"],
                realized_wait_ns=nominal["wait_stats"]["realized_wait_ns"],
                nominal_minus_zero_ms=(nominal["generation_seconds"] -
                                       zero["generation_seconds"]) * 1000,
                native_ms=native["generation_seconds"] * 1000)
    if "paired_wait" in nominal:
        result["paired_wait"] = nominal["paired_wait"]
    return result


def run_cell(out, kind, mode, name, model, wait_blocks=0):
    work = out / kind / (f"{name}-{mode}" if name else "native")
    work.mkdir(parents=True)
    cache = work / "cache"
    # Never reuse a rewritten module or a PTX manifest from a different profile.
    if name:
        shutil.copytree(work.parent / "native/cache/triton", cache / "triton")
    env = os.environ.copy()
    for key in ("HBFSIM_FAST_SETTLE_MODE", "HBFSIM_FAST_WAIT_CAP_NS",
                "HBFSIM_FAST_CONSUME", "HBFSIM_FAST_PROFILE", "HBFSIM_FAST_PREFILTER",
                "HBFSIM_SHARED_POOL", "HBFSIM_HBF_WAIT_MODE", "HBFSIM_MODULE_CACHE_DIR",
                "HBFSIM_ARCH_CONFIG", "HBFSIM_PLACEMENT", "HBFSIM_COVERAGE_PATH",
                "HBFSIM_PASS_MANIFEST_PATH", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT",
                "CUDA_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR"):
        env.pop(key, None)
    env.update(HBFSIM_VLLM_CACHE=str(cache),
               HBFSIM_TRITON_PTX_STAGE=str(work / "stage"))
    if name:
        env.update(HBFSIM_FAST_IMPL="settle", HBFSIM_HBF_WAIT_MODE=mode)
    if name == "hbf-pool":
        env["HBFSIM_SHARED_POOL"] = str(work / "shared.pool")
    if kind == "k0":
        result = work / "k0.json"
        cmd = [ROOT / "scripts/smoke/run_fused_moe.sh", mode,
               "--model-config", out / "shape.json", "--out", result]
        if name:
            from hbfsim_placement import resolve_profile
            env.update(HBFSIM_PLACEMENT=name,
                       HBFSIM_FAST_PROFILE=resolve_profile(name, environ=env))
    else:
        result = work / "report/result.json"
        if name:
            cmd = [VLLM / "run_timing.sh", "--placement", name,
                   "--hbf-weight-selection", "include", "--hbf-include-pattern",
                   r"layers\.[0-9]+\.mlp\.experts\.w(13|2)_weight$", "--hbf-timing-model",
                   "fast", "--hbf-instrumentation-policy", "partial", "--warmup-native"]
        else:
            cmd = [sys.executable, VLLM / "run.py", "--mode", "baseline"]
        if name and wait_blocks:
            cmd += ["--coverage-tmpfs"]
            if mode == "nominal":
                cmd += ["--paired-wait-blocks", str(wait_blocks)]
        cmd += ["--report-dir", result.parent, "--model", model, "--num-prompts", "1",
                "--input-len", "2", "--output-len", "2", "--max-model-len", "256",
                "--max-num-batched-tokens", "256", "--seed", "0", "--warmup-requests", "1"]
    print(f"Running {work.relative_to(out)}", flush=True)
    with (work / "run.log").open("w") as log:
        subprocess.run(["flock", env["HBFSIM_GPU_LOCK"], "timeout", "-k", "30", "600", *cmd],
                       check=True, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
    if name == "hbf-pool" and mode == "nominal":
        require((work / "shared.pool").stat().st_size > 0, "shared pool unused")
        if kind == "k0":
            report = json.loads((work / "k0.report/fast-settle-report.json").read_text())
            check_lone_client(report)
    if name == "interleaved" and kind == "k0":
        report = json.loads((work / "k0.report/fast-settle-report.json").read_text())
        check_stacks(report)
    record = json.loads(result.read_text())
    if kind == "qwen" and name:
        report = json.loads((result.parent / "fast-settle-report.json").read_text())
        require(report["pages"] > 0, "no modeled HBF pages")
    if kind == "k0" and name:
        pool = json.loads(Path(record["profile"]).read_text())["pools"][0]
        for case in record["cases"]:
            require(case["counters"]["fast_modeled_ns"] ==
                    case["expected_pages"] * page_service_ns(pool),
                    "modeled page service disagrees with placement")
    return record


def main():
    sys.path.insert(0, str(VLLM))
    from hbfsim_placement import PROFILES, add_argument, resolve_profile

    parser = argparse.ArgumentParser(description=__doc__)
    add_argument(parser, allow_all=True)
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--qwen-wait-blocks", type=int, default=0)
    args = parser.parse_args()
    if args.qwen_wait_blocks and (args.qwen_wait_blocks < 0 or not args.qwen
                                  or args.placement in ("hbf-pool", "all")):
        parser.error("--qwen-wait-blocks needs --qwen and one local placement")
    names = list(PROFILES) if args.placement == "all" else [args.placement]
    out = Path(tempfile.mkdtemp(prefix="smoke-", dir=os.environ["HBFSIM_BUILD_DIR"]))
    print(f"Results in {out}", flush=True)
    (out / "shape.json").write_text(json.dumps(SHAPE))
    results = {}
    for kind in (["k0", "qwen"] if args.qwen else ["k0"]):
        native = run_cell(out, kind, "native", None, args.qwen)
        for name in names:
            key = f"{name}/{kind}"
            try:
                profile = Path(resolve_profile(name, launch=False))
                cells = []
                for mode in ("zero_injected", "nominal"):
                    cells.append(run_cell(out, kind, mode, name, args.qwen, args.qwen_wait_blocks))
                    if kind == "qwen":
                        receipt = out / kind / f"{name}-{mode}/report/arch-placement.json"
                        check_binding(PROFILES[name], json.loads(receipt.read_text()))
                validate = check_k0 if kind == "k0" else check_qwen
                if kind == "qwen" and args.qwen_wait_blocks:
                    pairs = cells[-1].get("paired_wait", {})
                    require(len(pairs.get("block_deltas_ms", [])) == args.qwen_wait_blocks,
                            "incomplete paired wait comparison")
                results[key] = dict(status="PASS", profile=str(profile),
                                    **validate(native, *cells, profile))
            except (OSError, ValueError, KeyError, TypeError, IndexError,
                    subprocess.CalledProcessError) as error:
                results[key] = dict(status="FAIL", error=str(error))
                print(f"FAIL {key}: {error}", file=sys.stderr)
            (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("placement/test     status   modeled (ns)  realized (ns)  nominal - zero (ms)")
    for key, row in results.items():
        print(f"{key:18} {row['status']:6} {row.get('critical_wait_ns', '-'):>13} "
              f"{row.get('realized_wait_ns', '-'):>14} {row.get('nominal_minus_zero_ms', '-'):>19}")
        if "paired_wait" in row:
            print(f'  paired median (nominal - zero): {row["paired_wait"]["median_delta_ms"]:.3f} ms')
    return int(any(row["status"] != "PASS" for row in results.values()))


if __name__ == "__main__":
    sys.exit(main())
