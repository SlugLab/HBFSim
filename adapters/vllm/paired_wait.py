"""Cold-cache comparisons on one warmed model and the same request."""

import json
import os
import resource
import time
from statistics import median


def orders(count):
    for i in range(count):
        yield "NZZN" if i % 2 else "ZNNZ"


def check_block(rows, expected):
    if (
        "".join(r["mode"] for r in rows) not in ("ZNNZ", "NZZN")
        or len({r["pages"] for r in rows}) != 1
        or not rows[0]["pages"]
        or len({r["events"] for r in rows}) != 1
        or not rows[0]["events"]
        or any(
            r["tokens"] != expected or (r["mode"] == "N") != (r["wait_ns"] > 0)
            for r in rows
        )
    ):
        raise ValueError("mismatched wait control, pages, or output")
    return sum(r["wall_ms"] * (1 if r["mode"] == "N" else -1) for r in rows) / 2


def verify_settle(baseline, settled, stats):
    """Reject different work, skipped waits and incomplete launches."""
    if (
        stats.get("status") != "AVAILABLE"
        or stats["critical_wait_ns"] <= 0
        or settled["realized_ns"] != stats["realized_wait_ns"]
        or settled["mode"] != "apply"
        or settled["timeouts"]
        or any(
            not baseline[k] or settled[k] != baseline[k] for k in ("pages", "launches")
        )
    ):
        raise ValueError("invalid paired FAST request or cold-page mismatch")


def run_blocks(llm, prompts, sampling, tokens, report, count):
    import torch
    import hbfsim_loader

    original = hbfsim_loader.single_timing_session()
    torch.cuda.synchronize()
    original.close()
    baseline = json.loads((report / "fast-settle-report.json").read_text())
    if baseline["mode"] != "apply" or baseline["timeouts"]:
        raise ValueError("the first instrumented request did not settle cleanly")
    key = "HBFSIM_HBF_WAIT_MODE"
    previous = os.environ.get(key)
    deltas = []
    try:
        for index, order in enumerate(orders(count)):
            rows = []
            for slot, mode in enumerate(order):
                root = report / f"paired-{index:03}-{slot}-{mode}"
                root.mkdir()
                os.environ[key] = "nominal" if mode == "N" else "zero_injected"
                session = original.cold_copy(str(root))
                try:
                    torch.cuda.synchronize()
                    before = resource.getrusage(resource.RUSAGE_THREAD)
                    cpu_start = time.thread_time()
                    start = time.perf_counter()
                    output = llm.generate(prompts, sampling, use_tqdm=False)
                    returned = time.perf_counter()
                    torch.cuda.synchronize()
                    end = time.perf_counter()
                    cpu_elapsed = time.thread_time() - cpu_start
                    after = resource.getrusage(resource.RUSAGE_THREAD)
                    stats = session.wait_stats()
                finally:
                    session.close()
                settled = json.loads((root / "fast-settle-report.json").read_text())
                verify_settle(baseline, settled, stats)
                row = dict(
                    mode=mode,
                    start_s=start,
                    end_s=end,
                    wall_ms=(end - start) * 1000,
                    drain_ms=(end - returned) * 1000,
                    cpu_ms=1000 * cpu_elapsed,
                    voluntary=after.ru_nvcsw - before.ru_nvcsw,
                    preemptions=after.ru_nivcsw - before.ru_nivcsw,
                    pages=settled["pages"],
                    events=stats["wait_events"],
                    modeled_ns=stats["critical_wait_ns"],
                    wait_ns=stats["realized_wait_ns"],
                    tokens=[list(o.outputs[0].token_ids) for o in output],
                )
                (root / "sample.json").write_text(json.dumps(row) + "\n")
                rows.append(row)
            deltas.append(check_block(rows, tokens))
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
    return dict(
        block_deltas_ms=deltas,
        median_delta_ms=median(deltas),
        negative_blocks=sum(d < 0 for d in deltas),
    )
