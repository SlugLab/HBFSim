#!/usr/bin/env python3
"""Opt-in two-host GPU check. Requires private SSH stream-local forwarding."""
import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import select
import shlex
import subprocess as sp
import tempfile
import time

SSH = ["ssh", "-oBatchMode=yes", "-oControlPath=none", "-oExitOnForwardFailure=yes"]
BUSY = 250_000_000  # 64 pages of 4 KiB at 1 MiB/s


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def result(proc, timeout=10):
    check(select.select([proc.stdout], [], [], timeout)[0], "client timeout")
    line = proc.stdout.readline()
    check(line, "client disconnected")
    print(line.rstrip(), flush=True)
    return json.loads(line)


@contextmanager
def worker(spec, shared, private, wait):
    host, build, lock = spec
    root = Path(build)
    remote = sp.check_output(SSH + [host, "mktemp -d /tmp/hbfsim.XXXXXXXX"], text=True).strip()
    try:
        cmd = shlex.join(["env", "HBFSIM_SHARED_POOL_TRANSPORT=unix", "flock", "-w",
                          str(wait), lock, "timeout", "90", str(root / "shared_pool_live_test"),
                          "--client", str(root / "tests/gpu/settle_live_kernels.ptx")])
        args = SSH + ["-R", f"{remote}/p:{private}", "-R", f"{remote}/s:{shared}", host, cmd]
        proc = sp.Popen(args, stdin=sp.PIPE, stdout=sp.PIPE, text=True)
        try:
            ready = result(proc, wait + 50)
            yield proc, remote, ready
        finally:
            proc.stdin.close()
            try:
                check(proc.wait(timeout=10) == 0, "client failed")
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
    finally:
        # Only the two sockets in this job's newly created directory.
        sp.run(SSH + [host, shlex.join(["rm", "-f", remote + "/s", remote + "/p"]) +
                      " && " + shlex.join(["rmdir", remote])], check=True)


def exercise(clients, logs, queue, order, mode="apply"):
    print(f"queue={queue} order={order} mode={mode}", flush=True)
    for i in order:
        proc, remote, _ = clients[i]
        proc.stdin.write(f"{mode} {remote}/{queue}\n")
        proc.stdin.flush()
        # Place the two reads in the same 250 ms service interval.
        time.sleep(.02)
    rows = [result(clients[i][0]) for i in order]
    for i, row in zip(order, rows):
        check(row["equal"] and row["mode"] == mode and row["pages"] == 64 and
              row["requests"] == 64 and row["read_bytes"] == 64 * 32 * 16,
              "read or output mismatch")
        if mode == "zero":
            check(not (row["launches"] or row["queued_ns"] or row["realized_ns"]),
                  "zero-injected read reserved bandwidth")
        else:
            check(row["launches"] == 1 and row["applied"] and
                  row["realized_ns"] >= row["delay_ns"], "missing wait")
            # Each broker timestamps its own arrivals. Check both the
            # shared tail and the GPU's subtraction of local kernel work.
            trace, tail = logs[0 if queue == "s" else i + 1]
            line = trace.readline().strip()
            print(line, flush=True)
            ticket = {k: int(v) for k, v in (item.split("=") for item in line.split())}
            arrival = ticket["arrival_ns"]
            busy_until = max(tail, arrival) + BUSY
            logs[0 if queue == "s" else i + 1] = trace, busy_until
            duration = busy_until - arrival
            check(ticket["pages"] == 64 and ticket["duration_ns"] == duration and
                  row["queued_ns"] == duration - BUSY and
                  row["delay_ns"] == duration + 100 - ticket["elapsed_ns"],
                  "reservation or GPU charge mismatch")
    if queue == "s" and mode != "zero":
        check(rows[0]["queued_ns"] == 0 and 0 < rows[1]["queued_ns"] <= BUSY,
              "no contention in issue order")
    else:
        check(all(row["queued_ns"] == 0 for row in rows), "unrelated clients interfered")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", nargs=3, action="append", metavar=("SSH_HOST", "BUILD", "LOCK"))
    parser.add_argument("--broker", required=True)
    args = parser.parse_args()
    if not args.host or len(args.host) != 2:
        parser.error("provide two --host entries")
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        paths = [Path(tmp) / name for name in ("shared", "a", "b")]
        logs = []
        for path in paths:
            log = path.with_suffix(".log")
            output = stack.enter_context(log.open("w"))
            logs.append((stack.enter_context(log.open()), 0))
            broker = sp.Popen([args.broker, path, str(path) + ".state", "--trace"], stderr=output)
            stack.callback(broker.wait)
            stack.callback(broker.terminate)
            deadline = time.monotonic() + 5
            while not path.is_socket():
                check(broker.poll() is None and time.monotonic() < deadline, "broker failed")
                time.sleep(.01)
        clients = [stack.enter_context(worker(spec, paths[0], paths[i+1], 600 if not i else 5))
                   for i, spec in enumerate(args.host)]
        a, b = (c[2] for c in clients)
        check(a["uuid"] != b["uuid"] and a["native_sum"] == b["native_sum"] != 0,
              "expected distinct GPUs and matching native outputs")
        exercise(clients, logs, "s", (0, 1), "zero")
        exercise(clients, logs, "p", (0, 1))
        exercise(clients, logs, "s", (0, 1))
        exercise(clients, logs, "s", (1, 0))
        check(all(not fp.readline() for fp, _ in logs), "extra reservation")
    print("two physical GPUs PASS")


if __name__ == "__main__":
    main()
