#!/usr/bin/env python3
"""A process that ends without destroying its coverage writer loses no record.

coverage_buffer_test --leave-queued approves 6,001 launches the way the launch
gate does and then dies; scripts/recover_coverage.py must complete the file.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import tempfile


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--writer", required=True)
    parser.add_argument("--script", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="hbfsim-recover-") as directory:
        for how in ("kill", "exit"):
            path = pathlib.Path(directory, how + ".jsonl")
            done = subprocess.run([args.writer, "--leave-queued", str(path), how])
            assert done.returncode == (-9 if how == "kill" else 0), done
            left = list(path.parent.glob(path.name + ".queue-*"))
            assert len(left) == 1, left
            subprocess.run([sys.executable, args.script, str(path)], check=True)
            assert not list(path.parent.glob(path.name + ".queue-*"))
            records = [json.loads(line) for line in path.read_text().splitlines()]
            assert [r["address"] for r in records] == list(range(6001)), len(records)
            assert [r["kernel"] for r in records[1:]] == [
                "kernel_2" if i % 3 == 0 else "kernel_1" for i in range(1, 6001)]
            assert all(r["allowed"] is True for r in records)
            # Nothing is left to do the second time.
            before = path.read_bytes()
            subprocess.run([sys.executable, args.script, str(path)], check=True)
            assert path.read_bytes() == before
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
