#!/usr/bin/env python3
"""Table of native DRAM read bytes per (kernel, grid) signature for the FAST
re-fetch option (HBFSIM_FAST_REFETCH=measure, HBFSIM_FAST_REFETCH_TABLE).

Input: one or more Nsight Compute CSV exports of the native application
(no HBFSim), with the L2 flushed before each profiled launch and mangled
entry names, e.g.

  ncu --cache-control all --print-kernel-base mangled \\
      --metrics dram__bytes_op_read.sum --csv --page raw <app> > native.csv

Output: {"schema": "hbfsim-refetch-table-v1", "entries": [{"kernel", "grid",
"dram_read_bytes", "non_weight_bytes", "launches", "kernel_hash"}]} with the
median DRAM read bytes of each signature. non_weight_bytes (activations,
indices, outputs read by the kernel) are given per kernel with
--non-weight KERNEL=BYTES; without them the measured bytes are an upper
bound of the weight bytes. docs/perf/fast-timing-modes.md describes the use.
"""
import argparse
import csv
import json
import re
import statistics
import sys

UNITS = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12,
         "KB": 1e3, "MB": 1e6, "GB": 1e9}
METRIC = "dram__bytes_op_read.sum"


def kernel_hash(name):
    """FNV-1a 32-bit of the entry name, low 21 bits (fast_settle.hpp)."""
    h = 2166136261
    for b in name.encode():
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h & 0x1FFFFF


def grid_of(text):
    dims = [int(v) for v in re.findall(r"\d+", text)]
    return (dims + [1, 1, 1])[:3]


def read_rows(path):
    with open(path, newline="") as f:
        lines = [line for line in f if line.startswith('"')]
    reader = csv.reader(lines)
    header = next(reader)
    units = next(reader)
    column = header.index(METRIC)
    scale = UNITS.get(units[column], 1)
    for values in reader:
        if len(values) <= column or not values[column]:
            continue
        yield values[header.index("Kernel Name")], grid_of(values[header.index("Grid Size")]), \
            float(values[column].replace(",", "")) * scale


def build_table(paths, non_weight):
    samples = {}
    for path in paths:
        for kernel, grid, value in read_rows(path):
            samples.setdefault((kernel, tuple(grid)), []).append(value)
    entries = []
    for (kernel, grid), values in sorted(samples.items()):
        entries.append({
            "kernel": kernel,
            "grid": list(grid),
            "dram_read_bytes": int(round(statistics.median(values))),
            "non_weight_bytes": int(non_weight.get(kernel, 0)),
            "launches": len(values),
            "kernel_hash": kernel_hash(kernel),
        })
    return {"schema": "hbfsim-refetch-table-v1", "metric": METRIC, "entries": entries}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("csv", nargs="+", help="ncu --csv --page raw exports of the native run")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--non-weight", action="append", default=[], metavar="KERNEL=BYTES")
    args = parser.parse_args(argv)
    non_weight = {}
    for item in args.non_weight:
        kernel, _, value = item.rpartition("=")
        non_weight[kernel] = int(value)
    table = build_table(args.csv, non_weight)
    with open(args.output, "w") as f:
        json.dump(table, f, indent=1)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
