#!/usr/bin/env python3
"""Check that every ctest test carries exactly one test-tier label.

Tiers (docs/perf/fastpath.md):
  tier-fast     needed by the FAST path (real GPU execution, modeled HBF delay
                only): core runtime, PTX pass, launch gate, device helper ABI,
                bpftime agent patches, harness.
  tier-complex  needs or exercises MQSim, timing futures, the SASS lifter,
                thermal, UCIe, TMA, capacity mode, prefetch or eval-delay paths.
  tier-native   extra label (always together with tier-fast) on tests whose
                subject is the uninstrumented baseline and its records.

Usage: check_tier_labels.py <ctest executable> <build dir>
"""
import json
import subprocess
import sys

TIERS = ("tier-fast", "tier-complex")


def labels_of(test):
    for prop in test.get("properties", []):
        if prop.get("name") == "LABELS":
            return list(prop.get("value") or [])
    return []


def problems(tests):
    found = []
    for test in tests:
        labels = labels_of(test)
        tiers = [label for label in labels if label in TIERS]
        if len(tiers) != 1:
            found.append(f"{test['name']}: tier labels {tiers or 'none'} (labels {labels})")
        elif "tier-native" in labels and tiers != ["tier-fast"]:
            found.append(f"{test['name']}: tier-native without tier-fast")
    return found


def main(argv):
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 64
    listing = subprocess.run([argv[1], "--test-dir", argv[2], "--show-only=json-v1"],
                             text=True, capture_output=True, check=True).stdout
    tests = json.loads(listing)["tests"]
    found = problems(tests)
    for line in found:
        print(line)
    print(f"{len(tests)} tests, {len(found)} without exactly one tier label")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
