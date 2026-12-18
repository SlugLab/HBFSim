#!/usr/bin/env python3
"""GPU self-test of the admission tool with a hand-written kernel.

The original kernel is assembled from tests/sass/admission_probe/original.ptx
into a cubin; the PTX is not given to the tool. Three recoveries are checked:
an equivalent one must pass every input set; one that drops the negative
displacement of the load must fail on the first input set; one that drops the
carry out of the low 32 bits of the address must pass the ordinary input sets
and fail the input set whose buffers straddle a 4 GiB boundary.

Run: flock <gpu lock> python3 tests/gpu/sass_admission_selftest.py [--ptxas PATH]
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / 'tests' / 'sass' / 'admission_probe'
TOOL = ROOT / 'tools' / 'sass_runtime' / 'admission.py'

EXPECT = {
    'recovered_equivalent.ptx': {'seed1': 'passed', 'seed2': 'passed', 'straddle4g': 'passed'},
    'recovered_drops_displacement.ptx': {'seed1': 'failed'},
    'recovered_drops_carry.ptx': {'seed1': 'passed', 'seed2': 'passed', 'straddle4g': 'failed'},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ptxas', default='ptxas')
    args = parser.parse_args()
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        cubin = Path(tmp) / 'original.cubin'
        subprocess.run([args.ptxas, '-arch=sm_120', str(PROBE / 'original.ptx'), '-o', str(cubin)], check=True)
        for ptx, expect in EXPECT.items():
            out = Path(tmp) / (ptx + '.json')
            run = subprocess.run([sys.executable, '-B', str(TOOL), 'run', '--case', str(PROBE / 'case.json'),
                                  '--image', str(cubin), '--ptx', str(PROBE / ptx), '--ptxas', args.ptxas,
                                  '--out', str(out)], capture_output=True, text=True)
            if not out.is_file():
                failures.append(f'{ptx}: no result (rc {run.returncode}): {run.stderr[-800:]}')
                continue
            result = json.loads(out.read_text())
            seen = {s['name']: s['status'] for s in result['input_sets']}
            print(f'{ptx}: status={result["status"]} sets={seen}')
            for s in result['input_sets']:
                if 'first_difference' in s:
                    print(f'  {s["name"]}: first difference {s["first_difference"]}')
                if 'reason' in s:
                    print(f'  {s["name"]}: {s["reason"]}')
                if s.get('straddles') is not None and s['name'] == 'straddle4g':
                    print(f'  straddle4g buffers crossing a 4 GiB boundary: {s["straddles"]}')
            for name, status in expect.items():
                if seen.get(name) != status:
                    failures.append(f'{ptx}: input set {name} is {seen.get(name)}, expected {status}')
            if ptx == 'recovered_drops_displacement.ptx':
                first = next(s for s in result['input_sets'] if s['name'] == 'seed1').get('first_difference', {})
                if (first.get('buffer'), first.get('offset')) != ('out', 0):
                    failures.append(f'{ptx}: first difference {first}, expected out offset 0')
    for f in failures:
        print('FAIL:', f)
    print('admission self-test', 'FAILED' if failures else 'PASSED')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
