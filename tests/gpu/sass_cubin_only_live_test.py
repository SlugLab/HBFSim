#!/usr/bin/env python3
"""Live GPU test: a kernel without PTX is discovered, recovered, admitted, bound and timed.

The kernel (tests/gpu/sass_cubin_only_kernel.ptx) is assembled by ptxas into a
cubin at build time; the host program loads only that cubin. With --library the test reloads
the library and exercises a direct CUkernel and an explicit CUfunction. Checks:
  1. native run (no bpftime): reference output bytes;
  2. switch off, strict policy: the launch that reads an HBF range is not
     modeled (refused);
  3. scripts/sass_workflow.py all: discovery saves the image, recovery and the
     admission test run, the timed run binds the recovered kernel; the output
     bytes equal the native ones, the launch is modeled, the HBF statistics
     show requests and the wait counters are non-zero.
Prints the counts of kernels discovered, recovered, admitted and bound.

Run: flock <gpu lock> python3 tests/gpu/sass_cubin_only_live_test.py --build-dir B --bpftime-build-dir BB --work W
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CASE = {
    'name': 'hbfsim_cubin_copy.n65536', 'kernel': 'hbfsim_cubin_copy',
    'grid': [256, 1, 1], 'block': [256, 1, 1], 'shared_bytes': 0,
    'parameters_source': 'the launch of tests/gpu/sass_cubin_only_live_test.cu: out, in, n = 65536',
    'parameters_hex': (0x100000000).to_bytes(8, 'little').hex() + (0x200000000).to_bytes(8, 'little').hex()
                      + (65536).to_bytes(4, 'little').hex(),
    'buffers': [{'name': 'out', 'historical_base': '0x100000000', 'bytes': 262144, 'init': 'zero'},
                {'name': 'in', 'historical_base': '0x200000000', 'bytes': 262144, 'init': {'kind': 'random_bytes'}}],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--build-dir', required=True, type=Path)
    parser.add_argument('--bpftime-build-dir', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--profile', type=Path, default=ROOT / 'configs' / 'profiles' / 'nominal.json')
    parser.add_argument('--ptxas', default=shutil.which('ptxas') or '/usr/local/cuda-13.0/bin/ptxas')
    parser.add_argument('--library', action='store_true', help='exercise both Library API launch forms')
    args = parser.parse_args()
    build = args.build_dir.absolute()
    work = args.work.absolute()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    host = build / 'tests' / 'gpu' / 'sass_cubin_only_live_test'
    cubin = build / 'tests' / 'gpu' / 'sass_cubin_only_kernel.cubin'
    command = [str(host), '--cubin', str(cubin)] + (['--library'] if args.library else [])
    env = dict(os.environ, HBFSIM_BUILD_DIR=str(build), HBFSIM_BPFTIME_BUILD_DIR=str(args.bpftime_build_dir.absolute()),
               HBFSIM_BPFTIME_PROBE=str(build / 'sass_cubin_probe.bpf.o'),
               HBFSIM_DAEMON_PATH=str(build / 'hbfsimd'))
    failures = []

    def timed_command(name):
        report_dir = work / f'{name}-report'
        report_dir.mkdir(exist_ok=True)
        return [*command, '--profile', str(args.profile.absolute()),
                '--report-dir', str(report_dir), '--output', str(work / f'{name}.json')]

    native = subprocess.run([*command, '--baseline', '--output', str(work / 'native.json')],
                            capture_output=True, text=True)
    reference = json.loads((work / 'native.json').read_text()) if (work / 'native.json').is_file() else {}
    print('native:', reference or native.stderr.strip())
    if native.returncode != 0 or reference.get('mismatches_vs_cpu') != 0:
        failures.append('native run failed')

    strict_env = dict(env, HBFSIM_INSTRUMENTATION_POLICY='strict', HBFSIM_ENABLE_SASS_LIFTER='0',
                      HBFSIM_SASS_DISCOVERY_DIR=str(work / 'strict-discovery'),
                      HBFSIM_COVERAGE_PATH=str(work / 'strict-coverage.jsonl'),
                      HBFSIM_PASS_MANIFEST_PATH=str(work / 'strict-manifest.jsonl'))
    strict = subprocess.run([str(ROOT / 'scripts' / 'run_with_bpftime.sh'), '--', *timed_command('strict')],
                            env=strict_env, capture_output=True, text=True)
    strict_report = json.loads((work / 'strict.json').read_text()) if (work / 'strict.json').is_file() else {}
    coverage = [json.loads(l) for l in (work / 'strict-coverage.jsonl').read_text().splitlines()
                if l.strip()] if (work / 'strict-coverage.jsonl').is_file() else []
    modeled = sum(1 for r in coverage if r.get('modeled'))
    refused = sum(1 for r in coverage if r.get('allowed') is False)
    print(f'switch off, strict: exit={strict.returncode} launch_result={strict_report.get("launch_result")} '
          f'coverage modeled={modeled} refused={refused}')
    if modeled != 0 or strict_report.get('launch_result') != 801 or refused < 1:
        failures.append('with the switch off the cubin-only launch was modeled or ran unrefused under strict policy')

    cases = work / 'cases.json'
    cases.write_text(json.dumps({'schema': 'hbfsim.sass_admission_cases.v1', 'cases': [CASE]}))
    workflow = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts' / 'sass_workflow.py'), 'all',
                               '--work', str(work / 'workflow'), '--cases', str(cases),
                               '--build-dir', str(build), '--ptxas', args.ptxas, '--', *timed_command('timed')],
                              env=env, capture_output=True, text=True)
    print('workflow:', workflow.stdout.strip(), workflow.stderr.strip()[-600:])
    summary_path = work / 'workflow' / 'workflow-summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    counts = summary.get('counts', {})
    timed = json.loads((work / 'timed.json').read_text()) if (work / 'timed.json').is_file() else {}
    print('timed run:', timed)
    print('counts:', counts)
    if workflow.returncode != 0:
        failures.append(f'workflow exited {workflow.returncode}')
    if not counts.get('bound_kernels'):
        failures.append('no recovered kernel was bound')
    if counts.get('modeled_launches', 0) < (2 if args.library else 1):
        failures.append('missing modeled launch')
    if timed.get('out_sha256') != reference.get('out_sha256'):
        failures.append('timed output differs from the native output')
    if not timed.get('fast_requests'):
        failures.append('no HBF request in the timed run')
    if not timed.get('charged_wait_ns'):
        failures.append('wait counters stayed zero')
    if args.library:
        if not 0 < timed.get('first_requests', 0) < timed.get('fast_requests', 0):
            failures.append('both Library API launches must issue HBF requests')
        events = summary.get('steps', {}).get('run', {}).get('binding_events', {})
        if events.get('bound') != 2:
            failures.append('each library generation needs its own binding')
        # The same symbol without an admission must still run natively in auto mode.
        manifest = work / 'unadmitted-variants.json'
        manifest.write_text(json.dumps({'schema': 'hbfsim.sass_recovered_variants.v1', 'variants': []}))
        fallback_env = dict(env, HBFSIM_ENABLE_SASS_LIFTER='1', HBFSIM_INSTRUMENTATION_POLICY='auto',
                            HBFSIM_SASS_RECOVERED_MANIFEST=str(manifest),
                            HBFSIM_COVERAGE_PATH=str(work / 'unadmitted-coverage.jsonl'),
                            HBFSIM_PASS_MANIFEST_PATH=str(work / 'unadmitted-manifest.jsonl'))
        fallback = subprocess.run([str(ROOT / 'scripts' / 'run_with_bpftime.sh'), '--', *timed_command('unadmitted')],
                                  env=fallback_env, capture_output=True, text=True)
        path = work / 'unadmitted.json'
        result = json.loads(path.read_text()) if path.is_file() else {}
        # The wrapper signals lack of instrumentation with exit 70.
        if (fallback.returncode not in (0, 70) or result.get('out_sha256') != reference.get('out_sha256')
                or result.get('fast_requests') != 0 or result.get('charged_wait_ns') != 0):
            failures.append('unadmitted library launch did not fall back to the native kernel')
    for f in failures:
        print('FAIL:', f)
    print('sass cubin-only live test', 'FAILED' if failures else 'PASSED')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
