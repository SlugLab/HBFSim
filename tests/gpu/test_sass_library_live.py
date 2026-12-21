#!/usr/bin/env python3
"""Exercise vLLM cubin entries through the bpftime discovery and binding path.

Configure the CUDA build with HBFSIM_ENABLE_SASS_LIFTER=ON, HBFSIM_GPU_LOCK,
HBFSIM_SASS_LIVE_BPFTIME_DIR and HBFSIM_SASS_VLLM_CUBIN. The last option names
the unmodified SM120 member (SHA-256 below) extracted with cuobjdump -xelf
sm_120 from the vLLM image in tests/sass/admission_cases.json. Run
ctest --test-dir BUILD -R '^sass_vllm_live$' -V. No library binary is shipped.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RELOADS = 4
MEMBER = '13588fd83cea0585277f0a891a0e703fbd9782a331fbe2658792e012a6cffb5e'


def verify(work, cases):
    summary = json.loads((work / 'workflow-summary.json').read_text())
    expected = {c['kernel'] for c in cases}
    for field in ('discovered_kernels', 'recovered_kernels', 'admitted_kernels', 'bound_kernels'):
        if summary['counts'][field] != len(expected):
            raise ValueError(f'{field}: {summary["counts"]}')
    events = summary['steps']['run']['binding_events']
    if events.get('bound') != (RELOADS + 1) * len(expected):
        raise ValueError(f'every module generation needs a fresh binding: {events}')
    passed = json.loads((work / 'admit/summary.json').read_text())['kernels']
    results = {r['case']: r for k in passed for r in k['results']}
    native = json.loads((work / 'native.json').read_text())
    replay = json.loads((work / 'output.json').read_text())
    if len(native) != len(cases) or len(replay) != len(cases):
        raise ValueError('incomplete replay')
    for case, before, after in zip(cases, native, replay):
        name = case['name']
        sets = results[name]['input_sets']
        if len(sets) != 3 or set(sets.values()) != {'passed'}:
            raise ValueError(f'{name}: admission failed: {sets}')
        if not (name == before['case'] == after['case'] and before['changed']
                and before['buffers'] == after['buffers'] and after['fast_requests'] > 0
                and after['charged_ns'] > 0 and after['realized_ns'] > 0):
            raise ValueError(f'{name}: incorrect result or missing HBF service: {after}')
    rows = [json.loads(line) for line in (work / 'run/pass-manifests.jsonl').read_text().splitlines()]
    hooks = {r['kernel']: r['rewritten_instructions'] for r in rows
             if r['instrumented'] and not r['unsupported_instructions']}
    if set(hooks) != expected or not all(hooks.values()):
        raise ValueError(f'incomplete instrumentation: {hooks}')
    print(len(hooks), 'bound entries,', sum(hooks.values()), 'instrumented sites,',
          len(replay), 'launches with matching results and HBF service')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', type=Path, required=True, help='original vLLM sm_120 cubin member')
    p.add_argument('--clang', required=True)
    p.add_argument('--work', type=Path, required=True)
    args = p.parse_args()
    if hashlib.sha256(args.image.read_bytes()).hexdigest() != MEMBER:
        raise ValueError('not the recorded vLLM sm_120 member')
    cases = [dict(c, image_sha256=MEMBER) for c in
             json.loads((ROOT / 'tests/sass/admission_cases.json').read_text())['cases']
             if c['oracle'] in ('rms_norm_li2', 'fused_add_rms_norm')]
    args.work.mkdir(exist_ok=True, parents=True)
    work = Path(tempfile.mkdtemp(dir=args.work))
    print('artifacts:', work, flush=True)
    config = work / 'cases.json'
    config.write_text(json.dumps({'cases': cases}))
    src = ['#define SEC(n) __attribute__((section(n), used))']
    for i, kernel in enumerate(sorted({c['kernel'] for c in cases})):
        src.append(f'SEC("kprobe/{kernel}") int cuda__lib{i}(void *p) {{ return 0; }}')
    src.append('char LICENSE[] SEC("license") = "GPL";')
    probe = work / 'probe.bpf.o'
    subprocess.run([args.clang, '-target', 'bpf', '-O2', '-g', '-x', 'c', '-c', '-', '-o', probe],
                   input='\n'.join(src), text=True, check=True)
    os.environ['HBFSIM_BPFTIME_PROBE'] = str(probe)
    # The original fused entry uses 1024 threads per block on sm_120.
    os.environ['HBFSIM_NVPTX_MAX_REGISTERS'] = '64'
    cmd = [sys.executable, '-B', ROOT / 'tests/gpu/sass_library_live.py', '--cases', config,
           '--image', args.image, '--reloads', str(RELOADS), '--out']
    subprocess.run([*cmd, work / 'native.json', '--native'], check=True)
    subprocess.run([sys.executable, '-B', ROOT / 'scripts/sass_workflow.py', 'all', '--cases', config,
                    '--work', work, '--', *cmd, work / 'output.json'], check=True)
    verify(work, cases)


if __name__ == '__main__':
    main()
