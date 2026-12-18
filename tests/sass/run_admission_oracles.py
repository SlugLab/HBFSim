#!/usr/bin/env python3
"""Run the admission test on the oracle kernels (GPU).

For every case of admission_cases.json: lift the kernel's SASS listing named by
the oracle entry of lifter_oracles.json with the built lifter, then run
tools/sass_runtime/admission.py (one process per case, so a fault of one
recovered kernel does not stop the others) against the case's original module
image. A kernel is admitted only if every input set produced byte-equal buffers
and the lifter either accepted it or gave only reasons the admission test
answers (admission.decide); the admission holds for the tested launch domain. Oracle entries without a recorded
launch are listed as not run.

Run: flock <gpu lock> python3 tests/sass/run_admission_oracles.py --lifter L --ptxas P --out-dir D
with HBFSIM_SASS_ORACLE_RESEARCH_ROOT (and HBFSIM_SASS_ORACLE_GEMVX_ROOT) set.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOOL = ROOT / 'tools' / 'sass_runtime' / 'admission.py'
sys.path.insert(0, str(TOOL.parent))
import admission  # noqa: E402


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lift(lifter, source, kernel, out):
    out.mkdir(parents=True, exist_ok=True)
    for name in ('candidate.ptx', 'quarantine.ptx', 'diagnostics.json'):
        (out / name).unlink(missing_ok=True)  # the lifter never overwrites (exit 3)
    argv = [lifter, '--input', str(source), '--kernel', kernel, '--sm', 'sm_120',
            '--ptx-out', str(out / 'candidate.ptx'), '--diagnostics-out', str(out / 'diagnostics.json'),
            '--quarantine-out', str(out / 'quarantine.ptx')]
    result = subprocess.run(argv, capture_output=True, text=True)
    for name in ('candidate.ptx', 'quarantine.ptx'):
        if (out / name).is_file():
            return result.returncode, out / name, result.stderr.strip()[-400:]
    return result.returncode, None, result.stderr.strip()[-400:]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lifter', required=True)
    parser.add_argument('--ptxas', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--case', action='append', help='run only these cases')
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    oracles = json.loads((HERE / 'lifter_oracles.json').read_text())
    cases = json.loads((HERE / 'admission_cases.json').read_text())
    by_oracle = {}
    for c in cases['cases']:
        by_oracle.setdefault(c['oracle'], []).append(c)
    summary = {'schema': 'hbfsim.sass_admission_oracles.v1', 'lifter_sha256': sha256(args.lifter), 'kernels': []}
    for entry in oracles['entries']:
        row = {'name': entry['name'], 'kernel': entry['kernel']}
        summary['kernels'].append(row)
        root = os.environ.get(oracles['roots'][entry['root']])
        selected = by_oracle.get(entry['name'])
        if not selected:
            row.update(status='not_run', reason='no recorded launch (parameter bytes) for this kernel')
            continue
        if args.case and entry['name'] not in args.case:
            row.update(status='not_run', reason='not selected')
            continue
        image_root = os.environ.get(cases['roots'][selected[0]['image']['root']])
        if not root or not image_root:
            row.update(status='not_run', reason='oracle or image root not set')
            continue
        work = out_dir / entry['name']
        rc, ptx, err = lift(args.lifter, Path(root) / entry['input'], entry['kernel'], work)
        row.update(lifter_rc=rc, lifter_stderr_tail=err)
        if ptx is None:
            row.update(status='failed', reason='lifter wrote no PTX')
            continue
        row.update(recovered_ptx=ptx.name, recovered_ptx_sha256=sha256(ptx))
        diagnostics = work / 'diagnostics.json'
        codes = ([x['code'] for x in json.loads(diagnostics.read_text()).get('reasons', [])]
                 if diagnostics.is_file() else [])
        row['lifter_reason_codes'] = sorted(set(codes))
        row['cases'] = []
        for case in selected:
            case_file = work / f"{case['name']}.case.json"
            case_file.write_text(json.dumps(case))
            result_file = work / f"{case['name']}.admission.json"
            result_file.unlink(missing_ok=True)
            run = subprocess.run([sys.executable, '-B', str(TOOL), 'run', '--case', str(case_file),
                                  '--image', str(Path(image_root) / case['image']['path']),
                                  '--ptx', str(ptx), '--ptxas', args.ptxas, '--out', str(result_file)],
                                 capture_output=True, text=True)
            crow = {'case': case['name']}
            row['cases'].append(crow)
            if not result_file.is_file():
                crow.update(admission='error', reason=f'admission tool exited {run.returncode}: '
                            f'{run.stderr.strip()[-600:]}')
                continue
            result = json.loads(result_file.read_text())
            crow['admission'] = result['status']
            for key in ('reason', 'ptxas_errors', 'domain'):
                if key in result:
                    crow[key] = result[key]
            crow['input_sets'] = [{k: s[k] for k in ('name', 'status', 'reason', 'first_difference',
                                                      'changed_buffers', 'straddles') if k in s}
                                  for s in result['input_sets']]
            crow['admitted'], crow['decision'] = admission.decide(rc, codes, result['status'])
        row['admitted_domains'] = [c['domain'] for c in row['cases'] if c.get('admitted')]
        row['admitted'] = bool(row['admitted_domains'])
        row['decision'] = '; '.join(f"{c['case']}: {c.get('decision', c.get('reason'))}" for c in row['cases'])
        row['status'] = 'admitted' if row['admitted'] else 'not_admitted'
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    for row in summary['kernels']:
        line = f"{row['name']}: {row['status']}"
        if 'lifter_rc' in row:
            line += f" lifter_rc={row['lifter_rc']} lifter_reasons={row.get('lifter_reason_codes')}"
        if row.get('reason'):
            line += f" ({row['reason']})"
        if row.get('decision'):
            line += f" [{row['decision']}]"
        print(line)
        for c in row.get('cases', []):
            print(f"  case {c['case']}: admission={c.get('admission')} {c.get('reason', '')}")
            for s in c.get('input_sets', []):
                print(f"    {s['name']}: {s['status']} changed={s.get('changed_buffers')} "
                      f"first_difference={s.get('first_difference')} {s.get('reason', '')}")
            for e in c.get('ptxas_errors', []):
                print('    ptxas:', e)
    admitted = sum(1 for r in summary['kernels'] if r.get('admitted'))
    print(f"recovered={sum(1 for r in summary['kernels'] if r.get('recovered_ptx'))} "
          f"admitted={admitted} of {len(summary['kernels'])} oracle kernels")
    return 0


if __name__ == '__main__':
    sys.exit(main())
