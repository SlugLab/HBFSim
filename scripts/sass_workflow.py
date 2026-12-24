#!/usr/bin/env python3
"""One command from a program whose kernels ship without PTX to a timed run.

  scripts/sass_workflow.py all --work DIR [--cases CASES.json] -- program [args ...]

Steps (each is also a subcommand, run in this order):
  discover  run the program under scripts/run_with_bpftime.sh with
            HBFSIM_SASS_DISCOVERY_DIR=DIR/discovery: the agent saves every
            module image without PTX as <sha256>.bin and lists the kernels
            looked up and launched without a binding in discovery.jsonl.
  recover   for recorded cases, recover each observed entry separately.
            Without cases, run instrument.py --runtime-out on every saved
            image: the lifter recovers PTX, the HBF pass checks it, and the
            runtime files (recovered PTX, recovered-variants.json) are written.
  admit     run tools/sass_runtime/admission.py for every recovered kernel
            that has a recorded launch in CASES.json (the format of
            tests/sass/admission_cases.json; a case names the kernel and,
            optionally, image_sha256): original kernel from the saved image,
            recovered kernel from its PTX, exact comparison unless a BF16
            output explicitly permits one ULP. Run under the GPU lock.
  stage     collect the recovered PTX files and one recovered-variants.json
            with the admission results in DIR/stage.
  run       run the program with HBFSIM_ENABLE_SASS_LIFTER=1 and
            HBFSIM_SASS_RECOVERED_MANIFEST=DIR/stage/recovered-variants.json;
            the agent binds every admitted kernel at its first lookup.

Every step writes DIR/<step>/summary.json; 'all' prints the counts of
kernels discovered, recovered, admitted and bound, and the modeled launches.
The environment of scripts/run_with_bpftime.sh (HBFSIM_BUILD_DIR,
HBFSIM_BPFTIME_BUILD_DIR, HBFSIM_BPFTIME_PROBE, ...) is passed through.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'tools' / 'sass_runtime'
sys.path.insert(0, str(RUNTIME))
import admission  # noqa: E402
import param_map  # noqa: E402

# run_with_bpftime.sh exits 70 when the run produced no modeled launch, which
# is the expected outcome of a discovery run of a program without PTX.
NO_ACTIVATION = 70


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_summary(directory, summary):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True) + '\n')
    return summary


def coverage_counts(path):
    rows = read_jsonl(path)
    return {'decisions': len(rows), 'modeled_launches': sum(1 for r in rows if r.get('modeled')),
            'refused_launches': sum(1 for r in rows if r.get('allowed') is False)}


def run_program(work, step, command, extra_env):
    out = work / step
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(extra_env)
    env['HBFSIM_COVERAGE_PATH'] = str(out / 'coverage.jsonl')
    env['HBFSIM_PASS_MANIFEST_PATH'] = str(out / 'pass-manifests.jsonl')
    with open(out / 'program.log', 'w') as log:
        result = subprocess.run([str(ROOT / 'scripts' / 'run_with_bpftime.sh'), '--', *command],
                                env=env, stdout=log, stderr=subprocess.STDOUT)
    return result.returncode, out


def discover(work, command):
    discovery = work / 'discovery'
    if discovery.exists():
        shutil.rmtree(discovery)
    rc, out = run_program(work, 'discover', command, {
        'HBFSIM_ENABLE_SASS_LIFTER': '0', 'HBFSIM_SASS_DISCOVERY_DIR': str(discovery)})
    lines = read_jsonl(discovery / 'discovery.jsonl')
    images = sorted({l['image_sha256'] for l in lines if l.get('event') == 'module'})
    kernels = sorted({(l['kernel'], l['image_sha256']) for l in lines if l.get('event') == 'function'})
    unmodeled = sorted({(l['kernel'], l['image_sha256']) for l in lines if l.get('event') == 'unmodeled_launch'})
    return write_summary(out, {
        'program_exit': rc, 'program_ok': rc in (0, NO_ACTIVATION), 'images': images,
        'kernels': [list(k) for k in kernels], 'unmodeled_launches': [list(k) for k in unmodeled],
        'coverage': coverage_counts(out / 'coverage.jsonl')})


def recover(work, build_dir, cases_path=None, ptxas='ptxas'):
    cases = json.loads(Path(cases_path).read_text())['cases'] if cases_path else []
    seen = {(r['image_sha256'], r['kernel']) for r in read_jsonl(work / 'discovery/discovery.jsonl')
            if r.get('event') in ('function', 'unmodeled_launch')}
    out = work / 'recover'
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = []
    for image in sorted((work / 'discovery').glob('*.bin')):
        sha = image.stem
        target = out / sha
        target.mkdir()
        if cases and seen:
            import recorded_recovery
            selected = {c['kernel'] for c in cases if c.get('image_sha256', sha) == sha
                        and (sha, c['kernel']) in seen}
            if selected:
                rows.append(recorded_recovery.recover(image, target, build_dir, selected, ptxas))
            continue
        env = dict(os.environ, HBFSIM_BUILD_DIR=str(build_dir))
        result = subprocess.run([sys.executable, '-B', str(RUNTIME / 'instrument.py'), str(image),
                                 '-o', str(target / 'instrumented'), '--runtime-out', str(target / 'runtime')],
                                env=env, capture_output=True, text=True)
        variants = target / 'runtime' / 'recovered-variants.json'
        row = {'image_sha256': sha, 'exit': result.returncode,
               'message': (result.stderr or result.stdout).strip().splitlines()[-1:] }
        if result.returncode == 0 and variants.is_file():
            row['kernels'] = [v['kernel'] for v in json.loads(variants.read_text())['variants']]
        rows.append(row)
    return write_summary(out, {'images': rows,
                               'recovered_kernels': sum(len(r.get('kernels', [])) for r in rows)})


def annotate_variant(runtime, variant, cases):
    """Declare the parameters that held device pointers in the recorded launches as .ptr .global.

    The lifter loads 64-bit parameters as two u32 halves, so the HBF pass
    reports every parameter of a recovered kernel as a scalar and the launch
    gate treats its pointer arguments as opaque (unmodeled). The pointer slots
    are the ones the admission test relocates. The annotated module is written
    next to the lifted one and becomes the variant's recovered PTX, so the
    admission test runs on exactly the module that is bound.
    """
    offsets = set()
    for case in cases:
        bases = {b['name']: (index + 1) << 40 for index, b in enumerate(case['buffers'])}
        _, moved = admission.relocate(bytes.fromhex(case['parameters_hex']), case['buffers'], bases)
        offsets |= {m['offset'] for m in moved}
    source = runtime / variant['recovered_ptx']
    if offsets:  # an unused struct field can hold a stale pointer
        loaded = param_map.loaded_bytes(source.read_text(), variant['kernel'])
        offsets = {o for o in offsets if loaded.intersection(range(o, o + 8))}
    if not offsets:
        return variant
    text = param_map.annotate_pointers(source.read_text(), variant['kernel'], offsets)
    if text == source.read_text():
        return variant
    data = text.encode()
    digest = hashlib.sha256(data).hexdigest()
    (runtime / f'{digest}.recovered.ptx').write_bytes(data)
    variant = dict(variant, recovered_ptx=f'{digest}.recovered.ptx', recovered_ptx_sha256=digest,
                   lifted_ptx_sha256=variant.get('lifted_ptx_sha256', variant['recovered_ptx_sha256']),
                   pointer_parameter_offsets=sorted(offsets))
    return variant


def admit(work, cases_path, ptxas, build_dir):
    out = work / 'admit'
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cases = json.loads(Path(cases_path).read_text())['cases'] if cases_path else []
    rows = []
    for variants_path in sorted((work / 'recover').glob('*/runtime/recovered-variants.json')):
        runtime = variants_path.parent
        image = work / 'discovery' / (runtime.parent.name + '.bin')
        results = []
        manifest = json.loads(variants_path.read_text())
        for index, variant in enumerate(manifest['variants']):
            selected = [c for c in cases if c['kernel'] == variant['kernel']
                        and c.get('image_sha256', variant['source_image_sha256']) == variant['source_image_sha256']]
            variant.pop('admission', None)
            variant = manifest['variants'][index] = annotate_variant(runtime, variant, selected)
            variants_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
            row = {'kernel': variant['kernel'], 'image_sha256': variant['source_image_sha256'],
                   'cases': len(selected)}
            rows.append(row)
            if selected:
                import recorded_recovery
                try:
                    recorded_recovery.check_rewrite(runtime, variant, build_dir,
                                                    out / f'{runtime.parent.name}-{index}.pass.json')
                except (ValueError, OSError) as error:
                    row['errors'] = [str(error)]
                    continue
            for case in selected:
                case_file = out / f"{case['name']}.case.json"
                result_file = out / f"{case['name']}.admission.json"
                case_file.write_text(json.dumps(case))
                run = subprocess.run([sys.executable, '-B', str(RUNTIME / 'admission.py'), 'run',
                                      '--case', str(case_file), '--image', str(image),
                                      '--ptx', str(runtime / variant['recovered_ptx']),
                                      '--ptxas', ptxas, '--out', str(result_file)],
                                     capture_output=True, text=True)
                if not result_file.is_file():
                    row.setdefault('errors', []).append(run.stderr.strip()[-400:])
                    continue
                result = json.loads(result_file.read_text())
                result['case'] = case['name']
                results.append(result)
                row.setdefault('results', []).append(
                    {'case': case['name'], 'status': result['status'],
                     'input_sets': {s['name']: s['status'] for s in result['input_sets']}})
        if results:
            admission.record_results(variants_path, results)
        for variant in json.loads(variants_path.read_text())['variants']:
            for row in rows:
                if (row['kernel'], row['image_sha256']) == (variant['kernel'], variant['source_image_sha256']):
                    row['admitted'] = variant.get('admission', {}).get('status') == 'passed'
    return write_summary(out, {'kernels': rows, 'admitted_kernels': sum(1 for r in rows if r.get('admitted'))})


def stage(work):
    out = work / 'stage'
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    staged = []
    for variants_path in sorted((work / 'recover').glob('*/runtime/recovered-variants.json')):
        for variant in json.loads(variants_path.read_text())['variants']:
            source = variants_path.parent / variant['recovered_ptx']
            if sha256(source) != variant['recovered_ptx_sha256']:
                raise ValueError(f'{source}: recovered PTX changed since recovery')
            shutil.copyfile(source, out / variant['recovered_ptx'])
            staged.append(variant)
    (out / 'recovered-variants.json').write_text(json.dumps(
        {'schema': 'hbfsim.sass_recovered_variants.v1', 'variants': staged}, indent=2, sort_keys=True) + '\n')
    return write_summary(out, {'variants': len(staged), 'admitted': sum(
        1 for v in staged if v.get('admission', {}).get('status') == 'passed')})


def timed_run(work, command):
    manifest = work / 'stage' / 'recovered-variants.json'
    (work / 'stage' / 'bindings.jsonl').unlink(missing_ok=True)
    discovery = work / 'run-discovery'
    if discovery.exists():
        shutil.rmtree(discovery)
    rc, out = run_program(work, 'run', command, {
        'HBFSIM_ENABLE_SASS_LIFTER': '1', 'HBFSIM_SASS_RECOVERED_MANIFEST': str(manifest),
        'HBFSIM_SASS_DISCOVERY_DIR': str(discovery)})
    bindings = read_jsonl(work / 'stage' / 'bindings.jsonl')
    events = {}
    for b in bindings:
        events[b['event']] = events.get(b['event'], 0) + 1
    unmodeled = [l for l in read_jsonl(discovery / 'discovery.jsonl') if l.get('event') == 'unmodeled_launch']
    return write_summary(out, {
        'program_exit': rc, 'binding_events': events,
        'bound_kernels': sorted({(b['kernel'], b['image_sha256']) for b in bindings if b['event'] == 'bound'}),
        'unmodeled_discovered_launches': [[l['kernel'], l['image_sha256']] for l in unmodeled],
        'coverage': coverage_counts(out / 'coverage.jsonl')})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=['discover', 'recover', 'admit', 'stage', 'run', 'all'])
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--cases', type=Path, help='recorded launches for the admission test')
    parser.add_argument('--build-dir', type=Path,
                        default=Path(os.environ.get('HBFSIM_BUILD_DIR', ROOT / 'build')))
    parser.add_argument('--ptxas', default=os.environ.get('HBFSIM_PTXAS', 'ptxas'))
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[argv.index('--') + 1:] if '--' in argv else []
    args = parser.parse_args(argv[:argv.index('--')] if '--' in argv else argv)
    if args.step in ('discover', 'run', 'all') and not command:
        parser.error('the program to run follows --')
    work = args.work.absolute()
    work.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('HBFSIM_BUILD_DIR', str(args.build_dir.absolute()))
    steps = ['discover', 'recover', 'admit', 'stage', 'run'] if args.step == 'all' else [args.step]
    report = {}
    for step in steps:
        if step == 'discover':
            report[step] = discover(work, command)
        elif step == 'recover':
            report[step] = recover(work, args.build_dir.absolute(), args.cases, args.ptxas)
        elif step == 'admit':
            report[step] = admit(work, args.cases, args.ptxas, args.build_dir.absolute())
        elif step == 'stage':
            report[step] = stage(work)
        else:
            report[step] = timed_run(work, command)
    counts = {
        'discovered_kernels': len(report['discover']['kernels']) if 'discover' in report else None,
        'recovered_kernels': report['recover']['recovered_kernels'] if 'recover' in report else None,
        'admitted_kernels': report['admit']['admitted_kernels'] if 'admit' in report else None,
        'bound_kernels': len(report['run']['bound_kernels']) if 'run' in report else None,
        'modeled_launches': report['run']['coverage']['modeled_launches'] if 'run' in report else None,
    }
    print(json.dumps({'steps': steps, 'counts': counts}, sort_keys=True))
    (work / 'workflow-summary.json').write_text(json.dumps({'counts': counts, 'steps': report},
                                                           indent=1, sort_keys=True) + '\n')
    failed = (('discover' in report and not report['discover']['program_ok']) or
              ('run' in report and report['run']['program_exit'] != 0))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
