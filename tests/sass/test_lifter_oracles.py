#!/usr/bin/env python3
"""Check the SASS lifter against recovered-PTX oracles of real vendor kernels.

Each entry of lifter_oracles.json names a SASS listing, a kernel and the
SHA-256 of the PTX that an earlier lifter wrote for it. The listings are not
in the repository; every root is given by the environment variable named in
the file, and an entry whose root is missing is skipped with that reason.

An entry whose "status" is "differs" is a known difference from the oracle:
its reason names every differing site class, and the test then requires the
pinned current_ptx_sha256 instead, so any change of the output fails, and an
entry that starts to reproduce the oracle fails until it is marked so.

Every entry is lifted twice. "strict" pins the --strict run (exact lowering
or rejection): lifter_status and rejected_rows, the addresses of the rows the
lifter reports as unsupported. "best_effort" pins the default run, in which a
row without an exact lowering gets an approximate one: lifter_status
(RECOVERED_EXACT, RECOVERED_APPROXIMATE or REJECTED), exact_rows,
rejected_rows (rows without any lowering), approximate_rows (address, kind
numerical or structural, class lowering or synchronization, for every row
lowered approximately), kernel_level_approximations (domain restrictions of
kernel-specific paths) and the ptxas result. The ptxas used is HBFSIM_PTXAS,
else ptxas on PATH; without one the ptxas pin is not checked and the report
must say NOT_RUN.

These pins are a change detector: they cannot tell a correct lowering from a
wrong one. The lowerings themselves are checked against ptxas in
sass/lifter/tests/ptxas_roundtrip.rs.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / 'lifter_oracles.json'
ENTRY = re.compile(r'\.entry\s+([A-Za-z_$][\w$.]*)')
LIFTER = os.environ.get('HBFSIM_SASS_LIFTER', '')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def body_instructions(ptx):
    """Count instruction lines inside the entry body (labels, comments, declarations excluded)."""
    start = ptx.find('{', ENTRY.search(ptx).end()) if ENTRY.search(ptx) else -1
    if start < 0:
        return 0
    count = 0
    for line in ptx[start + 1:].splitlines():
        text = line.split('//', 1)[0].strip()
        if (not text or text in {'{', '}'} or text.endswith(':')
                or text.startswith(('.reg', '.shared', '.local', '.param'))):
            continue
        count += 1
    return count


PTXAS = os.environ.get('HBFSIM_PTXAS') or shutil.which('ptxas') or ''


def lift(lifter, source, kernel, sm, scratch, strict):
    out = Path(scratch)
    argv = [lifter, '--input', str(source), '--kernel', kernel, '--sm', sm,
            '--ptx-out', str(out / 'candidate.ptx'),
            '--diagnostics-out', str(out / 'diagnostics.json'),
            '--quarantine-out', str(out / 'quarantine.ptx'),
            '--ptxas', PTXAS or 'off'] + (['--strict'] if strict else [])
    env = {k: v for k, v in os.environ.items() if k != 'HBFSIM_SASS_LIFTER_STRICT'}
    result = subprocess.run(argv, capture_output=True, text=True, env=env)
    report = json.loads((out / 'diagnostics.json').read_text()) if (out / 'diagnostics.json').is_file() else {}
    for name in ('candidate.ptx', 'quarantine.ptx'):
        if (out / name).is_file():
            return result.returncode, out / name, report
    raise AssertionError(f'lifter wrote no PTX (rc {result.returncode}): {result.stderr.strip()[-400:]}')


RESULTS = []


def make_test(entry, roots):
    def test(self):
        variable = roots[entry['root']]
        root = os.environ.get(variable)
        if not root:
            self.skipTest(f'{variable} is not set')
        source = Path(root) / entry['input']
        if not source.is_file():
            self.skipTest(f'{source} is absent')
        self.assertEqual(sha256(source), entry['input_sha256'], f'{source}: not the oracle input')
        if not LIFTER or not Path(LIFTER).is_file():
            self.fail('HBFSIM_SASS_LIFTER does not name the built lifter')
        runs = {}
        for mode in ('strict', 'best_effort'):
            with tempfile.TemporaryDirectory() as scratch:
                rc, ptx, report = lift(LIFTER, source, entry['kernel'], entry.get('sm', 'sm_120'), scratch,
                                       mode == 'strict')
                if entry['name'].startswith('cutlass_bf16_') and mode == 'best_effort':
                    self.assertIn('cvta.to.shared.u64', ptx.read_text())
                    self.assertNotIn(' ld.u32 ', ptx.read_text())
                if entry['name'] == 'embedding_index_select_small' and mode == 'best_effort':
                    self.assertIn("call.uni __assertfail,", ptx.read_text(),
                                  "the indirect tensor bounds assertion must survive lifting")
                runs[mode] = (rc, sha256(ptx), body_instructions(ptx.read_text()), report)
        rc, digest, count, diagnostics = runs['strict']
        RESULTS.append((entry['name'], digest == entry['ptx_sha256'], digest, rc, count,
                        entry.get('status', 'reproduces')))
        strict = entry['strict']
        self.assertGreater(count, 0, f"{entry['name']}: recovered entry has an empty body")
        self.assertEqual(diagnostics.get('status'), strict['lifter_status'], f"{entry['name']}: --strict status changed")
        self.assertEqual([hex(d['address']) for d in diagnostics.get('upstream_diagnostics', [])], strict['rejected_rows'],
                         f"{entry['name']}: the rows --strict rejects changed; update the manifest after checking them")
        best = entry['best_effort']
        _, best_digest, best_count, report = runs['best_effort']
        self.assertGreater(best_count, 0, f"{entry['name']}: best-effort entry has an empty body")
        self.assertEqual(report.get('policy'), 'best_effort')
        self.assertEqual(report.get('status'), best['lifter_status'], f"{entry['name']}: best-effort status changed")
        self.assertEqual(report.get('exact_rows'), best['exact_rows'], f"{entry['name']}: exact row count changed")
        self.assertEqual([hex(d['address']) for d in report.get('upstream_diagnostics', [])], best['rejected_rows'],
                         f"{entry['name']}: rows without any lowering changed")
        rows = [[hex(a['address']), a['kind'], a['class']] for a in report.get('approximations', [])
                if a['address'] is not None]
        self.assertEqual(rows, best['approximate_rows'],
                         f"{entry['name']}: approximate rows or their kinds changed; update the manifest after checking them")
        self.assertEqual(sum(a['address'] is None for a in report.get('approximations', [])),
                         best['kernel_level_approximations'])
        if PTXAS:
            self.assertEqual(report['ptxas']['status'], best['ptxas'], f"{entry['name']}: ptxas result changed")
        else:
            self.assertEqual(report['ptxas']['status'], 'NOT_RUN')
        self.assertEqual(best_digest, best['current_ptx_sha256'], f"{entry['name']}: best-effort PTX changed")
        if entry.get('status') == 'differs':
            self.assertEqual(digest, strict['current_ptx_sha256'],
                             f"{entry['name']}: output changed from the pinned current PTX; "
                             f"re-check it against the oracle and update the manifest")
            self.assertNotEqual(digest, entry['ptx_sha256'],
                                f"{entry['name']}: now reproduces the oracle; mark it 'reproduces'")
        else:
            self.assertEqual(digest, entry['ptx_sha256'],
                             f"{entry['name']}: recovered PTX differs from the oracle "
                             f"(produced by {entry['produced_by']})")
    if entry.get('status') == 'differs':
        test.__doc__ = f"known difference from the oracle: {entry['reason']}"
    return test


class LifterOracles(unittest.TestCase):
    pass


def load():
    manifest = json.loads(MANIFEST.read_text())
    if manifest.get('schema') != 'hbfsim.sass_lifter_oracles.v2':
        raise ValueError('unexpected oracle manifest schema')
    for entry in manifest['entries']:
        setattr(LifterOracles, 'test_' + entry['name'], make_test(entry, manifest['roots']))


load()


def report():
    for name, ok, digest, rc, count, status in sorted(RESULTS):
        print(f"oracle {name}: {'REPRODUCED' if ok else 'DIFFERS'} sha256={digest[:16]} "
              f"lifter_rc={rc} body_instructions={count} expected={status}", file=sys.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lifter', help='built hbfsim_sass_recovery_diagnostic')
    args, rest = parser.parse_known_args()
    if args.lifter:
        LIFTER = str(Path(args.lifter).absolute())
    program = unittest.main(argv=[sys.argv[0]] + rest, exit=False, verbosity=2)
    report()
    sys.exit(0 if program.result.wasSuccessful() else 1)