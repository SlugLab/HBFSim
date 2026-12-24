#!/usr/bin/env python3
"""CPU test of scripts/sass_workflow.py recover, admit and stage.

A cubin assembled by ptxas from tests/gpu/sass_cubin_only_kernel.ptx stands
for an image the discovery run saved. recover must produce runtime files for
its kernel; admit without a recorded launch must admit nothing; stage must
copy the recovered PTX and write recovered-variants.json with no kernel
admitted. Needs the built lifter and HBF pass plugin (HBFSIM_BUILD_DIR) and
ptxas on PATH; no GPU.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / 'scripts' / 'sass_workflow.py'
KERNEL = ROOT / 'tests' / 'gpu' / 'sass_cubin_only_kernel.ptx'


class WorkflowSteps(unittest.TestCase):
    def test_recover_admit_stage_on_a_saved_cubin(self):
        build = os.environ.get('HBFSIM_BUILD_DIR')
        ptxas = shutil.which('ptxas')
        if not build or ptxas is None:
            self.fail('HBFSIM_BUILD_DIR and ptxas on PATH are required')
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            discovery = work / 'discovery'
            discovery.mkdir()
            cubin = work / 'k.cubin'
            subprocess.run([ptxas, '-arch=sm_120', str(KERNEL), '-o', str(cubin)], check=True)
            sha = hashlib.sha256(cubin.read_bytes()).hexdigest()
            shutil.copyfile(cubin, discovery / f'{sha}.bin')

            def step(name):
                result = subprocess.run([sys.executable, '-B', str(WORKFLOW), name, '--work', str(work),
                                         '--build-dir', build], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return json.loads((work / name / 'summary.json').read_text())

            recovered = step('recover')
            self.assertEqual(recovered['recovered_kernels'], 1, recovered)
            self.assertEqual(recovered['images'][0]['kernels'], ['hbfsim_cubin_copy'])
            admitted = step('admit')
            self.assertEqual(admitted['admitted_kernels'], 0)
            self.assertEqual(admitted['kernels'][0]['cases'], 0)
            staged = step('stage')
            self.assertEqual((staged['variants'], staged['admitted']), (1, 0))
            variants = json.loads((work / 'stage' / 'recovered-variants.json').read_text())['variants']
            self.assertEqual(variants[0]['source_image_sha256'], sha)
            ptx = work / 'stage' / variants[0]['recovered_ptx']
            self.assertEqual(hashlib.sha256(ptx.read_bytes()).hexdigest(), variants[0]['recovered_ptx_sha256'])
            self.assertNotIn('admission', variants[0])


class PointerParameters(unittest.TestCase):
    def test_parameters_that_held_pointers_are_declared_global_pointers(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        import sass_workflow
        ptx = (".version 8.7\n.target sm_120\n.address_size 64\n"
               ".visible .entry k(\n    .param .u64 out,\n    .param .u64 in,\n    .param .u32 param2\n)\n{\n"
               "    ld.param.u64 %rd1, [out];\n    ld.param.u32 %r1, [in];\n    ld.param.u32 %r2, [in+4];\n    ret;\n}\n")
        digest = hashlib.sha256(ptx.encode()).hexdigest()
        case = {'kernel': 'k', 'parameters_hex': (0x7000).to_bytes(8, 'little').hex()
                + (0x9000).to_bytes(8, 'little').hex() + (5).to_bytes(4, 'little').hex(),
                'buffers': [{'name': 'a', 'historical_base': '0x7000', 'bytes': 16},
                            {'name': 'b', 'historical_base': '0x9000', 'bytes': 16}]}
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            (runtime / f'{digest}.recovered.ptx').write_text(ptx)
            variant = {'kernel': 'k', 'recovered_ptx': f'{digest}.recovered.ptx', 'recovered_ptx_sha256': digest}
            out = sass_workflow.annotate_variant(runtime, variant, [case])
            text = (runtime / out['recovered_ptx']).read_text()
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), out['recovered_ptx_sha256'])
        self.assertEqual(out['lifted_ptx_sha256'], digest)
        self.assertEqual(out['pointer_parameter_offsets'], [0, 8])
        self.assertIn('.param .u64 .ptr .global .align 1 out,', text)
        self.assertIn('.param .u64 .ptr .global .align 1 in,', text)
        self.assertIn('.param .u32 param2', text)


if __name__ == '__main__':
    unittest.main()
