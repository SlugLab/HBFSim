"""instrument.py --runtime-out writes the files the runtime needs for recovered kernels."""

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
ROOT = HERE.parents[1]
ENTRY = HERE / 'instrument.py'
EXAMPLE = HERE / 'examples' / 'mixed-increment.ptx'
PARAMETER_KINDS = {'scalar', 'pointer', 'opaque_aggregate'}

# One whole kernel recovered from a SASS listing; its only parameter is read
# from the sm_120 parameter bank at c[0x0][0x380].
SASS_COPY = """code for sm_120
        Function : copy_word
        /*0000*/                   LDC.64 R2, c[0x0][0x380] ;
        /*0010*/                   LDG.E R4, desc[UR4][R2.64] ;
        /*0020*/                   STG.E desc[UR4][R2.64+0x4], R4 ;
        /*0030*/                   EXIT ;
"""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check_manifest_line(test, record, module_id, kernel):
    # The launch gate reads these fields (module_manifest_from_json).
    test.assertEqual(record['module_id'], module_id)
    test.assertEqual(record['kernel'], kernel)
    test.assertIs(record['instrumented'], True)
    test.assertIs(record['cubin_only'], False)
    test.assertEqual(record['ptx_target'], 'sm_120')
    test.assertGreater(record['rewritten_instructions'], 0)
    for parameter in record['parameters']:
        test.assertEqual(set(parameter), {'index', 'offset', 'width', 'kind'})
        test.assertIn(parameter['kind'], PARAMETER_KINDS)


class RuntimeOut(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = Path(os.environ.get('HBFSIM_BUILD_DIR', ROOT / 'build'))
        cls.ptxpass = build / 'src/ptxpass_hbf/ptxpass_hbf'
        cls.plugin = build / 'libptxpass_hbf.so'
        cls.lifter = shutil.which(os.environ.get('HBFSIM_SASS_LIFTER', 'hbfsim_sass_recovery_diagnostic'))
        cls.ptxas = shutil.which('ptxas')
        missing = [str(p) for p in (cls.ptxpass, cls.plugin) if not p.is_file()]
        if missing or not cls.lifter or not cls.ptxas:
            raise unittest.SkipTest(f'requires HBFSIM_BUILD_DIR with the pass and plugin, '
                                    f'the lifter and ptxas (missing: {missing})')

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def run_tool(self, source, *extra):
        argv = [sys.executable, '-B', str(ENTRY), str(source), '-o', str(self.tmp / 'out'),
                '--ptxpass', str(self.ptxpass), '--lifter', self.lifter, '--ptxas', self.ptxas,
                '--pass-library', str(self.plugin), *extra]
        return subprocess.run(argv, capture_output=True, text=True)

    def runtime_files(self, directory):
        names = sorted(p.name for p in directory.iterdir())
        modules = [n for n in names if n.endswith('.recovered.ptx')]
        self.assertEqual(sorted(set(names) - set(modules)), ['pass-manifests.jsonl', 'recovered-variants.json'])
        self.assertEqual(len(modules), 1, names)
        module = directory / modules[0]
        digest = modules[0].removesuffix('.recovered.ptx')
        self.assertEqual(digest, sha256(module.read_bytes()))
        manifests = [json.loads(line) for line in (directory / 'pass-manifests.jsonl').read_text().splitlines()]
        variants = json.loads((directory / 'recovered-variants.json').read_text())
        self.assertEqual(variants['schema'], 'hbfsim.sass_recovered_variants.v1')
        return module, digest, manifests, variants

    def test_inline_sass_module(self):
        runtime = self.tmp / 'runtime'
        result = self.run_tool(EXAMPLE, '--runtime-out', str(runtime))
        self.assertEqual(result.returncode, 0, result.stderr)
        module, digest, manifests, variants = self.runtime_files(runtime)
        self.assertEqual(module.read_text(), (self.tmp / 'out' / 'stitched.ptx').read_text())
        self.assertEqual(len(manifests), 1)
        check_manifest_line(self, manifests[0], 'ptx:sha256:' + digest, 'increment')
        [variant] = variants['variants']
        self.assertEqual(variant['kernel'], 'increment')
        self.assertEqual(variant['recovery'], 'inline_sass')
        self.assertEqual(variant['source_image_sha256'], sha256(EXAMPLE.read_bytes()))
        self.assertEqual(variant['recovered_ptx_sha256'], digest)
        self.assertEqual(variant['lifter_sha256'], sha256(Path(self.lifter).read_bytes()))
        # The entry keeps its native PTX parameter list.
        self.assertEqual(variant['parameter_layout'],
                         {'original': [{'index': 0, 'offset': 0, 'size': 8}],
                          'recovered': [{'index': 0, 'offset': 0, 'size': 8}],
                          'map': [[0, 0]], 'checked_against_binary': False})

    def test_whole_kernel_from_sass_listing(self):
        source = self.tmp / 'copy.sass'
        source.write_text(SASS_COPY)
        runtime = self.tmp / 'runtime'
        result = self.run_tool(source, '--runtime-out', str(runtime))
        self.assertEqual(result.returncode, 0, result.stderr)
        module, digest, manifests, variants = self.runtime_files(runtime)
        check_manifest_line(self, manifests[0], 'ptx:sha256:' + digest, 'copy_word')
        [variant] = variants['variants']
        self.assertEqual(variant['recovery'], 'sass')
        self.assertEqual(variant['source_image_sha256'], sha256(SASS_COPY.encode()))
        layout = variant['parameter_layout']
        # A text listing carries no launch ABI: the original layout is unknown.
        self.assertIsNone(layout['original'])
        self.assertEqual(layout['recovered'], [{'index': 0, 'offset': 0, 'size': 8}])
        self.assertIsNone(layout['map'])
        self.assertIs(layout['checked_against_binary'], False)

    def test_whole_kernel_from_cubin_checks_the_launch_abi(self):
        cuobjdump = shutil.which('cuobjdump')
        if not cuobjdump:
            self.skipTest('requires cuobjdump')
        source = self.tmp / 'copy.ptx'
        source.write_text('.version 8.7\n.target sm_120\n.address_size 64\n'
                          '.visible .entry copy_pair(.param .u64 buf, .param .u32 n)\n{\n'
                          '    .reg .b64 %rd<2>;\n    .reg .b32 %r<3>;\n'
                          '    ld.param.u64 %rd1, [buf];\n    ld.param.u32 %r2, [n];\n'
                          '    ld.global.u32 %r1, [%rd1];\n    add.u32 %r1, %r1, %r2;\n'
                          '    st.global.u32 [%rd1+4], %r1;\n    ret;\n}\n')
        cubin = self.tmp / 'copy.cubin'
        subprocess.run([self.ptxas, '-arch=sm_120', str(source), '-o', str(cubin)], check=True)
        runtime = self.tmp / 'runtime'
        result = self.run_tool(cubin, '--cuobjdump', cuobjdump, '--runtime-out', str(runtime))
        self.assertEqual(result.returncode, 0, result.stderr)
        module, digest, manifests, variants = self.runtime_files(runtime)
        check_manifest_line(self, manifests[0], 'ptx:sha256:' + digest, 'copy_pair')
        [variant] = variants['variants']
        self.assertEqual(variant['recovery'], 'sass')
        self.assertEqual(variant['source_image_sha256'], sha256(cubin.read_bytes()))
        expected = [{'index': 0, 'offset': 0, 'size': 8}, {'index': 1, 'offset': 8, 'size': 4}]
        self.assertEqual(variant['parameter_layout'],
                         {'original': expected, 'recovered': expected,
                          'map': [[0, 0], [1, 1]], 'checked_against_binary': True})

    def test_runtime_out_must_be_new(self):
        runtime = self.tmp / 'runtime'
        runtime.mkdir()
        result = self.run_tool(EXAMPLE, '--runtime-out', str(runtime))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('already exists', result.stderr)
        self.assertFalse((self.tmp / 'out').exists())


if __name__ == '__main__':
    unittest.main()
