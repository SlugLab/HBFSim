"""Compare the assembled result of recovered IADD3 against a known constant store."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from inline_sass import repair_flat_addresses, splice_inline
from sass_recovery import SassRecovery


HEADER = '.version 8.8\n.target sm_120\n.address_size 64\n'
KERNEL = HEADER + """.visible .entry result(.param .u64 output)
{
    .reg .b64 %addr;
    .reg .b32 %a, %b, %c;
    .reg .pred %p;
    ld.param.u64 %addr, [output];
    mov.b32 %a, 1;
    mov.b32 %b, 2;
    mov.b32 %c, 4;
    setp.ne.u32 %p, %a, %b;
INSERT
    st.global.u32 [%addr], %c;
    ret;
}
"""


def listing(instructions):
    rows = ''.join(f'/*{16*i:04x}*/ {instruction};\n' for i, instruction in enumerate(instructions))
    return 'code for sm_120\nFunction : result\n' + rows


class LiftedArithmetic(unittest.TestCase):
    def setUp(self):
        self.lifter = shutil.which(os.environ.get('HBFSIM_SASS_LIFTER', 'hbfsim_sass_recovery_diagnostic'))
        self.ptxas = shutil.which('ptxas')
        self.cuobjdump = shutil.which('cuobjdump')
        if not self.lifter:
            self.skipTest('requires the built SASS recovery diagnostic')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.recover = SassRecovery(self.lifter, self.root)

    def machine_instructions(self, ptx):
        if not self.ptxas or not self.cuobjdump:
            self.skipTest('requires CUDA ptxas and cuobjdump for sm_120')
        source = self.root / 'input.ptx'
        cubin = self.root / 'result.cubin'
        source.write_text(ptx)
        subprocess.run([self.ptxas, '-arch=sm_120', source, '-o', cubin], check=True, capture_output=True)
        sass = subprocess.check_output([self.cuobjdump, '--dump-sass', cubin], text=True)
        rows = re.findall(r'^\s*/\*[\da-f]+\*/\s+(.+?;)\s*/\*', sass, re.M)
        self.assertTrue(any(row.startswith('STG') for row in rows))
        return rows

    def test_original_words_and_predicate_in_mixed_kernel(self):
        for guard, expected in [('', 7), ('@P0 ', 7), ('@!P0 ', 4)]:
            with self.subTest(guard=guard):
                bindings = ('P0=%p,' if guard else '') + 'R1=%a,R2=%b,R5=%c'
                block = f'.sass_begin in({bindings}) out(R5=%c)\n{guard}IADD3 R5, PT, PT, R1, R2, R5;\n.sass_end'
                stitched, _ = splice_inline(KERNEL.replace('INSERT', block), 'sm_120', self.recover.lift)
                reference = KERNEL.replace('INSERT', f'    mov.b32 %c, {expected};')
                self.assertEqual(self.machine_instructions(stitched), self.machine_instructions(reference))

    def test_repeated_and_negated_source_aliases(self):
        cases = [('IADD3 R5, PT, PT, -R5, R5, R5', 'R5', 4),
                 ('UIADD3 UR5, UPT, UPT, UR5, UR5, UR5', 'UR5', 12)]
        for op, reg, expected in cases:
            with self.subTest(op=op):
                block = f'.sass_begin in({reg}=%c) out({reg}=%c)\n{op};\n.sass_end'
                stitched, _ = splice_inline(KERNEL.replace('INSERT', block), 'sm_120', self.recover.lift)
                reference = KERNEL.replace('INSERT', f'    mov.b32 %c, {expected};')
                self.assertEqual(self.machine_instructions(stitched), self.machine_instructions(reference))

    def test_alias_in_whole_kernel(self):
        dump = listing(['LDC.64 R8, c[0x0][0x380]', 'MOV R1, 1', 'MOV R2, 2', 'MOV R5, 4',
                        'IADD3 R5, PT, PT, R1, R2, R5', 'STG.E [R8.64], R5', 'EXIT'])
        recovered = repair_flat_addresses(self.recover.lift(dump, 'result', 'sm_120'), dump)
        reference = KERNEL.replace('INSERT', '    mov.b32 %c, 7;')
        self.assertEqual(self.machine_instructions(recovered), self.machine_instructions(reference))

    def test_unsupported_carries_are_rejected(self):
        for op in ['IADD3 R5, P0, PT, R1, R2, RZ', 'IADD3.X R5, R1, R2, RZ, P0, PT']:
            with self.subTest(op=op), self.assertRaises(ValueError):
                self.recover.lift(listing([op, 'EXIT']), 'result', 'sm_120')
