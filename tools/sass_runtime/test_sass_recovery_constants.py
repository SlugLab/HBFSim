#!/usr/bin/env python3
"""Tests of the constant-bank prefilter of sass_recovery.check_constant_loads.

The lifter turns the global-memory descriptor load (LDCU.64 URn, c[0x0][0x358])
into a placeholder; a later use of URn as data would read that placeholder,
so it must be rejected. ptxas reuses registers, so URn may hold other data
before the descriptor load; a use before it in program order is safe when
the kernel has no backward branch.
"""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sass_recovery import check_constant_loads  # noqa: E402

HEAD = 'code for sm_120\n        Function : k\n'


def dump(*rows):
    return HEAD + ''.join(f'        /*{pc:04x}*/                   {text} ;  /* 0x0 */\n'
                          for pc, text in rows)


class Placeholders(unittest.TestCase):
    def test_register_used_before_the_descriptor_load_is_accepted(self):
        check_constant_loads(dump(
            (0x00, 'S2UR UR4, SR_CTAID.X'),
            (0x10, 'IMAD R7, R7, UR4, R0'),
            (0x20, 'LDCU.64 UR4, c[0x0][0x358]'),
            (0x30, 'LDG.E R2, desc[UR4][R2.64]'),
            (0x40, 'EXIT'),
            (0x50, 'BRA 0x50')), 'k', 'sm_120')

    def test_register_used_as_data_after_the_descriptor_load_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'launch metadata is used as data at PC 0030'):
            check_constant_loads(dump(
                (0x00, 'LDCU.64 UR4, c[0x0][0x358]'),
                (0x10, 'LDG.E R2, desc[UR4][R2.64]'),
                (0x20, 'EXIT'),
                (0x30, 'IADD3 R7, PT, PT, R2, UR4, RZ')), 'k', 'sm_120')

    def test_backward_branch_keeps_the_whole_kernel_rule(self):
        with self.assertRaisesRegex(ValueError, 'launch metadata is used as data at PC 0000'):
            check_constant_loads(dump(
                (0x00, 'IMAD R7, R7, UR4, R0'),
                (0x10, 'LDCU.64 UR4, c[0x0][0x358]'),
                (0x20, 'LDG.E R2, desc[UR4][R2.64]'),
                (0x30, '@P0 BRA 0x0'),
                (0x40, 'EXIT')), 'k', 'sm_120')


if __name__ == '__main__':
    unittest.main()
