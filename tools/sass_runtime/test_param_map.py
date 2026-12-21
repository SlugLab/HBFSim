#!/usr/bin/env python3
"""Tests of the parameter byte map between an original launch and a recovered entry."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import param_map  # noqa: E402

LIFTED = '''.visible .entry k(
    .param .u64 out,
    .param .u64 in,
    .param .u64 param2,
    .param .u64 param3,
    .param .u64 param4,
    .param .u64 param5,
    .param .u64 param6,
    .param .u64 param7,
    .param .u32 param8,
    .param .u32 param9
)
{
    ret;
}
'''

NATIVE = '''.visible .entry k(
    .param .u64 k_param_0,
    .param .u32 k_param_1,
    .param .align 8 .b8 k_param_2[24]
)
{ ret; }
'''


class LaunchABI(unittest.TestCase):
    def test_aggregate_keeps_mapped_fields_but_never_reads_padding(self):
        ptx = '.entry k(.param .u64 out, .param .u64 in, .param .u64 param2) {}'
        self.assertEqual(param_map.restore_layout(ptx, 'k', [(0, 32)]), ptx)
        self.assertEqual(param_map.restore_layout(ptx, 'k', [(0, 16), (16, 4), (20, 4)]), ptx)
        with self.assertRaises(ValueError):
            param_map.restore_layout(ptx, 'k', [(0, 16), (20, 4)])

    def test_omitted_scalar_between_two_used_slots(self):
        ptx = '.entry k(.param .u64 out, .param .u32 param1, .param .u32 param2) {}'
        layout = [(0, 8), (8, 4), (12, 4), (16, 4)]
        fixed = param_map.restore_layout(ptx, 'k', layout)
        self.assertEqual([(v['source_offset'], v['bytes']) for v in param_map.byte_map(fixed, 'k')], layout)
        with self.assertRaises(ValueError):
            param_map.restore_layout(ptx, 'k', [(0, 8), (8, 8)])


class ByteMap(unittest.TestCase):
    def test_lifted_slots_take_the_bytes_of_their_constant_bank_slot(self):
        # The lifter names a parameter after the 8-byte constant-bank slot it
        # reads; PTX packs two u32 parameters 4 bytes apart, so param9 sits at
        # 0x44 in the recovered entry but reads the original bytes at 0x48.
        rows = param_map.byte_map(LIFTED, 'k')
        self.assertEqual(rows[0], {'recovered_index': 0, 'recovered_offset': 0, 'source_offset': 0, 'bytes': 8})
        self.assertEqual(rows[8], {'recovered_index': 8, 'recovered_offset': 0x40, 'source_offset': 0x40, 'bytes': 4})
        self.assertEqual(rows[9], {'recovered_index': 9, 'recovered_offset': 0x44, 'source_offset': 0x48, 'bytes': 4})

    def test_other_names_keep_their_declared_offset(self):
        rows = param_map.byte_map(NATIVE, 'k')
        self.assertEqual([(r['source_offset'], r['bytes']) for r in rows], [(0, 8), (8, 4), (16, 24)])

    def test_arguments_follow_the_map(self):
        packed = bytes(range(0x4c))
        args = param_map.arguments(packed, param_map.byte_map(LIFTED, 'k'))
        self.assertEqual(args[9], packed[0x48:0x4c])

    def test_map_beyond_the_original_block_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            param_map.arguments(bytes(0x48), param_map.byte_map(LIFTED, 'k'))

    def test_missing_entry_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'no entry'):
            param_map.byte_map(LIFTED, 'other')


class PointerAnnotation(unittest.TestCase):
    def test_slots_that_held_pointers_become_global_pointers(self):
        out = param_map.annotate_pointers(LIFTED, 'k', {0, 56})
        self.assertIn('.param .u64 .ptr .global .align 1 out,', out)
        self.assertIn('.param .u64 .ptr .global .align 1 param7,', out)
        self.assertIn('.param .u64 in,', out)
        self.assertIn('.param .u32 param8,', out)
        # The layout, and so the byte map, is unchanged.
        self.assertEqual(param_map.byte_map(out, 'k'), param_map.byte_map(LIFTED, 'k'))

    def test_a_u32_slot_is_never_a_pointer(self):
        with self.assertRaisesRegex(ValueError, 'not a 64-bit parameter'):
            param_map.annotate_pointers(LIFTED, 'k', {0x40})


if __name__ == '__main__':
    unittest.main()
