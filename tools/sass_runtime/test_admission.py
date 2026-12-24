#!/usr/bin/env python3
"""CPU tests of the recovered-kernel admission tool (no GPU needed)."""

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admission  # noqa: E402


def words(*values):
    return b''.join(struct.pack('<Q', v) for v in values)


class Relocate(unittest.TestCase):
    BUFFERS = [
        {'name': 'input', 'historical_base': '0x7000', 'bytes': 0x100},
        {'name': 'out', 'historical_base': '0x7100', 'bytes': 0x40},
    ]

    def test_pointers_move_with_their_offset_and_scalars_stay(self):
        template = words(0x7000, 0x7010, 0x2a, 0x7120)
        packed, moved = admission.relocate(template, self.BUFFERS, {'input': 0x900000, 'out': 0xA00000})
        self.assertEqual(struct.unpack('<4Q', packed), (0x900000, 0x900010, 0x2a, 0xA00020))
        self.assertEqual([m['buffer'] for m in moved], ['input', 'input', 'out'])

    def test_end_pointer_of_one_buffer_that_is_the_base_of_the_next_goes_to_the_next(self):
        packed, _ = admission.relocate(words(0x7100), self.BUFFERS, {'input': 0x900000, 'out': 0xA00000})
        self.assertEqual(struct.unpack('<Q', packed)[0], 0xA00000)

    def test_end_pointer_without_neighbour_stays_an_end_pointer(self):
        packed, _ = admission.relocate(words(0x7140), self.BUFFERS, {'input': 0x900000, 'out': 0xA00000})
        self.assertEqual(struct.unpack('<Q', packed)[0], 0xA00040)

    def test_overlapping_buffers_are_rejected(self):
        buffers = self.BUFFERS + [{'name': 'alias', 'historical_base': '0x7080', 'bytes': 0x100}]
        with self.assertRaisesRegex(ValueError, 'lies in buffers'):
            admission.relocate(words(0x7090), buffers, {'input': 1, 'out': 2, 'alias': 3})


class Domain(unittest.TestCase):
    def test_domain_masks_pointer_slots_and_keeps_scalars(self):
        template = words(0x7000, 0x2a, 0x7100)
        _, moved = admission.relocate(template, Relocate.BUFFERS, {'input': 0x900000, 'out': 0xA00000})
        domain = admission.launch_domain(template, moved, [8, 1, 1], [256, 1, 1], 0)
        self.assertEqual(domain['pointer_offsets'], [0, 16])
        self.assertEqual(bytes.fromhex(domain['parameters_hex']), words(0, 0x2a, 0))
        self.assertEqual((domain['grid'], domain['block'], domain['shared_bytes']), ([8, 1, 1], [256, 1, 1], 0))


class UnreadBytes(unittest.TestCase):
    """A struct passed by value brings its padding and unused fields along."""
    PTX = '''.visible .entry k(
    .param .u64 out,
    .param .u64 in,
    .param .u32 param2,
    .param .u64 param3,
    .param .u64 param4
)
{
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [in+4];
    @%p1 ld.param.u32 %r2, [param2];
    ld.param.u64 %rd2, [param4];
    ret;
}
'''

    def loaded(self, ptx=None):
        import param_map
        return param_map.loaded_bytes(ptx or self.PTX, 'k')

    def test_loaded_bytes_are_source_offsets_of_the_original_block(self):
        self.assertEqual(sorted(self.loaded()), [*range(0, 8), *range(12, 16), *range(16, 20), *range(32, 40)])

    def test_vector_loads_count_every_element(self):
        ptx = self.PTX.replace('ld.param.u32 %r1, [in+4]', 'ld.param.v2.u32 {%r1, %r3}, [in]')
        self.assertLessEqual(set(range(8, 16)), self.loaded(ptx))

    def test_any_other_use_of_a_parameter_counts_as_reading_all_of_it(self):
        ptx = self.PTX.replace('    ret;', '    mov.b64 %rd9, param3;\n    ret;')
        self.assertLessEqual(set(range(24, 32)), self.loaded(ptx))

    def test_ignored_ranges_leave_out_read_bytes_and_pointers(self):
        # 40 bytes; the word at 20 and the slot at 24 are read by nobody, 8..12 is half of a read slot
        self.assertEqual(admission.unread_ranges([(0, 40)], self.loaded(), []), [[8, 4], [20, 12]])
        self.assertEqual(admission.unread_ranges([(0, 40)], self.loaded(), [24]), [[8, 4], [20, 4]])

    def test_holes_between_parameters_are_not_part_of_a_launch(self):
        self.assertEqual(admission.unread_ranges([(0, 8), (12, 4), (16, 4), (24, 8), (32, 8)], self.loaded(), []), [[24, 8]])

    def test_scramble_changes_every_ignored_byte_and_no_other(self):
        packed = bytes(range(40))
        changed = admission.scramble(packed, [[8, 4], [20, 12]], 3)
        differs = {i for i in range(40) if changed[i] != packed[i]}
        self.assertEqual(differs, {*range(8, 12), *range(20, 32)})

    def test_domain_lists_the_ignored_bytes_and_zeroes_them(self):
        domain = admission.launch_domain(words(0x7000, 0x77d8 << 32 | 5), [], [1, 1, 1], [1, 1, 1], 0, [[12, 4]])
        self.assertEqual(domain['ignored_ranges'], [[12, 4]])
        self.assertEqual(bytes.fromhex(domain['parameters_hex']), words(0x7000, 5))
        self.assertNotIn('ignored_ranges', admission.launch_domain(words(1), [], [1, 1, 1], [1, 1, 1], 0))


class Decision(unittest.TestCase):
    def test_accepted_lift_with_equal_bytes_is_admitted(self):
        self.assertEqual(admission.decide(0, [], 'passed'), (True, 'lifter accepted; byte-equal'))

    def test_semantic_proof_and_domain_reasons_are_answered_by_the_byte_test(self):
        admitted, why = admission.decide(1, ['REQUIRES_SEMANTIC_PROOF', 'DOMAIN_RESTRICTED_REQUIRED'], 'passed')
        self.assertTrue(admitted, why)

    def test_unsupported_instruction_is_never_admitted(self):
        admitted, why = admission.decide(1, ['REQUIRES_SEMANTIC_PROOF', 'UPSTREAM_UNSUPPORTED'], 'passed')
        self.assertFalse(admitted)
        self.assertIn('UPSTREAM_UNSUPPORTED', why)

    def test_byte_difference_is_never_admitted(self):
        self.assertFalse(admission.decide(0, [], 'failed')[0])


class NumericalAdmission(unittest.TestCase):
    def test_diagnostic_failure_is_not_lost_when_lifter_returns_zero(self):
        self.assertFalse(admission.decide(0, ['UPSTREAM_UNSUPPORTED'], 'passed')[0])
        self.assertFalse(admission.decide(1, [], 'passed')[0])

    def test_only_declared_outputs_can_tolerate_one_bf16_ulp(self):
        raw = b'\x80\x3f'
        close = b'\x81\x3f'
        self.assertTrue(admission.bf16_close(raw, close, 1))
        self.assertFalse(admission.bf16_close(raw, b'\x82\x3f', 1))
        self.assertFalse(admission.bf16_close(b'\x7f\x7f', b'\x80\x7f', 1))
        self.assertFalse(admission.bf16_close(raw, close, 0))

    def test_tolerance_excludes_guards_and_other_buffers(self):
        guard = bytes([admission.GUARD_FILL]) * admission.GUARD_BYTES
        initial = {'out': bytes(2), 'input': b'\x80\x3f'}
        expected = dict.fromkeys(initial, guard + initial['input'] + guard)
        changed = guard + b'\x81\x3f' + guard
        policy = {'bf16_output_ulps': {'out': 1}}
        errors, names = admission.compare_buffers(policy, initial, expected, dict.fromkeys(initial, changed))
        self.assertEqual(([e['buffer'] for e in errors], names), (['input'], ['out']))
        with self.assertRaisesRegex(ValueError, 'guard'):
            admission.compare_buffers(policy, initial, expected, dict(expected, out=changed[:-1] + b'X'))

    def test_one_ulp_does_not_cover_a_skipped_write(self):
        guard = bytes([admission.GUARD_FILL]) * admission.GUARD_BYTES
        initial = {'x': struct.pack('<HH', 0, 0x3f80)}
        data = lambda y: {'x': guard + struct.pack('<HH', 2, y) + guard}
        with self.assertRaisesRegex(ValueError, 'write'):
            admission.compare_buffers({'bf16_output_ulps': {'x': 1}}, initial,
                                      data(0x3f81), data(0x3f80))

    def test_partial_rewrite_is_not_an_admission_candidate(self):
        import recorded_recovery
        entry = {'kernel': 'rms', 'recovered_ptx_sha256': 'abcd'}
        manifest = {'module_id': 'ptx:sha256:abcd', 'kernel': 'rms', 'instrumented': True,
                    'rewritten_instructions': 3, 'unsupported_instructions': 0,
                    'unsupported_parameters': []}
        self.assertTrue(recorded_recovery.complete_rewrite(entry, manifest))
        self.assertFalse(recorded_recovery.complete_rewrite(entry, dict(manifest, unsupported_instructions=1)))
        self.assertFalse(recorded_recovery.complete_rewrite(entry, dict(manifest, module_id='ptx:sha256:bad')))


class Arguments(unittest.TestCase):
    def test_split_aggregate_receives_the_same_bytes(self):
        packed = bytes(range(16))
        whole = admission.slice_arguments(packed, [(0, 16)])
        split = admission.slice_arguments(packed, [(0, 8), (8, 4), (12, 4)])
        self.assertEqual(b''.join(split), whole[0])

    def test_recovered_parameter_outside_the_original_bytes_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            admission.slice_arguments(bytes(8), [(0, 8), (8, 4)])


class Compare(unittest.TestCase):
    def test_equal_buffers(self):
        self.assertIsNone(admission.first_difference(b'abc', b'abc'))

    def test_first_differing_byte_and_count(self):
        self.assertEqual(admission.first_difference(b'\x00\x01\x02\x03', b'\x00\x09\x02\x07'),
                         (1, 1, 9, 2))


class Inputs(unittest.TestCase):
    def test_same_seed_same_bytes_other_seed_other_bytes(self):
        a = admission.fill_bytes({'kind': 'bf16'}, 1, 'x', 4096)
        self.assertEqual(a, admission.fill_bytes({'kind': 'bf16'}, 1, 'x', 4096))
        self.assertNotEqual(a, admission.fill_bytes({'kind': 'bf16'}, 2, 'x', 4096))

    def test_bf16_values_are_finite_and_bounded(self):
        data = admission.fill_bytes({'kind': 'bf16'}, 7, 'w', 8192)
        for i in range(0, len(data), 2):
            bits = struct.unpack_from('<H', data, i)[0]
            value = struct.unpack('<f', struct.pack('<I', bits << 16))[0]
            self.assertTrue(2.0 ** -7 <= abs(value) < 8.0, value)

    def test_integer_range(self):
        data = admission.fill_bytes({'kind': 'int64_range', 'low': 3, 'high': 9}, 1, 'i', 800)
        values = struct.unpack('<100q', data)
        self.assertTrue(all(3 <= v < 9 for v in values))


class Placement(unittest.TestCase):
    GRAN = 2 << 20

    def test_plain_buffer_has_guards_inside_the_mapping(self):
        size = 1000
        reserve = admission.reservation_bytes(size, self.GRAN, False)
        base, start, length = admission.placement(0x7f0000000000, reserve, size, self.GRAN, False)
        self.assertLessEqual(start, base - admission.GUARD_BYTES)
        self.assertGreaterEqual(start + length, base + size + admission.GUARD_BYTES)

    def test_straddling_buffer_contains_a_4gib_boundary(self):
        for size in (64, 4096, 3 << 20, 600 << 20):
            start = 0x7f0000200000
            reserve = admission.reservation_bytes(size, self.GRAN, True)
            base, mstart, length = admission.placement(start, reserve, size, self.GRAN, True)
            self.assertNotEqual(base // admission.FOUR_GIB, (base + size - 1) // admission.FOUR_GIB, size)
            self.assertEqual(base % (256 if size >= 512 else 16), 0)
            self.assertLessEqual(mstart, base - admission.GUARD_BYTES)
            self.assertGreaterEqual(mstart + length, base + size + admission.GUARD_BYTES)
            self.assertLessEqual(mstart + length, start + reserve)


class Record(unittest.TestCase):
    # recovered-variants.json as tools/sass_runtime/instrument.py writes it:
    # entries are keyed by 'kernel' and 'recovered_ptx_sha256'.
    def variants(self, tmp):
        path = Path(tmp) / 'recovered-variants.json'
        path.write_text(json.dumps({'schema': 'hbfsim.sass_recovered_variants.v1', 'variants': [
            {'kernel': 'k', 'recovered_ptx_sha256': 'aa', 'source_image_sha256': 'cc'},
            {'kernel': 'k', 'recovered_ptx_sha256': 'bb', 'source_image_sha256': 'cc'}]}))
        return path

    def result(self, status, **extra):
        return dict({'schema': admission.RESULT_SCHEMA, 'kernel': 'k', 'recovered_ptx_sha256': 'bb',
                     'image_sha256': 'cc', 'status': status, 'case': 'c',
                     'domain': {'grid': [1, 1, 1]}, 'parameter_byte_map': [{'source_offset': 0, 'bytes': 8}],
                     'input_sets': [{'name': 'seed1', 'seed': 1, 'status': status}]}, **extra)

    def test_passed_result_admits_its_domain(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.variants(tmp)
            self.assertEqual(admission.record_results(path, [self.result('passed')]), 1)
            written = json.loads(path.read_text())['variants']
        self.assertNotIn('admission', written[0])
        self.assertEqual(written[1]['admission']['status'], 'passed')
        self.assertEqual(written[1]['admission']['domains'], [{'grid': [1, 1, 1]}])
        self.assertEqual(written[1]['admission']['parameter_byte_map'], [{'source_offset': 0, 'bytes': 8}])

    def test_unsupported_lifter_reason_is_not_admitted_even_with_equal_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.variants(tmp)
            admission.record_results(path, [self.result('passed', lifter_rc=1,
                                                        lifter_reason_codes=['UPSTREAM_UNSUPPORTED'])])
            entry = json.loads(path.read_text())['variants'][1]
        self.assertEqual(entry['admission']['status'], 'failed')
        self.assertEqual(entry['admission']['domains'], [])


if __name__ == '__main__':
    unittest.main()
