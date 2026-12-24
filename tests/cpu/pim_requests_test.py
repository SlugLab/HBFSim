import io, json, pathlib, sys, unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'experiments/pim_pool'))
import mooncake_requests as m

def request(ms, blocks, output=5, tokens=None):
    return {'timestamp': ms, 'input_length': tokens or 512 * len(blocks), 'output_length': output, 'hash_ids': blocks}

class Convert(unittest.TestCase):
    def test_parent_is_the_longest_match(self):
        out = m.convert([request(0, [1, 2, 3]), request(3000, [1, 2, 9, 10]), request(6000, [1, 2, 3, 4]),
                         request(9000, [1, 2, 9, 11])])
        self.assertEqual([r[3] for r in out], [-1, 0, 0, 1])

    def test_the_most_recent_holder_wins(self):
        out = m.convert([request(0, [1, 2]), request(3000, [1, 2]), request(6000, [1, 2])])
        self.assertEqual([r[3] for r in out], [-1, 0, 1])

    def test_one_common_block_is_a_shared_system_prompt(self):
        out = m.convert([request(0, [0, 1]), request(3000, [0, 2])])
        self.assertEqual([r[3] for r in out], [-1, -1])

    def test_requests_of_one_stamp_are_spread_to_the_next(self):
        out = m.convert([request(0, [i, 100 + i]) for i in range(3)] + [request(3000, [7, 8]), request(9000, [9, 10])])
        self.assertEqual([r[0] for r in out], [0, 1000000, 2000000, 3000000, 9000000])
        # No spreading across a gap in the recording.
        out = m.convert([request(0, [1, 2]), request(0, [3, 4]), request(60000, [5, 6])])
        self.assertEqual([r[0] for r in out], [0, 1500000, 60000000])

    def test_output_length_is_kept_and_at_least_one(self):
        out = m.convert([request(0, [1, 2], 0), request(0, [3, 4], 2000)])
        self.assertEqual([r[2] for r in out], [1, 2000])
        self.assertEqual([r[1] for r in out], [1024, 1024])

    def test_order_and_rounding(self):
        out = m.convert([request(6001, [5, 6]), request(2999, [1, 2]), request(3000, [3, 4])])
        self.assertEqual([r[0] for r in out], [3000000, 4500000, 6000000])

    def test_bad_lines(self):
        for bad in ('{"timestamp": 0}', 'x', '{"timestamp": -1, "input_length": 1, "output_length": 1, "hash_ids": []}', ''):
            with self.assertRaises(ValueError):
                m.load(io.StringIO(bad))
        good = json.dumps(request(0, [1, 2]))
        self.assertEqual(len(m.load(io.StringIO(good + '\n\n' + good))), 2)

if __name__ == '__main__':
    unittest.main()
