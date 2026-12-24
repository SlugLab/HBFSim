import csv, io, os, pathlib, random, subprocess, tempfile, unittest

BIN = os.environ['PIM_CLUSTER']

class Cli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        d = pathlib.Path(cls.dir.name)
        rng = random.Random(2312)
        cls.files = [str(d / x) for x in ('routes.csv', 'timing.csv', 'requests.csv')]
        with open(cls.files[0], 'w') as f:
            f.write('step,layer,row,' + ','.join(f'e{i}' for i in range(8)) + '\n')
            for layer in range(48):
                for row in range(16):
                    f.write(','.join(map(str, [0, layer, row] + rng.sample(range(128), 8))) + '\n')
        with open(cls.files[1], 'w') as f:
            f.write('batch,attn_ns,half_ns,full_ns\n1,100000,40000,60000\n128,300000,400000,700000\n')
        with open(cls.files[2], 'w') as f:
            f.write('arrival_us,input,output,parent\n')
            for i in range(60):
                f.write(f'{i * 20000},100,{1 + i % 30},{i - 7 if i % 3 == 0 and i > 7 else -1}\n')

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def call(self, *options, files=None):
        return subprocess.run([BIN, *(files or self.files), *options], capture_output=True, text=True)

    def row(self, *options):
        r = self.call(*options)
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = list(csv.DictReader(io.StringIO(r.stdout)))
        self.assertEqual(len(rows), 1)
        return rows[0]

    def test_same_input_same_output(self):
        o = ('hosts=2', 'stacks=3', 'seconds=1.5', 'warm=0.2', 'jitter=0.05')
        self.assertEqual(self.call(*o).stdout, self.call(*o).stdout)

    def test_arms_and_units(self):
        load = ('hosts=4', 'seconds=1.5', 'warm=0', 'dispatch=sticky')
        pool = self.row('mode=pool', 'stacks=8', *load)
        self.assertEqual((pool['mode'], pool['eighths'], pool['dispatch']), ('pool', '64', 'sticky'))
        self.assertEqual(self.row('mode=pool', 'eighths=64', *load), pool)
        self.assertEqual(self.row('mode=pool', 'eighths=64', 'gang=2', *load), pool)
        self.assertEqual(self.row('mode=pool', 'eighths=512', 'unit=64', *load), pool)
        self.assertEqual(self.row('mode=pool', 'eighths=68', 'unit=64', *load)['eighths'], '8.5')
        own = self.row('mode=own', 'stacks=2', *load)
        self.assertEqual(own['eighths'], '64')
        pair = self.row('mode=own', 'stacks=2', 'share=2', *load)
        self.assertEqual(pair['eighths'], '32')
        gpu = self.row('mode=gpu', *load)
        self.assertEqual((gpu['eighths'], gpu['read_gbs'], gpu['wire_gbs']), ('0', '0', '0'))
        for r in (pool, own, gpu):
            self.assertEqual(int(r['arrived']), 60)
            self.assertEqual(int(r['finished']) + int(r['running']) + int(r['waiting']), 60)
            self.assertLessEqual(int(r['p50_ns']), int(r['p99_ns']))

    def test_new_options_are_off_by_default(self):
        load = ('hosts=4', 'stacks=2', 'mode=own', 'share=2', 'seconds=1.5', 'warm=0', 'dispatch=sticky')
        plain = self.row(*load)
        self.assertEqual(self.row(*load, 'parts=1', 'cables=0', 'spill=0'), plain)
        self.assertNotEqual(self.row(*load, 'spill=1'), plain)
        box = ('hosts=2', 'share=2', 'stacks=64', 'mode=own', 'constant=1', 'steps=4', 'warm=0',
               'own_link=85000000000', 'own_rtt=100000')
        self.assertLess(int(self.row(*box, 'cables=1')['p99_ns']), int(self.row(*box)['p99_ns']))
        load = ('hosts=1', 'mode=own', 'constant=64', 'steps=2', 'warm=0')
        self.assertEqual(self.row(*load, 'tr=4000'), self.row(*load))
        self.assertLess(int(self.row(*load, 'tr=1')['p50_ns']), int(self.row(*load)['p50_ns']))
        busy = ('hosts=2', 'stacks=1', 'mode=own', 'constant=64', 'steps=4', 'warm=0')  # the board is the bottleneck
        self.assertLess(int(self.row(*busy, 'parts=3')['p50_ns']), int(self.row(*busy)['p50_ns']))

    def test_overlap_report(self):
        rows = list(csv.DictReader(io.StringIO(self.call('mode=overlap').stdout)))
        self.assertEqual(rows[0]['batch'], '1')
        self.assertEqual(float(rows[0]['drawn']), 8)
        self.assertEqual(float(rows[0]['recorded']), 8)

    def test_bad_input(self):
        for bad in ('mode=fast', 'hosts=0', 'hosts=two', 'hosts=-1', 'speed=3', 'hosts', 'stacks=0',
                    'dispatch=any', 'shape=any', 'warm=9', 'rate=0', 'rate=nan', 'width=100', 'block=5', 'cap=1000',
                    'parts=0', 'cables=2', 'spill=-1'):
            with self.subTest(bad):
                r = self.call('seconds=1', 'warm=0', bad)
                self.assertEqual(r.returncode, 2, bad)
                self.assertTrue(r.stderr)
                self.assertEqual(r.stdout, '')
        for i in range(3):
            files = list(self.files)
            files[i] = files[(i + 1) % 3]
            self.assertEqual(self.call(files=files).returncode, 2)
            files[i] = '/nonexistent'
            self.assertEqual(self.call(files=files).returncode, 2)

if __name__ == '__main__':
    unittest.main()
