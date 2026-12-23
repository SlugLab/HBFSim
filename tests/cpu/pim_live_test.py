import unittest
from hbfpim import Client
class Live(unittest.TestCase):
 def test_actual(self):
    rows=[list(range(8))]*2
    for n in (1,8):
        c=Client(n)
        c.issue(0,rows)
        self.assertEqual(c.last['media_bytes'],8*3*2048*384*2)
        self.assertEqual(c.last['collective_bytes'],(n-1)*8*2*2048)
        self.assertEqual(c.last['local_bytes'],c.last['media_bytes'])
        self.assertEqual(c.last['wire_bytes'],2*(8192+32))
        self.assertGreater(c.last['ready_ns'],0)
        for bad in ([[1]*8],[list(range(7))],[list(range(121,129))]):
            with self.assertRaises(ValueError):c.issue(0,bad)
 def test_broker(self):
    from hbfpim import Broker, VERSION
    from concurrent.futures import ThreadPoolExecutor
    rows=[list(range(8))]
    broker=Broker('merge',.2)
    with ThreadPoolExecutor(2) as e:
        a,b=list(e.map(broker.dispatch,[[VERSION,j,0,0,rows] for j in (0,1)]))
    self.assertEqual(a['seq'],b['seq'])
    self.assertEqual(a['unique'],8)
    self.assertEqual(a["queue_ns"],0)
    self.assertEqual(a['ops'],2*8*6*2048*384)
    self.assertEqual(a['finish_ns'],b['finish_ns'])
    for bad in [['wrong',0,0,0,rows],[VERSION,0,0,1,rows]]:
        with self.assertRaises(ValueError):broker.dispatch(bad)
    self.assertFalse(broker.pending)
 def test_wire(self):
    c=Client(8,tensor=True)
    c.issue(0,[list(range(8))])
    self.assertEqual(c.last['wire_bytes'],6*2048+48)
    self.assertGreater(c.last['ready_ns'],c.last['pool_ns'])
    c.close()
    with self.assertRaises(ValueError):c.issue(0,[list(range(8))])
if __name__=='__main__':unittest.main()
