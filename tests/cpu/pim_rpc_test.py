import unittest,socket
from pim_tensor import read_exact,header,parse
class Protocol(unittest.TestCase):
 def test_short(self):
    a,b=socket.socketpair()
    b.close()
    with a:
        a.settimeout(.01)
        with self.assertRaises((EOFError,OSError)):read_exact(a,10)
 def test_bad(self):
    for h in (['other',0,0,1],['other',0,99,0],header(1,47,4097)):
        with self.assertRaises(ValueError):parse(h,0)
if __name__=='__main__':unittest.main()
