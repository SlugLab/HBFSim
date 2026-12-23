"""Online HBFSim expert commands for the Qwen3-30B-A3B profile."""
import ctypes as ct
import os
from pathlib import Path

U=ct.c_uint64
names='ready_ns media_bytes ops wire_bytes collective_bytes local_bytes unique queue_ns pool_ns local_ns gather_ns reduced_ns local_ops'.split()
def check(layer,rows):
    if type(layer)!=int or not 0<=layer<48 or not 0<len(rows)<=4096:
        raise ValueError('invalid command shape')
    for row in rows:
        if len(row)!=8 or any(type(e)!=int or not 0<=e<128 for e in row) or len(set(row))!=8:
            raise ValueError('invalid route')
class Client:
    def __init__(self,ranks=1,block=64,stacks=8,link=85000000000,ops=1500000000000,tensor=False):
        lib=self.lib=ct.CDLL(os.getenv('HBFPIM_LIB',str(Path(__file__).with_name('libhbfpim.so'))))
        lib.pim_create.argtypes=[U]*6
        lib.pim_create.restype=ct.c_void_p
        lib.pim_submit.argtypes=[ct.c_void_p,U,U,ct.POINTER(ct.c_uint),ct.POINTER(U)]
        lib.pim_close.argtypes=[ct.c_void_p]
        lib.pim_close.restype=None
        self.handle=lib.pim_create(ranks,block,stacks,link,ops,int(tensor))
        if not self.handle:raise ValueError('invalid configuration')
    def issue(self,layer,rows):
        check(layer,rows)
        ids=(ct.c_uint*(len(rows)*8))(*(x for row in rows for x in row))
        a=(U*len(names))()
        if self.lib.pim_submit(self.handle,layer,len(rows),ids,a):raise ValueError('command rejected')
        self.last=dict(zip(names,a))
        return self.last['pool_ns']
    def close(self):
        if getattr(self,'handle',None):
            self.lib.pim_close(self.handle)
            self.handle=None
    __del__=close

# Loopback-only, length-limited messages. No process memory addresses or pickle.
import json, socket, socketserver, threading, time, sys
VERSION='qwen3-ad44e777:bf16:384:v1'
def connect(port):
    s=socket.create_connection(('127.0.0.1',port),60)
    s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    return s

def line(f):
    data=f.readline(256*1024)
    if not data.endswith(b'\n'): raise EOFError('closed or oversized command')
    return json.loads(data)

def send(s,obj):
    s.sendall(json.dumps(obj,separators=(',',':')).encode()+b'\n')

class Remote:
    def __init__(self,port,host_id):
        self.s=connect(port)
        self.f=self.s.makefile('rb')
        self.host=host_id
    def issue(self,step,layer,ids):
        check(layer,ids)
        send(self.s,[VERSION,self.host,step,layer,ids])
        reply=line(self.f)
        if 'error' in reply:raise ValueError(reply['error'])
        return reply
    def close(self):
        self.f.close()
        self.s.close()

class Broker:
    def __init__(self,mode,timeout=55):
        if mode not in ('merge','fifo'):raise ValueError('mode')
        self.mode=mode
        self.timeout=timeout
        self.pool=Client()
        self.fn=self.pool.lib.pim_remote
        self.fn.argtypes=[ct.c_void_p,U,U,U,ct.POINTER(ct.c_uint),ct.POINTER(U)]
        self.fn.restype=ct.c_int
        self.cv=threading.Condition()
        self.seq=0
        self.pending={}
        self.origin=time.monotonic_ns()
    def dispatch(self,command):
        version,host,step,layer,rows=command
        if version!=VERSION or type(host)!=int or host not in (0,1) or type(step)!=int or step<0:
            raise ValueError('version or identity')
        check(layer,rows)
        with self.cv:
            arrival=time.monotonic_ns()-self.origin
            key=(version,step,layer)
            other=None
            if self.mode=='merge':
                if key not in self.pending:
                    slot=[host,rows,None]
                    self.pending[key]=slot
                    if not self.cv.wait_for(lambda:slot[2] is not None,self.timeout):
                        self.pending.pop(key,None)
                        raise ValueError('peer timeout')
                    r=slot[2].copy()
                    r.update(arrival_ns=arrival,ready_ns=r['finish_ns']-arrival)
                    return r
                other=self.pending[key]
                if host==other[0] or len(other[1])+len(rows)>4096:raise ValueError('incompatible peer')
                self.pending.pop(key)
                rows=other[1]+rows
            ids=(ct.c_uint*(8*len(rows)))(*(i for row in rows for i in row))
            out=(U*len(names))()
            if self.fn(self.pool.handle,arrival,layer,len(rows),ids,out):raise ValueError('pool')
            r=dict(zip(names,out))
            self.seq+=1
            r.update(seq=self.seq,paired=int(bool(other)),arrival_ns=arrival,finish_ns=arrival+r['pool_ns'])
            if other is not None:
                other[2]=r
                self.cv.notify_all()
            return r

class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(60)
        try:
            while True:
                try: result=self.server.broker.dispatch(line(self.rfile))
                except (ValueError,TypeError) as error:result={'error':str(error)}
                send(self.request,result)
        except (EOFError,OSError):return

def server(port,mode):
    srv=socketserver.ThreadingTCPServer(('127.0.0.1',port),Handler)
    srv.daemon_threads=True
    srv.broker=Broker(mode)
    return srv
if __name__=='__main__' and sys.argv[1]=='serve':
    with server(int(sys.argv[2]),sys.argv[3]) as srv:
        print('READY',srv.server_address,flush=True)
        srv.serve_forever()
