"""Tensor RPC reference. The server never accepts paths, addresses or Python objects."""
import json, socket, socketserver, sys, time, struct, threading
from pathlib import Path
from hbfpim import Client, connect, check, VERSION

def header(seq,layer,b):
    return [VERSION,seq,layer,b]
def parse(h,expected):
    v,s,l,b=h
    if v!=VERSION or any(type(x)!=int for x in [s,l,b]) or s!=expected or not 0<=l<48 or not 1<=b<=64:
        raise ValueError('invalid model, sequence or shape')
    return s,l,b

def read_exact(s,n):
    out=bytearray(n)
    p=memoryview(out)
    while p:
        k=s.recv_into(p)
        if k==0:raise EOFError('short reply')
        p=p[k:]
    return out

def frame(s,h,data):
    meta=json.dumps(h,separators=(',',':')).encode()
    s.sendall(struct.pack('!I',len(meta))+meta+data)
    return 4+len(meta)+len(data)
def meta(s):
    n,=struct.unpack('!I',read_exact(s,4))
    if not 0<n<=4096:raise ValueError('bad frame')
    return json.loads(read_exact(s,n)),n+4

class ExpertRPC:
    def __init__(self,port):
        self.s=connect(port)
        self.seq=0
    def exchange(self,layer,count,payload):
        tag=header(self.seq,layer,count)
        parse(tag,self.seq)
        if len(payload)!=count*(4096+48):raise ValueError('length')
        tx=frame(self.s,tag,payload)
        (back,r),size=meta(self.s)
        if tag!=back:raise ValueError('stale response')
        raw=read_exact(self.s,count*8192)
        r.update(tcp_tx=tx,tcp_rx=size+len(raw))
        self.last=r
        self.seq+=1
        return raw
    def execute(self,layer,x,ids,weights):
        import torch
        check(layer,ids.tolist())
        b=len(ids)
        if x.shape!=(b,2048) or weights.shape!=(b,8):raise ValueError('shape')
        def pack(t):return t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        data=pack(x.bfloat16())+pack(ids.short())+pack(weights.float())
        raw=self.exchange(layer,b,data)
        return torch.frombuffer(raw,dtype=torch.float32).reshape(b,2048).to(x.device),self.last['pool_ns']
    def close(self):self.s.close()

class Weights:
    def __init__(self,path):
        from safetensors import safe_open
        self.map=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        self.shards={k:safe_open(str(path/k),framework='pt',device='cpu') for k in set(self.map.values())}
    def get(self,layer,e,key):
        name=f'model.layers.{layer}.mlp.experts.{e}.{key}_proj.weight'
        w=self.shards[self.map[name]].get_tensor(name)
        return (w[:,:384] if key=='down' else w[:384]).float()
    def execute(self,l,x,ids,weights):
        import torch
        partial=torch.empty((len(x),8,2048))
        for e in ids.unique().tolist():
            row,slot=(ids==e).nonzero(as_tuple=True)
            z=x[row]
            gate=z@self.get(l,e,'gate').T
            up=z@self.get(l,e,'up').T
            part=(torch.nn.functional.silu(gate)*up)@self.get(l,e,'down').T
            partial[row,slot]=part*weights[row,slot,None]
        return partial.sum(1).contiguous()

class Worker(socketserver.BaseRequestHandler):
    def handle(self):
        import torch
        s=self.request
        s.settimeout(60)
        seq=0
        try:
            while True:
                h,_=meta(s)
                _,layer,b=parse(h,seq)
                raw=read_exact(s,b*(4096+48))
                x=torch.frombuffer(raw,dtype=torch.bfloat16,count=b*2048).view(b,2048).float()
                ids=torch.frombuffer(raw,dtype=torch.int16,offset=b*4096,count=b*8).view(b,8).long()
                weights=torch.frombuffer(raw,dtype=torch.float32,offset=b*4112).view(b,8)
                if not torch.isfinite(weights).all() or not torch.isfinite(x).all():raise ValueError('nonfinite')
                with self.server.guard:
                    start=time.monotonic_ns()
                    self.server.client.issue(layer,ids.tolist())
                    r=dict(self.server.client.last)
                    y=self.server.weights.execute(layer,x,ids,weights)
                    r.update(cpu_ns=time.monotonic_ns()-start)
                frame(s,[h,r],y.numpy().tobytes())
                seq+=1
        except (EOFError,OSError,ValueError,TypeError):return

if __name__=='__main__':
    import torch
    torch.set_num_threads(4)
    with socketserver.ThreadingTCPServer(('127.0.0.1',int(sys.argv[1])),Worker) as server:
        server.daemon_threads=True
        server.weights=Weights(Path(sys.argv[2]))
        server.guard=threading.Lock()
        server.client=Client(tensor=True)
        print('READY',flush=True)
        server.serve_forever()
