import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
import json, subprocess,sys
from runtime import Runtime,distribution
class Block(nn.Module):
    def __init__(self,d,h):
        super().__init__();self.n1=nn.RMSNorm(d);self.n2=nn.RMSNorm(d);self.qkv=nn.Linear(d,3*d,bias=False);self.out=nn.Linear(d,d,bias=False);self.g=nn.Linear(d,h,bias=False);self.u=nn.Linear(d,h,bias=False);self.down=nn.Linear(h,d,bias=False)
    def forward(self,x):
        b,t,d=x.shape;q,k,v=self.qkv(self.n1(x)).reshape(b,t,3,4,d//4).permute(2,0,3,1,4).unbind(0);x=x+self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,d));z=self.n2(x);return x+self.down(F.silu(self.g(z))*self.u(z))
class Model(nn.Module):
    def __init__(self,r,tied,v=32000,d=96,h=128,c=48,depth=4):
        super().__init__();self.r=r;self.tied=tied;self.depth=depth
        if r:self.code=nn.Embedding(v,r);self.read=nn.Linear(r,d,bias=False);self.write=nn.Linear(d,r,bias=False)
        else:self.embed=nn.Embedding(v,d);self.head=nn.Linear(d,v,bias=False)
        self.blocks=nn.ModuleList([Block(d,h) for _ in range(1 if tied else depth)]);self.pos=nn.Parameter(torch.randn(c,d)*.01);self.step=nn.Parameter(torch.randn(depth,d)*.01);self.norm=nn.RMSNorm(d)
    def forward(self,ids):
        x=(self.read(self.code(ids)) if self.r else self.embed(ids))+self.pos[:ids.shape[1]]
        for i in range(self.depth):x=self.blocks[0 if self.tied else i](x+self.step[i])
        z=self.norm(x);return F.linear(self.write(z),self.code.weight) if self.r else self.head(z)
if __name__=='__main__':
    torch.set_num_threads(1);root=Path(__file__).parent;rows=[]
    for r,tied in [(0,False),(0,True),(32,True),(64,True),(96,True)]:
        torch.manual_seed(7);m=Model(r,tied).eval();p=root/f'fixture_{r}_{int(tied)}.npz'
        w={k:v.detach().half().numpy() for k,v in m.state_dict().items()};np.savez(p,**w);m.load_state_dict({k:torch.from_numpy(v).float() for k,v in w.items()})
        ids=np.random.default_rng(19).integers(32000,size=48).tolist()
        with torch.no_grad():ref=m(torch.tensor([ids]))[0].numpy()
        n=Runtime(p);native=np.stack([n.step(i) for i in ids]);err=float(np.abs(ref-native).max());tv=max(float(np.abs(distribution(a)-distribution(b)).sum()/2) for a,b in zip(ref,native));assert err<1e-3 and tv<1e-4 and np.array_equal(ref.argmax(-1),native.argmax(-1))
        out=root/f'fixture_{r}_{int(tied)}.json';subprocess.run([sys.executable,str(root/'runtime.py'),str(p),'--out',str(out),'--reps','5'],check=True,stdout=subprocess.DEVNULL);row=json.loads(out.read_text());row.update(lexrank=r,tied=tied,torch_max_logit_abs=err,torch_max_tv=tv,torch_argmax_matches=48);rows.append(row);p.unlink();print(r,tied,row['checkpoint_bytes'],row['peak_rss_kib'],row['timings']['cached']['median_tokens_per_second'],err,tv,flush=True)
    (root/'results.json').write_text(json.dumps(rows,indent=2))
