"""Outcome-supervised instruction induction with executable state transitions.
Synthetic finite-field programs, not a language model or Kimi benchmark.
"""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse, json, time, io, resource
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
P=17; N=12; OPS=4
# Known instruction library; the mapping of aliases to operations is unknown to students.
s=torch.arange(P)[:,None]; a=torch.arange(1,P)[None,:]
TRANS=torch.stack([(s+a)%P,(s-a)%P,(s*a)%P,(s*torch.tensor([pow(int(i),-1,P) for i in range(1,P)])[None,:])%P])
INV=TRANS.argsort(dim=1).permute(0,2,1).contiguous()
class Controller(nn.Module):
    def __init__(self):super().__init__();self.codes=nn.Parameter(torch.zeros(N,OPS))
    def forward(self,start,alias,arg):
        x=F.one_hot(start,P).float()
        for i in range(alias.shape[1]):
            ix=INV[:,arg[:,i]-1,:].permute(1,0,2)
            y=x[:,None,:].expand(-1,OPS,-1).gather(2,ix)
            x=(y*self.codes[alias[:,i]].softmax(-1)[:,:,None]).sum(1)
        return x.clamp_min(1e-12).log()
    def execute(self,start,alias,arg):
        mapping=self.codes.argmax(-1);x=start.clone()
        for i in range(alias.shape[1]):x=TRANS[mapping[alias[:,i]],x,arg[:,i]-1]
        return x
class Direct(nn.Module):
    def __init__(self,w):
        super().__init__();self.e=nn.Embedding(N,8);self.s=nn.Embedding(P,w);self.a=nn.Embedding(P,8);self.r=nn.GRU(16,w,batch_first=True);self.out=nn.Linear(w,P)
    def forward(self,start,alias,arg):
        x=torch.cat([self.e(alias),self.a(arg)],-1);_,h=self.r(x,self.s(start)[None]);return self.out(h[0])
def sample(gen,mapping,n,length):
    s=torch.randint(P,(n,),generator=gen);alias=torch.randint(N,(n,length),generator=gen);arg=torch.randint(1,P,(n,length),generator=gen);y=s.clone()
    for i in range(length):y=TRANS[mapping[alias[:,i]],y,arg[:,i]-1]
    return s,alias,arg,y
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--steps',type=int,default=600);args=ap.parse_args();torch.set_num_threads(1)
    rows=[];details=[];t=time.perf_counter()
    for seed in (7,19,41):
        torch.manual_seed(seed);g=torch.Generator().manual_seed(seed);mapping=torch.randperm(N,generator=g)%OPS
        tr=torch.Generator().manual_seed(seed+1000);te=torch.Generator().manual_seed(seed+2000)
        test={l:sample(te,mapping,1024,l) for l in (1,2,4,8,16,32,64)}
        batches=[sample(tr,mapping,64,1+i%4) for i in range(args.steps)]
        for name,model in [('executable',Controller()),('gru8',Direct(8)),('gru32',Direct(32))]:
            opt=torch.optim.Adam(model.parameters(),lr=.05 if name=='executable' else .005)
            for start,alias,arg,y in batches:
                opt.zero_grad();loss=F.cross_entropy(model(start,alias,arg),y);loss.backward();opt.step()
            params=sum(p.numel() for p in model.parameters());buf=io.BytesIO();np.savez(buf,**{k:v.detach().half().numpy() for k,v in model.state_dict().items()});packed=buf.getvalue()
            with torch.no_grad(),np.load(io.BytesIO(packed)) as z:
                model.load_state_dict({k:torch.from_numpy(z[k]).float() for k in z.files})
                for length,(s,a,b,y) in test.items():
                    pred=model.execute(s,a,b) if name=='executable' else model(s,a,b).argmax(-1)
                    rows.append(dict(seed=seed,method=name,length=length,n=len(y),correct=int((pred==y).sum()),parameters=params,fp16_npz_bytes=len(packed),mapping_correct=int((model.codes.argmax(-1)==mapping).sum()) if name=='executable' else None))
                if name=='executable':details.append(dict(seed=seed,true=mapping.tolist(),learned=model.codes.argmax(-1).tolist()))
    report=dict(scope='synthetic finite-field programs; known four-operation library; only aliases learned; no natural language or frontier parity',config=vars(args),rows=rows,mappings=details,elapsed_s=time.perf_counter()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    Path(args.out).write_text(json.dumps(report,indent=2));print(json.dumps(report['mappings']));
    for m in ('executable','gru8','gru32'):
        print(m,[(l,round(sum(r['correct'] for r in rows if r['method']==m and r['length']==l)/3072,4)) for l in (1,2,4,8,16,32,64)])
if __name__=='__main__':main()
