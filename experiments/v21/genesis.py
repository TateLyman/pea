"""PEA-021 GENESIS: output-trained shared latent bases for real Kimi experts.
Not real language activations, not end-to-end inference. No original weight redistribution.
"""
import os
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"
import argparse, copy, hashlib, io, json, math, sys, time, resource
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v07"))
from structure import Reader, MODEL, REV, decode

def situ(g,u):
    return 4*torch.tanh(g/4)*torch.sigmoid(g)*25*torch.tanh(u/25)

def mx(x):
    # CPU reference E4M3FN nearest-even with per-32 power-of-two scale.
    a=x.reshape(*x.shape[:-1],-1,32)
    m=a.abs().amax(-1,keepdim=True)
    e=torch.where(m>0,torch.ceil(torch.log2(m.double()/448)),torch.zeros_like(m,dtype=torch.double)).clamp(-127,127).int()
    scale=torch.ldexp(torch.ones_like(m),e)
    q=(a/scale).clamp(-448,448).to(torch.float8_e4m3fn).float()*scale
    return q.reshape(x.shape)

class Expert(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        self.g=nn.Linear(d,h,bias=False)
        self.u=nn.Linear(d,h,bias=False)
        self.o=nn.Linear(h,d,bias=False)
    def forward(self,x):
        return self.o(situ(self.g(x),self.u(x)))

class Independent(nn.Module):
    def __init__(self,d,e,w):
        super().__init__();self.experts=nn.ModuleList([Expert(d,w) for _ in range(e)])
    def forward(self,x,i):return self.experts[i](x)

class Genesis(nn.Module):
    def __init__(self,d,e,w):
        super().__init__()
        # Matched maximum unique parameter budget 3*E*D*w.
        # Output-trained shared input/output bases, nonlinear expert-specific latent cores.
        r=min(4*w,d);budget=3*e*d*w
        h=(budget-2*d*r)//(3*e*r)
        assert h>0
        self.input=nn.Linear(d,r,bias=False)
        self.output=nn.Linear(r,d,bias=False)
        self.experts=nn.ModuleList([Expert(r,h) for _ in range(e)])
        self.rank=r;self.width=h
    def forward(self,x,i):return self.output(self.experts[i](self.input(x)))

def count(m):return sum(p.numel() for p in m.parameters())

def smoke():
    torch.manual_seed(7)
    for w in (1,8,32):
        a=Independent(256,4,w);b=Genesis(256,4,w)
        assert count(b)<=count(a) and count(a)-count(b)<3*4*b.rank
        x=torch.randn(16,256)
        for m in (a,b):
            y=sum(m(x,e) for e in range(4))
            assert y.shape==x.shape and torch.isfinite(y).all()
            y.square().mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert torch.equal(mx(torch.zeros(2,32)),torch.zeros(2,32))
    print("GENESIS shape, budget, gradient and MX zero fixtures passed",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="output/genesis.json")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--synthetic",action="store_true")
    p.add_argument("--train",type=int,default=2048)
    p.add_argument("--test",type=int,default=256)
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--widths",type=int,nargs="+",default=[1,8,32])
    a=p.parse_args();torch.set_num_threads(2);smoke()
    if a.self_test:return
    torch.manual_seed(7);rng=np.random.default_rng(7)
    E=4;ids=[0,127,383,895];d=256 if a.synthetic else 3584;h=256 if a.synthetic else 3072
    # Independent draws for train/dev/test and shifted distributions. Dev alone selects checkpoint.
    g=torch.Generator().manual_seed(19)
    n=a.train+3*a.test
    X=torch.randn(n,d,generator=g)
    X[a.train+2*a.test:]*=2.0
    X=mx(X);Y=[];provenance=[];rd=None if a.synthetic else Reader(MODEL,REV)
    # 4 full experts ~70.2 MB packed, below inherited 256 MiB range cap.
    for i,e in enumerate(ids):
        Ws=[]
        for j,proj in enumerate(("w1","w3","w2")):
            if a.synthetic:
                shape=(h,d) if j<2 else (d,h)
                W=torch.randn(*shape,generator=g)/math.sqrt(shape[1])
            else:
                base=f"language_model.model.layers.47.block_sparse_moe.experts.{e}.{proj}."
                pk=base+"weight_packed";sk=base+"weight_scale"
                _,header=rd.header(rd.index[pk]);nrows=header[pk]["shape"][0]
                codes,hp=rd.rows(pk,0,nrows);scales,hs=rd.rows(sk,0,nrows)
                W=torch.from_numpy(decode(codes,scales))
                provenance.append(dict(expert=e,projection=proj,shape=list(W.shape),packed_sha256=hp,scale_sha256=hs))
            Ws.append(W)
        assert [tuple(w.shape) for w in Ws]==[(h,d),(h,d),(d,h)]
        with torch.no_grad():
            # Candidate MXFP8 precision path, as in PEA-020 (not official GPU equivalence).
            out=[]
            for x in X.split(64):
                z=mx(situ(x@Ws[0].T,x@Ws[1].T))
                out.append(z@Ws[2].T)
            Y.append(torch.cat(out))
        del Ws,out
    Y=torch.stack(Y)
    assert torch.isfinite(Y).all()
    norm=Y[:,:a.train].square().mean((1,2)).clamp_min(1e-12).sqrt()
    Y=Y/norm[:,None,None]
    ranges={"dev":slice(a.train,a.train+a.test),"iid":slice(a.train+a.test,a.train+2*a.test),"shift_2x":slice(a.train+2*a.test,None)}
    report=dict(model="synthetic" if a.synthetic else MODEL,revision=None if a.synthetic else REV,config=vars(a),D=d,H=h,expert_ids=ids,provenance=provenance,range_bytes=0 if rd is None else rd.bytes,teacher_normalizers=norm.tolist(),rows=[],scope="Output-trained shared latent basis, four actual expert weights when not synthetic; synthetic Gaussian MXFP8 input vectors, not language hidden states; independent dev and test inputs; candidate CPU numerical path; FP16 storage includes bases and normalizers; no full model quality, RAM, or speed claim")
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    def save():path.write_text(json.dumps(report,indent=2))
    def metric(m,sp):
        xx=X[sp];errs=[]
        with torch.no_grad():
            for i in range(E):
                yy=Y[i,sp];z=m(xx,i)
                errs.append(float((z-yy).double().norm()/yy.double().norm().clamp_min(1e-30)))
        return errs
    save()
    for w in a.widths:
        for method,cls in [("independent",Independent),("genesis",Genesis)]:
            torch.manual_seed(7)
            m=cls(d,E,w);params=count(m);opt=torch.optim.AdamW(m.parameters(),lr=.003)
            best=None;bestloss=float("inf");trainrng=torch.Generator().manual_seed(23);st=time.perf_counter()
            for step in range(a.steps):
                ix=torch.randint(a.train,(32,),generator=trainrng)
                loss=torch.stack([(m(X[ix],i)-Y[i,ix]).square().mean() for i in range(E)]).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
                if (step+1)%50==0 or step==a.steps-1:
                    e=metric(m,ranges["dev"]);score=sum(e)/E
                    if score<bestloss:
                        bestloss=score;best={k:v.detach().clone() for k,v in m.state_dict().items()}
            assert best is not None
            m.load_state_dict(best)
            # Actual serialized unique parameters, include teacher output normalizers.
            b=io.BytesIO()
            np.savez(b,**{k:v.detach().half().numpy() for k,v in m.state_dict().items()},normalizers=norm.float().numpy())
            payload=b.getvalue()
            with np.load(io.BytesIO(payload)) as z:
                m.load_state_dict({k:torch.from_numpy(z[k]).float() for k in best})
            row=dict(method=method,width=w,rank=getattr(m,"rank",None),core_width=getattr(m,"width",w),params=params,fp16_npz_bytes=len(payload),teacher_packed_bytes=E*3*d*h*17//32,training_seconds=time.perf_counter()-st,dev=metric(m,ranges["dev"]),iid=metric(m,ranges["iid"]),shift_2x=metric(m,ranges["shift_2x"]),peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            report["rows"].append(row);save();print(row,flush=True)
            del m,opt,best
if __name__=="__main__":main()
