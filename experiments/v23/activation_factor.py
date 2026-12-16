"""PEA-023: activation-aware joint gate/up factorization of every expert.
Compare whole-model language quality at matched expert parameter budgets.
No actual Kimi weights; pretrained 100M MoE, resident float execution of FP16 factors.
"""
import argparse, copy, hashlib, io, json, math, os, resource, time
from pathlib import Path
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def basis(M,rank):
    # Approximate top output basis via seeded randomized SVD.
    q=min(rank+12,*M.shape)
    _,_,V=torch.svd_lowrank(M,q=q,niter=3)
    return V[:,:rank].contiguous()

def factors(W,X,rank):
    # W: output x input. If calibration X given, top right singular vectors
    # of X W^T minimize calibration output residual among rank-r output spaces.
    # Project original W onto learned basis, preserving general linear structure.
    if X is None:
        U=basis(W.T,rank)
    else:
        U=basis(X@W.T,rank)
    return U.contiguous(),(U.T@W).contiguous()

class Reduced(nn.Module):
    def __init__(self,old,cal,rank,mode):
        super().__init__()
        self.act=copy.deepcopy(old.act_fn)
        G=old.w1.weight.detach().float();U=old.w3.weight.detach().float();O=old.w2.weight.detach().float()
        d=G.shape[1];h=G.shape[0]
        self.mode=mode;self.h=h
        x,z=cal
        if mode=="joint":
            # Combined gate/up output projection shares one input factor.
            r=min(d,2*rank*(d+h)//(d+2*h))
            gu=torch.cat((G,U),0)
            a,b=factors(gu,x,r)
            self.gu_a=nn.Parameter(a,requires_grad=False);self.gu_b=nn.Parameter(b,requires_grad=False)
        else:
            for name,W in (("g",G),("u",U)):
                a,b=factors(W,x if mode=="activation" else None,rank)
                setattr(self,name+"_a",nn.Parameter(a,requires_grad=False))
                setattr(self,name+"_b",nn.Parameter(b,requires_grad=False))
        a,b=factors(O,z if mode!="weight" else None,rank)
        self.o_a=nn.Parameter(a,requires_grad=False);self.o_b=nn.Parameter(b,requires_grad=False)
    def forward(self,x):
        if self.mode=="joint":
            g,u=(x@self.gu_b.T@self.gu_a.T).split(self.h,dim=-1)
        else:
            g=x@self.g_b.T@self.g_a.T;u=x@self.u_b.T@self.u_a.T
        z=self.act(g)*u
        return z@self.o_b.T@self.o_a.T

def smoke():
    torch.manual_seed(7)
    W=torch.randn(24,3)@torch.randn(3,16)
    x=torch.randn(64,16)
    for cal in (None,x):
        A,B=factors(W,cal,3)
        assert (A@B-W).norm()/W.norm()<1e-5
    class Dummy(nn.Module):
        def __init__(self):
            super().__init__();self.w1=nn.Linear(16,32,bias=False);self.w3=nn.Linear(16,32,bias=False);self.w2=nn.Linear(32,16,bias=False);self.act_fn=nn.SiLU()
    e=Dummy();z=torch.randn(64,32)
    sizes=[]
    for mode in ("weight","activation","joint"):
        m=Reduced(e,(x,z),4,mode);y=m(x)
        assert y.shape==x.shape and torch.isfinite(y).all()
        sizes.append(sum(p.numel() for p in m.parameters()))
    assert sizes[0]==sizes[1] and sizes[2]<=sizes[0]
    print("factorization fixtures passed",sizes,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="output/v23.json")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--train",type=int,default=96)
    p.add_argument("--test",type=int,default=24)
    p.add_argument("--context",type=int,default=64)
    p.add_argument("--ranks",type=int,nargs="+",default=[16,64])
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(7);smoke()
    if a.self_test:return
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from datasets import load_dataset
    modelid="FlameF0X/TinyMoE-100m-2x8-retrained";rev="0c1d097c964b949bc0092fa8e99c88c325421167"
    ds="roneneldan/TinyStories";dr="f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
    md="openai/gsm8k";mr="740312add88f781978c0658806c59bc2815b9866"
    tok=AutoTokenizer.from_pretrained(modelid,revision=rev)
    teacher=AutoModelForCausalLM.from_pretrained(modelid,revision=rev,torch_dtype=torch.float32,attn_implementation="eager").eval()
    for p in teacher.parameters():p.requires_grad_(False)
    names=[n for n,m in teacher.named_modules() if all(isinstance(getattr(m,k,None),nn.Linear) for k in ("w1","w2","w3")) and hasattr(m,"act_fn")]
    assert len(names)==len(teacher.model.layers)*teacher.config.num_local_experts
    old=sum(sum(p.numel() for p in teacher.get_submodule(n).parameters()) for n in names)
    fixed=sum(p.numel()*p.element_size() for p in teacher.parameters())-4*old
    used=set()
    def collect(dataset,revision,split,skip,n,field,subset=None):
        kw=dict(revision=revision,split=split,streaming=True)
        data=load_dataset(dataset,subset,**kw) if subset else load_dataset(dataset,**kw)
        rows=[];hs=[]
        for item in data.skip(skip):
            t=item[field];h=hashlib.sha256(t.encode()).hexdigest()
            ids=tok(t,truncation=True,max_length=a.context+1).input_ids
            if h in used or len(ids)<16:continue
            used.add(h);rows.append(torch.tensor([ids]));hs.append(h)
            if len(rows)==n:break
        if len(rows)!=n:raise RuntimeError(f"collection exhausted: {dataset} {split} skip={skip} requested={n} obtained={len(rows)}")
        return rows,hs
    train,tr=collect(ds,dr,"train",32768,a.train,"text")
    iid,ih=collect(ds,dr,"validation",18000,a.test,"text")
    shift,sh=collect(md,mr,"train",1024,a.test,"question","main")
    report=dict(model=modelid,revision=rev,dataset=ds,dataset_revision=dr,math_dataset=md,math_revision=mr,config=vars(a),expert_modules=len(names),teacher_expert_params=old,fixed_fp32_bytes=fixed,hashes=dict(train=tr,iid=ih,shift=sh),rows=[],scope="Actual small pretrained MoE; full model outputs after replacing every expert. Weight-only FP16 factors reloaded as float32 for compute; fixed weights uncompressed; no deployment speed/RAM or actual Kimi claim. Math-question next-token modeling, not solving GSM8K.")
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    def save():out.write_text(json.dumps(report,indent=2))
    save()
    cache={n:[[],[]] for n in names};counts={n:[0,0] for n in names}
    def hook(n,j):
        def fn(m,inp):
            x=inp[0].detach().reshape(-1,inp[0].shape[-1])
            remain=512-counts[n][j]
            if remain>0:
                z=x[:remain].clone();cache[n][j].append(z);counts[n][j]+=len(z)
        return fn
    hs=[]
    for n in names:
        e=teacher.get_submodule(n)
        hs.extend([e.w1.register_forward_pre_hook(hook(n,0)),e.w2.register_forward_pre_hook(hook(n,1))])
    with torch.inference_mode():
        for t in train:teacher(t,use_cache=False)
    for h in hs:h.remove()
    cache={n:tuple(torch.cat(z) if z else None for z in c) for n,c in cache.items()}
    report["calibration_counts"]=counts;save()
    splits={"iid":iid,"shift":shift}
    with torch.inference_mode():
        refs={s:[teacher(t[:,:-1],use_cache=False).logits[0].float() for t in ts] for s,ts in splits.items()}
    def evaluate(model):
        metrics={}
        with torch.inference_mode():
            for s,ts in splits.items():
                n=ce=kl=agree=0
                for t,q in zip(ts,refs[s]):
                    y=model(t[:,:-1],use_cache=False).logits[0].float()
                    ce+=F.cross_entropy(y,t[0,1:],reduction="sum").item()
                    kl+=F.kl_div(y.log_softmax(-1),q.softmax(-1),reduction="sum").item()
                    agree+=(y.argmax(-1)==q.argmax(-1)).sum().item();n+=len(y)
                metrics[s]=dict(tokens=n,ce=ce/n,ppl=math.exp(min(100,ce/n)),teacher_kl=kl/n,top1_agreement=agree/n)
        return metrics
    report["teacher"]=evaluate(teacher);save()
    for r in a.ranks:
        for mode in ("weight","activation","joint"):
            torch.manual_seed(7)
            st=time.perf_counter();student=copy.deepcopy(teacher);fallback=0
            for n in names:
                e=teacher.get_submodule(n)
                c=cache[n];chosen=mode
                # Rare expert insufficient examples: weight-only basis, explicitly counted.
                if mode!="weight" and any(z is None or len(z)<r for z in c):
                    fallback+=1
                    if mode=="joint":c=(None,None)
                    else:chosen="weight"
                m=Reduced(e,c,r,chosen)
                parent,attr=n.rsplit(".",1);setattr(student.get_submodule(parent),attr,m)
            tensors={}
            for n in names:
                for k,v in student.get_submodule(n).named_parameters():
                    tensors[n+"."+k]=v.detach().half().numpy()
            b=io.BytesIO();np.savez(b,**tensors);payload=b.getvalue()
            with np.load(io.BytesIO(payload)) as z,torch.no_grad():
                for n in names:
                    for k,v in student.get_submodule(n).named_parameters():
                        v.copy_(torch.from_numpy(z[n+"."+k]).float())
            npar=sum(v.size for v in tensors.values())
            row=dict(rank=r,method=mode,expert_params=npar,expert_npz_bytes=len(payload),estimated_total_bytes=fixed+len(payload),fallback_experts=fallback,metrics=evaluate(student),seconds=time.perf_counter()-st,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            report["rows"].append(row);save();print(row,flush=True)
            del student,tensors,payload
if __name__=="__main__":main()
