"""PEA-PURSUIT: activation-conditioned neuron selection + residual refit.
MLP structural distillation; no claim of scientific novelty or Kimi equivalence.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,copy,hashlib,io,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def fit(X,Y,ids,alpha=1e-3):
    A=X[:,ids];am=A.mean(0);ym=Y.mean(0);A=A-am;B=Y-ym
    G=A.T@A;reg=alpha*G.diag().mean().clamp_min(1e-8)
    W=torch.linalg.solve(G+reg*torch.eye(len(ids),device=X.device,dtype=X.dtype),A.T@B)
    return W,ym-am@W

def select(X,Y,orig,k,mode,seed,block=8):
    if not 0<k<=X.shape[1]:raise ValueError('invalid width')
    if mode=='random':return torch.randperm(X.shape[1],generator=torch.Generator().manual_seed(seed))[:k]
    if mode=='saliency':return (X.square().mean(0).sqrt()*orig.norm(dim=0)).topk(k).indices
    if mode!='pursuit':raise ValueError(mode)
    A=X-X.mean(0);B=Y-Y.mean(0);norm=A.norm(dim=0).clamp_min(1e-8);R=B;ids=torch.empty(0,dtype=torch.long)
    while len(ids)<k:
        scores=(A.T@R).square().sum(1)/norm.square();scores[ids]=-float('inf')
        ids=torch.cat([ids,scores.topk(min(block,k-len(ids))).indices]);W,b=fit(X,Y,ids);R=Y-X[:,ids]@W-b
    return ids

def selftest():
    out=[]
    for seed in (7,19,41):
        g=torch.Generator().manual_seed(seed)
        for structured in (True,False):
            A=torch.randn(64,128,generator=g);W=torch.randn(128,24,generator=g)/8
            if structured:W[12:]=0
            X=F.gelu(torch.randn(1024,64,generator=g)@A/8);T=F.gelu(torch.randn(512,64,generator=g)@A/8);Y=X@W;Z=T@W
            for k in (12,24):
                for method in ('random','saliency','pursuit'):
                    ids=select(X[:512],Y[:512],W.T,k,method,seed);V,b=fit(X,Y,ids);err=(T[:,ids]@V+b-Z).norm()/Z.norm()
                    out.append(dict(seed=seed,structured=structured,width=k,method=method,relative_l2=float(err),support_hits=int((ids<12).sum())))
    assert all(math.isfinite(r['relative_l2']) for r in out)
    # A planted sparse teacher is recovered with one-at-a-time matching in an orthogonal fixture.
    X=torch.eye(32);W=torch.zeros(32,3);W[2]=torch.tensor([1.,2.,3.]);W[17]=torch.tensor([3.,2.,1.]);ids=select(X,X@W,W.T,2,'pursuit',7,block=1);assert set(ids.tolist())=={2,17}
    return out

class Narrow(nn.Module):
    def __init__(self,old,ids,W,b):
        super().__init__();d=old.c_fc.in_features;k=len(ids);self.up=nn.Linear(d,k,bias=old.c_fc.bias is not None);self.down=nn.Linear(k,old.c_proj.out_features,bias=True);self.act=copy.deepcopy(old.act)
        with torch.no_grad():
            self.up.weight.copy_(old.c_fc.weight[ids]);
            if self.up.bias is not None:self.up.bias.copy_(old.c_fc.bias[ids])
            self.down.weight.copy_(W.T);self.down.bias.copy_(b)
    def forward(self,x):return self.down(self.act(self.up(x)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='output/v11.json');p.add_argument('--self-test',action='store_true');p.add_argument('--seed',type=int,default=7);p.add_argument('--widths',type=int,nargs='+',default=[32,128]);p.add_argument('--steps',type=int,default=40);p.add_argument('--context',type=int,default=48);p.add_argument('--train-n',type=int,default=64);p.add_argument('--test-n',type=int,default=24);a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(a.seed)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);smoke=selftest()
    if a.self_test:out.write_text(json.dumps(smoke,indent=2));return
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from datasets import load_dataset
    from huggingface_hub import HfApi
    mid='roneneldan/TinyStories-8M';rev='8612e3b15c66ffa94eaa6ee0de5c96edd2d630af';ds='roneneldan/TinyStories';drev=HfApi().dataset_info(ds).sha
    tok=AutoTokenizer.from_pretrained(mid,revision=rev);teacher=AutoModelForCausalLM.from_pretrained(mid,revision=rev).float().eval();teacher.config.use_cache=False
    for v in teacher.parameters():v.requires_grad_(False)
    names=[n for n,m in teacher.named_modules() if n.endswith('.mlp') and isinstance(getattr(m,'c_fc',None),nn.Linear) and isinstance(getattr(m,'c_proj',None),nn.Linear) and hasattr(m,'act')]
    if not names:raise RuntimeError('Expected GPT-Neo MLPs not found')
    old=sum(sum(p.numel() for p in teacher.get_submodule(n).parameters()) for n in names);fixed=sum(p.numel()*p.element_size() for p in teacher.parameters())-old*4
    used=set()
    def collect(split,skip,n):
        rows=[];hashes=[]
        for s in load_dataset(ds,revision=drev,split=split,streaming=True).skip(skip):
            t=s['text'];h=hashlib.sha256(t.encode()).hexdigest();ids=tok(t,truncation=True,max_length=a.context+1).input_ids
            if h in used or len(ids)!=a.context+1:continue
            used.add(h);hashes.append(h);rows.append(ids)
            if len(rows)==n:break
        if len(rows)!=n:raise RuntimeError('not enough examples')
        return torch.tensor(rows),hashes
    train,trh=collect('train',2048,a.train_n);test,teh=collect('validation',2048,a.test_n)
    report=dict(model=mid,revision=rev,dataset=ds,dataset_revision=drev,config=vars(a),teacher_mlp_params=old,fixed_fp32_bytes=fixed,train_hashes=trh,test_hashes=teh,names=names,rows=[],selftest=smoke,scope='one seed development screen; MLP-only; fresh story holdout; no proof of teacher-pretraining disjointness or compressed runtime')
    def save():out.write_text(json.dumps(report,indent=2))
    save();cache={n:[[],[]] for n in names}
    def hook(n):
        def fn(m,inp,y):cache[n][0].append(inp[0].detach().reshape(-1,inp[0].shape[-1]));cache[n][1].append(y.detach().reshape(-1,y.shape[-1]))
        return fn
    hs=[teacher.get_submodule(n).c_proj.register_forward_hook(hook(n)) for n in names]
    with torch.no_grad():
        for x in train.split(4):teacher(x[:,:-1],use_cache=False)
    for h in hs:h.remove()
    cache={n:(torch.cat(x),torch.cat(y)) for n,(x,y) in cache.items()}
    with torch.no_grad():ref=[teacher(x[:,:-1],use_cache=False).logits for x in test.split(2)]
    def evaluate(model,method,k,stage,params,bytes_=None):
        model.eval();ce=kl=agree=count=0;t=time.perf_counter()
        with torch.no_grad():
            for x,q in zip(test.split(2),ref):
                y=model(x[:,:-1],use_cache=False).logits;ce+=F.cross_entropy(y.flatten(0,1),x[:,1:].flatten(),reduction='sum').item();kl+=F.kl_div(y.log_softmax(-1),q.softmax(-1),reduction='sum').item();agree+=(y.argmax(-1)==q.argmax(-1)).sum().item();count+=x.shape[0]*a.context
        row=dict(method=method,width=k,stage=stage,mlp_params=params,mlp_fp16_npz_bytes=bytes_,total_fp32_weight_bytes=fixed+params*4,ppl=math.exp(min(ce/count,100)),ce=ce/count,kl=kl/count,agreement=agree/count,tokens=count,seconds=time.perf_counter()-t);report['rows'].append(row);save();print(row,flush=True)
    evaluate(teacher,'teacher',0,'baseline',old)
    for k in a.widths:
        for method in ('random','saliency','pursuit'):
            student=copy.deepcopy(teacher);errors=[]
            for i,n in enumerate(names):
                orig=teacher.get_submodule(n);X,Y=cache[n];ids=select(X[:768],Y[:768],orig.c_proj.weight.detach(),k,method,a.seed+i);W,b=fit(X,Y,ids);errors.append(float((X@orig.c_proj.weight.T+orig.c_proj.bias-Y).norm()/Y.norm()));f=Narrow(orig,ids,W,b);parent,attr=n.rsplit('.',1);setattr(student.get_submodule(parent),attr,f)
            params=[v for v in student.parameters() if v.requires_grad];npar=sum(v.numel() for v in params);evaluate(student,method,k,'closed_form',npar)
            opt=torch.optim.AdamW(params,lr=.0008);gen=torch.Generator().manual_seed(a.seed+100)
            for _ in range(a.steps):
                idx=torch.randint(len(train),(2,),generator=gen);x=train[idx]
                with torch.no_grad():q=teacher(x[:,:-1],use_cache=False).logits
                y=student(x[:,:-1],use_cache=False).logits;loss=F.kl_div(y.log_softmax(-1),q.softmax(-1),reduction='sum')/(2*a.context);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
            buf=io.BytesIO();np.savez(buf,**{f'p{i}':v.detach().half().numpy() for i,v in enumerate(params)});payload=buf.getvalue()
            with torch.no_grad(),np.load(io.BytesIO(payload)) as z:
                for i,v in enumerate(params):v.copy_(torch.from_numpy(z[f'p{i}']).float())
            evaluate(student,method,k,'distilled_fp16',npar,len(payload));del student,opt,params
if __name__=='__main__':main()
