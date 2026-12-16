"""PEA-FUSE: compare static and input-conditioned gates over shared nonlinear atoms.
Reuses the PEA-008 actual-pretrained function/logit distillation harness.
Replacement MLP parameters are constrained to the same maximum budget, not exact equality.
Not Kimi and not a compressed-runtime benchmark.
"""
import argparse, copy, hashlib, io, json, math, os, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Bank(nn.Module):
    """Shared nonlinear atoms with optional low-rank input-conditioned gates."""
    def __init__(self,d,w,route_rank):
        super().__init__()
        self.up=nn.Linear(d,w,bias=False)
        self.down=nn.Linear(w,d,bias=False)
        self.route_rank=route_rank
        if route_rank:
            self.route_in=nn.Linear(d,route_rank,bias=False)
            self.route_out=nn.Linear(route_rank,w,bias=False)
            nn.init.normal_(self.route_out.weight,std=.01)
    def forward(self,x,gate,code):
        z=F.gelu(self.up(x),approximate="tanh")
        if gate is not None:
            g=gate
            if self.route_rank:
                g=g+self.route_out(torch.tanh(self.route_in(x)+code))
            z=z*(2*torch.sigmoid(g))
        return self.down(z)

class Function(nn.Module):
    def __init__(self,core,d,w,mode):
        super().__init__()
        self.core=core
        self.scale=nn.Parameter(torch.ones(d))
        self.gain=nn.Parameter(torch.ones(d))
        self.bias=nn.Parameter(torch.zeros(d))
        self.gate=nn.Parameter(torch.zeros(w)) if mode!="tied" else None
        self.code=nn.Parameter(torch.zeros(core.route_rank)) if core.route_rank else None
    def forward(self,x):
        return self.core(x*self.scale,self.gate,self.code)*self.gain+self.bias

def replace(model,names,d,width,mode):
    L=len(names)
    # All candidates share the same maximum unique-parameter budget.
    budget=2*d*L*width+3*d*L
    rank=8 if mode=="conditional" else 0
    fixed=3*d*L+rank*(d+L)
    per_neuron=2*d+(L if mode!="tied" else 0)+rank
    w=(budget-fixed)//per_neuron
    assert w>0
    bank=Bank(d,w,rank)
    for p in model.parameters():p.requires_grad_(False)
    funcs=[]
    for name in names:
        f=Function(bank,d,w,mode)
        parent,attr=name.rsplit(".",1)
        setattr(model.get_submodule(parent),attr,f)
        funcs.append(f)
    count=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0<=budget-count<per_neuron
    return funcs

def smoke():
    torch.manual_seed(7)
    m=nn.Module();m.layers=nn.ModuleList([nn.Module() for _ in range(3)])
    for l in m.layers:l.mlp=nn.Linear(16,16)
    names=[f"layers.{i}.mlp" for i in range(3)]
    for mode in ("tied","static","conditional"):
        a=copy.deepcopy(m);fs=replace(a,names,16,16,mode)
        p=[p for p in a.parameters() if p.requires_grad]
        x=torch.randn(2,5,16);y=sum(f(x) for f in fs)
        assert y.shape==x.shape and torch.isfinite(y).all()
        y.square().mean().backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in p)
        print("selftest",mode,sum(v.numel() for v in p),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default="output/v10.json")
    p.add_argument("--self-test",action="store_true");p.add_argument("--seed",type=int,default=7)
    p.add_argument("--width",type=int,default=32);p.add_argument("--local-steps",type=int,default=160)
    p.add_argument("--global-steps",type=int,default=100);p.add_argument("--context",type=int,default=48)
    p.add_argument("--train-n",type=int,default=96);p.add_argument("--test-n",type=int,default=32)
    a=p.parse_args();torch.manual_seed(a.seed);torch.set_num_threads(2);smoke();torch.manual_seed(a.seed)
    if a.self_test:return
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from datasets import load_dataset
    from huggingface_hub import HfApi
    modelid="roneneldan/TinyStories-8M";revision="8612e3b15c66ffa94eaa6ee0de5c96edd2d630af"
    datasetid="roneneldan/TinyStories"
    dsrev=HfApi().dataset_info(datasetid).sha
    tok=AutoTokenizer.from_pretrained(modelid,revision=revision)
    teacher=AutoModelForCausalLM.from_pretrained(modelid,revision=revision).float().eval()
    teacher.config.use_cache=False
    for v in teacher.parameters():v.requires_grad_(False)
    names=[n for n,m in teacher.named_modules() if n.endswith(".mlp") and sum(p.numel() for p in m.parameters())>0]
    if not names:raise RuntimeError("MLP module discovery failed")
    d=teacher.config.hidden_size
    old=sum(sum(p.numel() for p in teacher.get_submodule(n).parameters()) for n in names)
    fixed=sum(p.numel()*p.element_size() for p in teacher.parameters())-old*4
    def collect(split,skip,n,excluded):
        data=load_dataset(datasetid,revision=dsrev,split=split,streaming=True)
        rows=[];hashes=[]
        for sample in data.skip(skip):
            x=sample["text"];h=hashlib.sha256(x.encode()).hexdigest()
            if h in excluded:continue
            ids=tok(x,truncation=True,max_length=a.context+1).input_ids
            if len(ids)!=a.context+1:continue
            excluded.add(h);hashes.append(h);rows.append(ids)
            if len(rows)==n:break
        if len(rows)!=n:raise RuntimeError("not enough unique sequences")
        return torch.tensor(rows),hashes
    used=set()
    train,train_hash=collect("train",512,a.train_n,used)
    test,test_hash=collect("validation",512,a.test_n,used)
    report=dict(model=modelid,model_revision=revision,dataset=datasetid,dataset_revision=dsrev,
        config=vars(a),names=names,hidden=d,teacher_mlp_params=old,fixed_fp32_bytes=fixed,
        train_hashes=train_hash,test_hashes=test_hash,rows=[],scope="MLP replacement only; fresh exact-story holdout, not proof of absence of overlap with teacher pretraining; no Kimi or RAM benchmark")
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    def save():out.write_text(json.dumps(report,indent=2))
    save()
    # Cache actual layer inputs and outputs on the training set, not the held-out set.
    cache={n:[[],[]] for n in names}
    def hook(n):
        def f(mod,inp,y):
            cache[n][0].append(inp[0].detach().reshape(-1,d))
            cache[n][1].append(y.detach().reshape(-1,d))
        return f
    hs=[teacher.get_submodule(n).register_forward_hook(hook(n)) for n in names]
    with torch.no_grad():
        for x in train.split(4):teacher(x[:,:-1],use_cache=False)
    for h in hs:h.remove()
    cache={n:[torch.cat(a),torch.cat(b)] for n,(a,b) in cache.items()}
    with torch.no_grad():
        ref=[teacher(x[:,:-1],use_cache=False).logits for x in test.split(2)]
    def evaluate(model,method,stage,params,stored_bytes=None):
        t=time.perf_counter();ce=kl=agree=count=0
        model.eval()
        with torch.no_grad():
            for x,q in zip(test.split(2),ref):
                y=model(x[:,:-1],use_cache=False).logits
                ce+=F.cross_entropy(y.reshape(-1,y.shape[-1]),x[:,1:].reshape(-1),reduction="sum").item()
                kl+=F.kl_div(y.log_softmax(-1),q.softmax(-1),reduction="sum").item()
                agree+=(y.argmax(-1)==q.argmax(-1)).sum().item();count+=x.shape[0]*a.context
        row=dict(method=method,stage=stage,mlp_params=params,mlp_fp32_bytes=params*4,
            mlp_npz_fp16_bytes=stored_bytes,total_fp32_weight_bytes=fixed+params*4,
            ce=ce/count,ppl=math.exp(min(ce/count,100)),kl=kl/count,agreement=agree/count,
            tokens=count,eval_seconds=time.perf_counter()-t)
        report["rows"].append(row);save();print(row,flush=True)
    evaluate(teacher,"teacher","baseline",old)
    # Use identical teacher initialization, data and optimizer step counts across methods.
    for name in ("tied","static","conditional"):
        torch.manual_seed(a.seed)
        student=copy.deepcopy(teacher)
        fs=replace(student,names,d,a.width,name)
        trainable=[v for v in student.parameters() if v.requires_grad]
        params=sum(v.numel() for v in trainable)
        evaluate(student,name,"initial",params)
        opt=torch.optim.AdamW(trainable,lr=.003)
        gen=torch.Generator().manual_seed(a.seed+1)
        for step in range(a.local_steps):
            losses=[]
            for n,f in zip(names,fs):
                x,y=cache[n]
                idx=torch.randint(len(x),(128,),generator=gen)
                pred=f(x[idx]);target=y[idx]
                losses.append((pred-target).square().mean()/target.square().mean().clamp_min(1e-8))
            loss=torch.stack(losses).mean();opt.zero_grad();loss.backward();opt.step()
        evaluate(student,name,"local_function_distill",params)
        opt=torch.optim.AdamW(trainable,lr=.0008)
        gen=torch.Generator().manual_seed(a.seed+2)
        for step in range(a.global_steps):
            idx=torch.randint(len(train),(2,),generator=gen);x=train[idx]
            with torch.no_grad():q=teacher(x[:,:-1],use_cache=False).logits
            y=student(x[:,:-1],use_cache=False).logits
            loss=F.kl_div(y.log_softmax(-1),q.softmax(-1),reduction="sum")/(x.shape[0]*a.context)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(trainable,1.0);opt.step()
        evaluate(student,name,"global_logit_distill",params)
        # Actual FP16 serialization of unique replacement parameters, reload and evaluate.
        buf=io.BytesIO()
        np.savez(buf,**{f"p{i}":v.detach().cpu().half().numpy() for i,v in enumerate(trainable)})
        payload=buf.getvalue()
        with torch.no_grad(),np.load(io.BytesIO(payload)) as z:
            for i,v in enumerate(trainable):v.copy_(torch.from_numpy(z[f"p{i}"]).float())
        evaluate(student,name,"fp16_roundtrip",params,len(payload))
        del student,fs,trainable,opt
if __name__=="__main__":main()
