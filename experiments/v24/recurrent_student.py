"""PEA-024: full-model recurrent distillation with no teacher at student inference.
A small pretrained MoE teacher, not Kimi. Coarse top-k + tail KL training;
full-vocabulary KL and CE on independent dev/test after FP16 reload.
"""
import argparse, hashlib, io, json, math, os, resource, time
from pathlib import Path
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self,d,h,heads=4):
        super().__init__();self.heads=heads
        self.n1=nn.RMSNorm(d);self.n2=nn.RMSNorm(d)
        self.qkv=nn.Linear(d,3*d,bias=False);self.out=nn.Linear(d,d,bias=False)
        self.g=nn.Linear(d,h,bias=False);self.u=nn.Linear(d,h,bias=False);self.down=nn.Linear(h,d,bias=False)
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,d)
        x=x+self.out(y);z=self.n2(x)
        return x+self.down(F.silu(self.g(z))*self.u(z))

def core_params(d,h):return 4*d*d+3*d*h+2*d
def width_for_budget(d,h,depth):return (depth*core_params(d,h)-4*d*d-2*d)//(3*d)

class Student(nn.Module):
    def __init__(self,vocab,d,h,depth,context,mode):
        super().__init__();self.mode=mode;self.depth=depth
        self.embed=nn.Embedding(vocab,d);self.head=nn.Linear(d,vocab,bias=False)
        self.pos=nn.Parameter(torch.zeros(context,d));self.step=nn.Parameter(torch.zeros(depth,d))
        self.blocks=nn.ModuleList([Block(d,h) for _ in range(depth if mode=="untied" else 1)])
        self.norm=nn.RMSNorm(d)
        nn.init.normal_(self.pos,std=.01);nn.init.normal_(self.step,std=.01)
    def forward(self,ids):
        x=self.embed(ids)+self.pos[:ids.shape[1]]
        for i in range(self.depth):
            x=self.blocks[i if self.mode=="untied" else 0](x+self.step[i])
        return self.head(self.norm(x))

def count(m):return sum(p.numel() for p in m.parameters())
def loss_kl(logits,ids,p,tail):
    lp=logits.log_softmax(-1)
    selected=lp.gather(-1,ids)
    mass=selected.exp().sum(-1).clamp(max=1-1e-7)
    # CE on aggregated categories; teacher entropy constant w.r.t student.
    return -(p*selected).sum(-1).mean()-(tail*torch.log1p(-mass)).mean()

def smoke():
    torch.manual_seed(7);d=32;h=48;depth=4
    a=Student(128,d,h,depth,16,"untied");b=Student(128,d,width_for_budget(d,h,depth),depth,16,"recurrent")
    assert count(b)<=count(a) and count(a)-count(b)<3*d
    x=torch.randint(128,(2,12));y=a(x);z=b(x)
    assert y.shape==z.shape==(2,12,128)
    # Causal prefix check.
    with torch.no_grad():assert (a(x)[:,:5]-a(x[:,:5])).abs().max()<1e-5
    with torch.no_grad():
        p=y.softmax(-1);v,i=p.topk(8,dim=-1);tail=1-v.sum(-1)
    loss=loss_kl(z,i,v,tail);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in b.parameters())
    print("student budget, causal mask, aggregated loss and gradients passed",flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default="output/v24.json");p.add_argument("--self-test",action="store_true")
    p.add_argument("--train",type=int,default=192);p.add_argument("--dev",type=int,default=16);p.add_argument("--test",type=int,default=24)
    p.add_argument("--context",type=int,default=48);p.add_argument("--steps",type=int,default=240);p.add_argument("--hidden",type=int,default=96);p.add_argument("--width",type=int,default=128);p.add_argument("--depth",type=int,default=4)
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(7);smoke()
    if a.self_test:return
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from datasets import load_dataset
    mid="FlameF0X/TinyMoE-100m-2x8-retrained";rev="0c1d097c964b949bc0092fa8e99c88c325421167"
    ds="roneneldan/TinyStories";dr="f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
    md="openai/gsm8k";mr="740312add88f781978c0658806c59bc2815b9866"
    tok=AutoTokenizer.from_pretrained(mid,revision=rev)
    teacher=AutoModelForCausalLM.from_pretrained(mid,revision=rev,torch_dtype=torch.float32,attn_implementation="eager").eval()
    for p in teacher.parameters():p.requires_grad_(False)
    used=set()
    def get(name,revision,split,skip,n,field,subset=None):
        kw=dict(revision=revision,split=split,streaming=True);data=load_dataset(name,subset,**kw) if subset else load_dataset(name,**kw)
        rows=[];hashes=[]
        for item in data.skip(skip):
            t=item[field];h=hashlib.sha256(t.encode()).hexdigest();ids=tok(t,truncation=True,max_length=a.context+1).input_ids
            if h in used or len(ids)!=a.context+1:continue
            used.add(h);rows.append(ids);hashes.append(h)
            if len(rows)==n:break
        if len(rows)!=n:raise RuntimeError(f"split exhausted {name} {split} {skip} {len(rows)}/{n}")
        return torch.tensor(rows),hashes
    train,th=get(ds,dr,"train",65536,a.train,"text")
    dev,dh=get(ds,dr,"validation",10000,a.dev,"text")
    iid,ih=get(ds,dr,"validation",12000,a.test,"text")
    shift,sh=get(md,mr,"train",2048,a.test,"question","main")
    V=teacher.config.vocab_size;d=a.hidden
    E=teacher.get_input_embeddings().weight.detach().float();O=teacher.get_output_embeddings().weight.detach().float()
    assert E.shape==O.shape and E.shape[0]==V and d<=E.shape[1]
    # Identical lexical prior for all candidates; joint right singular basis.
    torch.manual_seed(11)
    _,_,P=torch.svd_lowrank(torch.cat((E,O),0),q=min(d+12,E.shape[1]),niter=3)
    P=P[:,:d].contiguous();emb=(E@P).contiguous();head=(O@P).contiguous()
    # Cache teacher top128 plus residual mass, NOT full teacher distributions.
    topids=[];topval=[];tail=[]
    with torch.inference_mode():
        for x in train.split(4):
            probs=teacher(x[:,:-1],use_cache=False).logits.float().softmax(-1)
            v,i=probs.topk(min(128,V),dim=-1)
            topids.append(i);topval.append(v);tail.append((1-v.sum(-1)).clamp_min(0))
    I=torch.cat(topids);Q=torch.cat(topval);R=torch.cat(tail)
    assert (Q.sum(-1)+R-1).abs().max()<1e-5
    splits={"dev":dev,"iid":iid,"shift":shift}
    with torch.inference_mode():
        refs={s:[teacher(x[:,:-1],use_cache=False).logits.float() for x in data.split(2)] for s,data in splits.items()}
    report=dict(model=mid,revision=rev,dataset=ds,dataset_revision=dr,math_dataset=md,math_revision=mr,config=vars(a),teacher_params=count(teacher),teacher_fp32_bytes=4*count(teacher),hashes=dict(train=th,dev=dh,iid=ih,shift=sh),train_teacher_tail_mean=float(R.mean()),rows=[],scope="New student architecture; no original teacher retained at student inference. One seed development screen. Same lexical initialization, training examples and step counts; recurrent matched-size has higher computation. Coarse top128+tail training objective, full-vocab teacher KL evaluation. Story and math-question next-token quality, not frontier reasoning or full runtime memory/speed.")
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    def save():out.write_text(json.dumps(report,indent=2))
    def metrics(m,s):
        m.eval();n=ce=kl=agree=0;st=time.perf_counter()
        with torch.inference_mode():
            for x,q in zip(splits[s].split(2),refs[s]):
                y=m(x[:,:-1],use_cache=False).logits.float() if m is teacher else m(x[:,:-1]).float()
                ce+=F.cross_entropy(y.flatten(0,1),x[:,1:].flatten(),reduction="sum").item()
                kl+=F.kl_div(y.log_softmax(-1),q.softmax(-1),reduction="sum").item()
                agree+=(y.argmax(-1)==q.argmax(-1)).sum().item();n+=x[:,1:].numel()
        return dict(tokens=n,ce=ce/n,ppl=math.exp(min(ce/n,100)),teacher_kl=kl/n,top1_agreement=agree/n,seconds=time.perf_counter()-st)
    report["teacher"]={s:metrics(teacher,s) for s in splits};save()
    variants=[("untied","untied",a.width),("recurrent_equal_width","recurrent",a.width),("recurrent_matched_core_bytes","recurrent",width_for_budget(d,a.width,a.depth))]
    for name,mode,h in variants:
        torch.manual_seed(7);m=Student(V,d,h,a.depth,a.context,mode)
        with torch.no_grad():m.embed.weight.copy_(emb);m.head.weight.copy_(head)
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);gen=torch.Generator().manual_seed(29)
        best=None;bestscore=float("inf");beststep=0;st=time.perf_counter();history=[]
        for step in range(a.steps):
            m.train();ix=torch.randint(len(train),(2,),generator=gen);x=train[ix]
            y=m(x[:,:-1]);loss=loss_kl(y,I[ix],Q[ix],R[ix])+.1*F.cross_entropy(y.flatten(0,1),x[:,1:].flatten())
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            if (step+1)%60==0 or step+1==a.steps:
                row=metrics(m,"dev");history.append(dict(step=step+1,**row))
                if row["teacher_kl"]<bestscore:
                    bestscore=row["teacher_kl"];beststep=step+1;best={k:v.detach().clone() for k,v in m.state_dict().items()}
        assert best is not None
        b=io.BytesIO();np.savez(b,**{k:v.half().numpy() for k,v in best.items()});payload=b.getvalue()
        with np.load(io.BytesIO(payload)) as z:m.load_state_dict({k:torch.from_numpy(z[k]).float() for k in best})
        row=dict(method=name,width=h,params=count(m),core_params=sum(count(x) for x in m.blocks),executed_core_param_proxy=a.depth*core_params(d,h),fp16_npz_bytes=len(payload),best_step=beststep,dev_history=history,metrics={s:metrics(m,s) for s in splits},training_seconds=time.perf_counter()-st,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        report["rows"].append(row);save();print(row,flush=True)
        del m,opt,best,payload
if __name__=="__main__":main()
