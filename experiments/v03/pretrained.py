"""Unexecuted next-step harness: real pretrained language model, not Kimi.
Run from repository root: python experiments/v03/pretrained.py --text heldout.txt --out v03.csv
Use a held-out corpus not used to tune the methods. Internet required for first model download.
"""
import argparse, csv, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v02"))
from experiment import scalar, shared

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="roneneldan/TinyStories-8M")
    p.add_argument("--revision",default="main")
    p.add_argument("--text",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--tokens",type=int,default=8192)
    p.add_argument("--context",type=int,default=128)
    args=p.parse_args()
    torch.manual_seed(7); torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision).float().eval()
    ids=tok(Path(args.text).read_text(),return_tensors="pt",truncation=True,max_length=args.tokens).input_ids[0]
    windows=[ids[i:i+args.context+1].unsqueeze(0) for i in range(0,len(ids)-args.context,args.context)]
    if not windows: raise ValueError("Need at least context+1 tokens")
    targets=[]
    for name,mod in model.named_modules():
        if isinstance(mod,nn.Linear) and mod.weight.numel()%64==0 and any(k in name.lower() for k in ("mlp","ffn","feed_forward")):
            targets.append((name,mod.weight))
    if not targets: raise ValueError("No compatible MLP linear tensors; inspect architecture before proceeding")
    W=[v.detach().numpy().copy() for _,v in targets]
    fixed=sum(v.numel()*v.element_size() for v in model.parameters())-sum(w.nbytes for w in W)
    with torch.no_grad():
        teacher=[model(x[:,:-1]).logits.detach().cpu() for x in windows]
    rows=[]
    def evaluate(name,ws,nbytes):
        with torch.no_grad():
            for (_,v),w in zip(targets,ws):v.copy_(torch.from_numpy(w))
            ce=kl=agreement=count=0.
            for x,t in zip(windows,teacher):
                y=model(x[:,:-1]).logits
                ce+=nn.functional.cross_entropy(y.reshape(-1,y.shape[-1]),x[:,1:].reshape(-1),reduction="sum").item()
                kl+=nn.functional.kl_div(y.log_softmax(-1),t.softmax(-1),reduction="sum").item()
                agreement+=(y.argmax(-1)==t.argmax(-1)).sum().item();count+=y.shape[1]
        row=dict(model=args.model,revision=getattr(model.config,"_commit_hash",None) or args.revision,method=name,mlp_bytes=nbytes,total_weight_bytes=fixed+nbytes,tokens=int(count),ce=ce/count,kl=kl/count,agreement=agreement/count)
        rows.append(row);print(row,flush=True)
        with open(args.out,"w",newline="") as f:
            out=csv.DictWriter(f,fieldnames=list(row));out.writeheader();out.writerows(rows)
    evaluate("fp32",W,sum(w.nbytes for w in W))
    for b in (1,2,4,8):
        q=[scalar(w,b) for w in W];evaluate(f"scalar{b}",[x[0] for x in q],sum(x[1] for x in q))
    for block,b in ((4,4),(8,4),(8,8),(16,4)):
        for sparse in (0.,.005):
            ws=[None]*len(W);size=0
            for shape in sorted(set(w.shape for w in W)):
                idx=[i for i,w in enumerate(W) if w.shape==shape]
                q,n=shared([W[i] for i in idx],block,b,sparse,7);size+=n
                for i,w in zip(idx,q):ws[i]=w
            evaluate(f"sbdr_B{block}_K{1<<b}_s{sparse}",ws,size)
if __name__=="__main__":main()
