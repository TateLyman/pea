"""PEA-032: staged certified output projection on real pretrained teacher.
Compare wall time and candidate fraction with a dense FP64 matvec reference.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import argparse, hashlib, json, resource, time
from pathlib import Path
import numpy as np

class Screen:
    def __init__(self,w,k,block=32):
        self.v,self.d=w.shape;self.k=k
        self.order=np.argsort(-np.linalg.norm(w,axis=0),kind="stable")
        self.first=np.ascontiguousarray(w[:,self.order[:k]])
        self.tail=np.ascontiguousarray(w[:,self.order[k:]])
        self.fullnorm=np.linalg.norm(w,axis=1)
        self.groups=[slice(i,min(i+block,self.d-k)) for i in range(0,self.d-k,block)]
        self.norms=np.ascontiguousarray(np.stack([np.linalg.norm(self.tail[:,s],axis=1) for s in self.groups],axis=1))
        self.one=np.linalg.norm(self.tail,axis=1)
    def select(self,h,noise,w,mode):
        a,b=h[self.order[:self.k]],h[self.order[self.k:]]
        p=self.first@a+noise
        if mode=="single":r=self.one*np.linalg.norm(b)
        else:r=self.norms@np.array([np.linalg.norm(b[s]) for s in self.groups])
        r+=1e-10*(1+abs(p)+r+self.fullnorm*np.linalg.norm(h)+abs(noise))
        c=np.flatnonzero(p+r>=(p-r).max())
        # Retain full original-order exact dot for survivors; no partial
        # summation equivalence assumption. Full candidate bytes counted.
        exact=w[c]@h+noise[c]
        return int(c[np.argmax(exact)]),len(c)
    def bytes(self):
        return sum(x.nbytes for x in (self.order,self.first,self.tail,self.fullnorm,self.norms,self.one))

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default="output/bench.json");p.add_argument("--self-test",action="store_true");a=p.parse_args()
    rng=np.random.default_rng(3207)
    w=rng.normal(size=(128,64));s=Screen(w,32,8)
    for _ in range(32):
        h=rng.normal(size=64);noise=rng.gumbel(size=128)
        for mode in ("single","block"):
            assert s.select(h,noise,w,mode)[0]==int((w@h+noise).argmax())
    print("64 fixtures passed",flush=True)
    if a.self_test:return
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(2)
    mid="FlameF0X/TinyMoE-100m-2x8-retrained";rev="0c1d097c964b949bc0092fa8e99c88c325421167"
    tok=AutoTokenizer.from_pretrained(mid,revision=rev)
    model=AutoModelForCausalLM.from_pretrained(mid,revision=rev,torch_dtype=torch.float32,attn_implementation="eager").eval()
    head=model.get_output_embeddings()
    w=np.ascontiguousarray(head.weight.detach().numpy(),dtype=np.float64)
    bias=np.zeros(w.shape[0]) if head.bias is None else head.bias.detach().numpy().astype(np.float64)
    prompts=["Explain why the sky appears blue.","def merge_sorted(a, b):\n    result = []\n","La lluvia caía lentamente sobre la ciudad.","The committee rejected the proposal because","A train travels 75 km in 45 minutes. Find its speed.","Once upon a time, a small fox lived near a river.","日本語を勉強しています。","Given a directed graph, find a topological order."]
    cases=[]
    with torch.inference_mode():
        for i,prompt in enumerate(prompts):
            ids=tok(prompt,return_tensors="pt").input_ids
            o=model(ids,use_cache=False,output_hidden_states=True)
            for pos in sorted({ids.shape[1]//2,ids.shape[1]-1}):
                h=o.hidden_states[-1][0,pos].numpy().astype(np.float64)
                ref=o.logits[0,pos].numpy().astype(np.float64)
                delta=float(abs(w@h+bias-ref).max())
                if delta>0.01:raise RuntimeError(f"head reconstruction mismatch {delta}")
                cases.append((i,pos,h,ref,delta))
    del model,head
    v,d=w.shape;k=d//2
    start=time.perf_counter();screen=Screen(w,k);setup=time.perf_counter()-start
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(model=mid,revision=rev,shape=list(w.shape),weight_sha256=hashlib.sha256(w.tobytes()).hexdigest(),reference_weight_bytes=w.nbytes,screen_bytes=screen.bytes(),setup_seconds=setup,prompts=prompts,rows=[],scope="Actual small pretrained teacher hidden states. FP64 head reference, not native GPU, Kimi or whole-model equivalence. Greedy and full categorical Gumbel-max T=1. Precomputed screening tables, actual CPU wall times, no disk I/O; full original matrix retained for fallback. Extra memory includes duplicate weight partitions. Three repeats, warmed paths, two CPU threads. Candidate count and byte proxy exclude activations, masks, noise and temporary buffers.")
    for i,pos,h,ref,delta in cases:
        for sampling in ("greedy","gumbel"):
            noise=bias.copy() if sampling=="greedy" else bias+rng.gumbel(size=v)
            exact=int(np.argmax(w@h+noise))
            native=int(np.argmax(ref+noise-bias))
            methods=["dense","single","block"]
            # Warm each then interleave measurement to reduce order bias.
            for mode in methods:
                if mode=="dense":int(np.argmax(w@h+noise))
                else:screen.select(h,noise,w,mode)
            times={m:[] for m in methods};results={}
            for _ in range(3):
                for mode in rng.permutation(methods):
                    t=time.perf_counter()
                    if mode=="dense":got,n=int(np.argmax(w@h+noise)),v
                    else:got,n=screen.select(h,noise,w,mode)
                    times[mode].append(time.perf_counter()-t)
                    assert got==exact
                    results[mode]=n
            for mode in methods:
                n=results[mode]
                proxy=1.0 if mode=="dense" else (v*k+n*d+v*(2+(1 if mode=="single" else len(screen.groups))))/(v*d)
                row=dict(prompt=i,pos=pos,sampling=sampling,mode=mode,exact=exact,native=native,native_match=native==exact,reference_max_delta=delta,candidates=n,weight_and_norm_read_proxy=proxy,seconds=times[mode],median_seconds=float(np.median(times[mode])))
                report["rows"].append(row)
            out.write_text(json.dumps(report,indent=2))
    report["summary"]=[]
    for sampling in ("greedy","gumbel"):
        for mode in ("dense","single","block"):
            rr=[r for r in report["rows"] if r["sampling"]==sampling and r["mode"]==mode]
            report["summary"].append(dict(sampling=sampling,mode=mode,n=len(rr),native_matches=sum(r["native_match"] for r in rr),mean_candidates=float(np.mean([r["candidates"] for r in rr])),mean_proxy=float(np.mean([r["weight_and_norm_read_proxy"] for r in rr])),median_seconds=float(np.median([r["median_seconds"] for r in rr]))))
    report["peak_process_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ("rows","prompts")}),flush=True)
if __name__=="__main__":main()
