"""PEA-022: real token-conditioned expert output geometry and exact-routing cache trace.
Small pretrained MoE only. No Kimi equivalence, no measured storage throughput.
Train-fit linear output subspaces; untouched IID and math-domain evaluation.
"""
import argparse, collections, hashlib, heapq, json, os, resource, time
from pathlib import Path
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
import torch

def rel(pred,y):
    return float((pred-y).double().norm()/y.double().norm().clamp_min(1e-30))

def spectrum(train,tests,ranks):
    # Fit on training outputs ONLY. Centered affine subspace includes one mean vector.
    A=torch.as_tensor(train,dtype=torch.float32)
    mean=A.mean(0)
    _,s,V=torch.linalg.svd(A-mean,full_matrices=False)
    energy=s.double().square().cumsum(0)/s.double().square().sum().clamp_min(1e-30)
    rows=[]
    for rank in ranks:
        if rank>len(s):continue
        Q=V[:rank]
        row=dict(rank=rank,train_centered_energy=float(energy[rank-1]),fp16_basis_bytes=2*(Q.numel()+mean.numel()))
        for label,test in tests.items():
            if len(test)==0:row[label]=None;continue
            y=torch.as_tensor(test,dtype=torch.float32)
            pred=((y-mean)@Q.T)@Q+mean
            row[label]=rel(pred,y)
        rows.append(row)
    return rows

def cache_trace(trace,sizes,cap,policy):
    # No disk simulation: count compulsory/repeated requested expert bytes.
    # Belady with equal-size experts only; report as oracle, not deployable.
    if policy=="belady" and len(set(sizes.values()))!=1:
        raise ValueError("Belady assumes equal sizes")
    cache=collections.OrderedDict(); used=hits=miss=0
    positions=collections.defaultdict(collections.deque)
    if policy=="belady":
        for i,k in enumerate(trace):positions[k].append(i)
    for i,k in enumerate(trace):
        n=sizes[k]
        if policy=="belady":positions[k].popleft()
        if k in cache:
            hits+=n;cache.move_to_end(k);continue
        miss+=n
        if n>cap:continue
        if policy=="belady" and used+n>cap:
            # Bypass if this request has the furthest next use, including never.
            candidates=list(cache)+[k]
            evict=max(candidates,key=lambda x:positions[x][0] if positions[x] else len(trace)+1)
            if evict==k:continue
            del cache[evict];used-=sizes[evict]
        else:
            while cache and used+n>cap:
                j,_=cache.popitem(last=False);used-=sizes[j]
        cache[k]=None;used+=n
        assert used<=cap
    return dict(policy=policy,capacity_bytes=cap,requested_bytes=hits+miss,miss_bytes=miss,hit_fraction=hits/max(1,hits+miss))

def smoke():
    g=torch.Generator().manual_seed(3)
    basis=torch.randn(3,32,generator=g)
    a=torch.randn(128,3,generator=g)@basis
    b=torch.randn(64,3,generator=g)@basis
    rows=spectrum(a,{"iid":b},[1,3,8])
    assert rows[1]["iid"]<1e-5
    t=[0,1,2,0,1,2];sz={i:4 for i in range(3)}
    assert cache_trace(t,sz,0,"lru")["miss_bytes"]==24
    assert cache_trace(t,sz,12,"lru")["miss_bytes"]==12
    assert cache_trace(t,sz,8,"belady")["miss_bytes"]<=cache_trace(t,sz,8,"lru")["miss_bytes"]
    print("rank and cache fixtures passed",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="output/trace.json")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--train",type=int,default=128)
    p.add_argument("--test",type=int,default=48)
    p.add_argument("--context",type=int,default=64)
    a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(7);smoke()
    if a.self_test:return
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from datasets import load_dataset
    from huggingface_hub import HfApi
    mid="FlameF0X/TinyMoE-100m-2x8-retrained"; rev="0c1d097c964b949bc0092fa8e99c88c325421167"
    ds="roneneldan/TinyStories";dr="f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
    mathds="openai/gsm8k";mathrev="740312add88f781978c0658806c59bc2815b9866"
    tok=AutoTokenizer.from_pretrained(mid,revision=rev)
    model=AutoModelForCausalLM.from_pretrained(mid,revision=rev,torch_dtype=torch.float32,attn_implementation="eager").eval()
    layers=model.model.layers
    chosen=sorted(set([0,len(layers)//2,len(layers)-1]))
    experts={(i,j):m for i,l in enumerate(layers) for j,m in enumerate(l.block_sparse_moe.experts)}
    sizes={k:sum(p.numel()*p.element_size() for p in m.parameters()) for k,m in experts.items()}
    nonexpert=sum(p.numel()*p.element_size() for p in model.parameters())-sum(sizes.values())
    k=model.config.num_experts_per_tok
    report=dict(model=mid,revision=rev,dataset=ds,dataset_revision=dr,math_dataset=mathds,math_revision=mathrev,config=vars(a),layer_count=len(layers),chosen_layers=chosen,expert_bytes={str(key):v for key,v in sizes.items()},nonexpert_fp32_bytes=nonexpert,geometry=[],cache=[],hashes={},scope="Actual causal text-token states of a small pretrained MoE, not Kimi. Full-prefix forward router traces; no generated decode or physical IO measurement. Train-fitted affine output projection with oracle access to true test output: optimistic floor for that subspace, not a compressed inference implementation.")
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    def save():out.write_text(json.dumps(report,indent=2))
    save()
    used=set()
    def texts(name,revision,split,skip,n,field,subset=None):
        kwargs=dict(revision=revision,split=split,streaming=True)
        data=load_dataset(name,subset,**kwargs) if subset else load_dataset(name,**kwargs)
        rows=[];hs=[]
        for row in data.skip(skip):
            t=row[field];h=hashlib.sha256(t.encode()).hexdigest()
            ids=tok(t,truncation=True,max_length=a.context).input_ids
            if h in used or len(ids)<16:continue
            used.add(h);rows.append(ids);hs.append(h)
            if len(rows)==n:break
        if len(rows)!=n:raise RuntimeError("insufficient distinct inputs")
        return rows,hs
    train,h1=texts(ds,dr,"train",16384,a.train,"text")
    iid,h2=texts(ds,dr,"validation",16384,a.test,"text")
    # Use GSM8K TRAIN questions as an independent input-domain shift, never test answers.
    shift,h3=texts(mathds,mathrev,"train",512,a.test,"question","main")
    report["hashes"]=dict(train=h1,iid=h2,shift=h3);save()
    current=None
    buckets={s:{key:[] for key in experts if key[0] in chosen} for s in ("train","iid","shift")}
    totals={s:collections.Counter() for s in buckets}
    hooks=[]
    def hook(key):
        def fn(module,inp,y):
            # Cap samples per expert per split to bound host memory. Keep first 1024.
            dest=buckets[current][key];totals[current][key]+=int(y.shape[0])
            count=sum(len(a) for a in dest)
            if count<1024:dest.append(y.detach().reshape(-1,y.shape[-1])[:1024-count].cpu().clone())
        return fn
    for key,m in experts.items():
        if key[0] in chosen:hooks.append(m.register_forward_hook(hook(key)))
    for name,seqs in (("train",train),("iid",iid),("shift",shift)):
        current=name;trace=[];overlaps=[];n_tokens=0;st=time.perf_counter()
        with torch.inference_mode():
            for ids in seqs:
                o=model(torch.tensor([ids]),use_cache=False,output_router_logits=True)
                routes=[x.topk(k,dim=-1).indices.cpu().numpy() for x in o.router_logits]
                assert len(routes)==len(layers) and all(len(r)==len(ids) for r in routes)
                # Emulate token-major causal decode order across all layers.
                # Sequence boundaries are retained as independent cache-reset traces.
                seqtrace=[]
                for t in range(len(ids)):
                    for l,rs in enumerate(routes):
                        seqtrace.extend((l,int(e)) for e in rs[t])
                trace.append(seqtrace);n_tokens+=len(ids)
                for rs in routes:
                    overlaps.extend(len(set(x)&set(y))/k for x,y in zip(rs,rs[1:]))
        report.setdefault("trace_summary",{})[name]=dict(tokens=n_tokens,requests=sum(map(len,trace)),mean_adjacent_route_overlap=float(np.mean(overlaps)),seconds=time.perf_counter()-st)
        if name!="train":
            unit=min(sizes.values())
            for cap in (0,unit,4*unit,16*unit,32*unit,sum(sizes.values())//2,sum(sizes.values())):
                for policy in ("lru","belady"):
                    if policy=="belady" and len(set(sizes.values()))!=1:continue
                    rows=[cache_trace(t,sizes,cap,policy) for t in trace]
                    req=sum(r["requested_bytes"] for r in rows);miss=sum(r["miss_bytes"] for r in rows)
                    report["cache"].append(dict(split=name,policy=policy,capacity_bytes=cap,requested_bytes=req,miss_bytes=miss,miss_bytes_per_token=miss/n_tokens,hit_fraction=1-miss/req))
        save()
    for h in hooks:h.remove()
    for key in buckets["train"]:
        x=buckets["train"][key]
        if not x or sum(len(v) for v in x)<32:continue
        A=torch.cat(x);test={s:torch.cat(buckets[s][key]) if buckets[s][key] else torch.empty(0,A.shape[-1]) for s in ("iid","shift")}
        rows=spectrum(A,test,[1,4,8,16,32,64,128,256])
        report["geometry"].append(dict(layer=key[0],expert=key[1],hidden=A.shape[-1],train_samples=len(A),iid_samples=len(test["iid"]),shift_samples=len(test["shift"]),actual_counts={s:totals[s][key] for s in totals},rows=rows));save()
    report["peak_process_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024;save()
    assert report["geometry"],"no selected expert outputs"
    print(json.dumps(dict(trace_summary=report["trace_summary"],cache=report["cache"],geometry_cases=len(report["geometry"]),peak_process_rss_mib=report["peak_process_rss_mib"])),flush=True)
if __name__=="__main__":main()
