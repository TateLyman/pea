"""PEA-033: actual Kimi output-head slices and complete routers.
No full model or real hidden states. Bounded HTTP range downloads, no weight redistribution.
"""
import argparse, hashlib, json, os, resource, sys, time
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v07"))
from structure import Reader,MODEL,REV

def read_rows(rd,name,first,count):
    shard=rd.index[name];base,header=rd.header(shard);t=header[name]
    shape=t["shape"];dtype=t["dtype"]
    if len(shape)!=2 or not 0<=first<first+count<=shape[0]:raise ValueError((name,t,first,count))
    item={"BF16":2,"F32":4,"F16":2}.get(dtype)
    if item is None:raise ValueError(("unsupported dtype",name,t))
    lo,hi=t["data_offsets"];stride=shape[1]*item
    assert hi-lo==shape[0]*stride
    start=lo+first*stride;size=count*stride
    raw=b"".join(rd.get(shard,base+start+i,min(8*1024**2,size-i)) for i in range(0,size,8*1024**2))
    if dtype=="BF16":x=(np.frombuffer(raw,dtype="<u2").astype(np.uint32)<<16).view(np.float32)
    else:x=np.frombuffer(raw,dtype="<f4" if dtype=="F32" else "<f2").astype(np.float32)
    x=x.reshape(count,shape[1]);assert np.isfinite(x).all()
    return x,dict(name=name,shape=shape,dtype=dtype,first=first,count=count,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))

def vector(rd,name):
    shard=rd.index[name];base,h=rd.header(shard);t=h[name];lo,hi=t["data_offsets"]
    raw=rd.get(shard,base+lo,hi-lo)
    if t["dtype"]=="BF16":x=(np.frombuffer(raw,dtype="<u2").astype(np.uint32)<<16).view(np.float32)
    elif t["dtype"]=="F32":x=np.frombuffer(raw,dtype="<f4")
    else:raise ValueError(t)
    return x.astype(np.float64).reshape(-1),dict(name=name,dtype=t["dtype"],shape=t["shape"],sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))

def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-709,709)))
def ordered_top(scores,k):
    return np.argsort(-scores,kind="stable")[:k]

def screen(W,X,offset,mode,block=256):
    # Float64 proxy reference. Exact-real Cauchy-Schwarz bounds with conservative
    # empirical floating point guard; not a formal directed-rounding proof.
    W=np.ascontiguousarray(W,dtype=np.float64);X=np.ascontiguousarray(X,dtype=np.float64)
    n,d=W.shape;assert d%block==0
    B=d//block;K=16 if mode=="router" else 1
    Wb=W.reshape(n,B,block);norm=np.linalg.norm(Wb,axis=2)
    full=W@X.T
    rows=[]
    for i,x in enumerate(X):
        noise=offset[i] if mode!="router" else offset
        ref=ordered_top(sigmoid(full[:,i])+noise if mode=="router" else full[:,i]+noise,K)
        xb=x.reshape(B,block);xn=np.linalg.norm(xb,axis=1)
        for policy in ["fixed","activation_norm"]:
            order=np.arange(B) if policy=="fixed" else np.argsort(-xn,kind="stable")
            for fraction in [.25,.5,.75]:
                q=max(1,int(B*fraction));a=order[:q];b=order[q:]
                partial=np.zeros(n,dtype=np.float64)
                for j in a:partial+=Wb[:,j,:]@xb[j]
                # Compare one global remaining norm to tighter sum of block bounds.
                global_radius=np.sqrt((norm[:,b]**2).sum(axis=1))*np.linalg.norm(xn[b])
                block_radius=norm[:,b]@xn[b]
                guard=1e-10*(1+np.abs(partial)+np.linalg.norm(W,axis=1)*np.linalg.norm(x))
                for label,radius in [("global",global_radius+guard),("block",block_radius+guard)]:
                    lower=partial-radius;upper=partial+radius
                    if mode=="router":lower=sigmoid(lower)+noise;upper=sigmoid(upper)+noise
                    else:lower+=noise;upper+=noise
                    threshold=np.partition(lower,-K)[-K]
                    ids=np.flatnonzero(upper>=threshold)
                    scores=W[ids]@x
                    scores=sigmoid(scores)+noise[ids] if mode=="router" else scores+noise[ids]
                    selected=ids[ordered_top(scores,K)]
                    # Ideal reuse of partial products; does not count metadata/I/O.
                    proxy=(n*q+len(ids)*(B-q))/(n*B)
                    rows.append(dict(input=i,mode=mode,policy=policy,fraction=q/B,bound=label,candidates=len(ids),rows=n,top_k=K,match=bool(np.array_equal(ref,selected)),ideal_weight_fraction=proxy))
    return rows,dict(norm_table_bytes=norm.nbytes,weights_fp64_bytes=W.nbytes,blocks=B,block=block)

def smoke():
    rng=np.random.default_rng(33);W=rng.normal(size=(32,32));X=rng.normal(size=(3,32))
    a,_=screen(W,X,np.zeros(32),"router",8)
    b,_=screen(W,X,rng.gumbel(size=(3,32)),"gumbel",8)
    assert all(r["match"] for r in a+b)
    return len(a+b)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default="output/kimi_screen.json");p.add_argument("--self-test",action="store_true");a=p.parse_args()
    n=smoke();print("fixture comparisons",n,flush=True)
    if a.self_test:return
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    rd=Reader(MODEL,REV);rng=np.random.default_rng(3307)
    report=dict(model=MODEL,revision=REV,fixture_comparisons=n,tensors=[],rows=[],cases=[],scope="Actual pinned Kimi dense router tensors and sampled output head rows only. Synthetic BF16-rounded isotropic and real embedding-row proxy inputs, not genuine routed hidden states. FP64 reference, greedy within subset/Gumbel within subset and complete router top16; not full-vocab sampling or native GPU parity. Ideal weight fraction excludes bounds and overhead; no measured I/O or end-to-end memory/speed claim.")
    def save():
        report["downloaded_range_bytes"]=rd.bytes
        report["peak_process_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out.write_text(json.dumps(report,indent=2))
    names=[k for k in rd.index if k.endswith("lm_head.weight")]
    embeddings=[k for k in rd.index if k.endswith("embed_tokens.weight") and "language_model" in k]
    report["head_candidates"]=names;report["embedding_candidates"]=embeddings;save()
    if len(names)!=1 or len(embeddings)!=1:raise RuntimeError("ambiguous head/embedding name")
    name=names[0];emb=embeddings[0];_,hh=rd.header(rd.index[name]);shape=hh[name]["shape"];V,D=shape
    assert D==7168 and V>=4096
    report["full_head_metadata"]=hh[name];save()
    # Two independent input families; embeddings are only a proxy, not final hidden state.
    x=rng.standard_normal((4,D),dtype=np.float32)
    x=(x.view(np.uint32)&0xffff0000).view(np.float32)
    xe,meta=read_rows(rd,emb,100,4);report["tensors"].append(meta)
    xe=xe/np.sqrt(np.mean(xe.astype(np.float64)**2,axis=1,keepdims=True))
    X=np.concatenate([x,xe])
    for layer in [1,47,92]:
        prefix=f"language_model.model.layers.{layer}.block_sparse_moe."
        W,m=read_rows(rd,prefix+"gate.weight",0,896)
        bias,b=vector(rd,prefix+"gate.e_score_correction_bias")
        assert W.shape==(896,D) and bias.shape==(896,)
        report["tensors"] += [m,b]
        rr,mm=screen(W,X,bias,"router")
        report["rows"] += [dict(case=f"router_{layer}",input_family="synthetic" if r["input"]<4 else "embedding_proxy",**r) for r in rr]
        report["cases"].append(dict(case=f"router_{layer}",**mm));save()
    W=[]
    for first in [0,V//4,V//2,3*V//4]:
        w,m=read_rows(rd,name,first,1024);W.append(w);report["tensors"].append(m)
    W=np.concatenate(W)
    for mode in ["greedy","gumbel"]:
        noise=np.zeros((len(X),len(W))) if mode=="greedy" else rng.gumbel(size=(len(X),len(W)))
        rr,mm=screen(W,X,noise,mode)
        report["rows"] += [dict(case="head_subset",input_family="synthetic" if r["input"]<4 else "embedding_proxy",**r) for r in rr]
        report["cases"].append(dict(case="head_subset",mode=mode,**mm));save()
    summary=[]
    for case in sorted(set(r["case"] for r in report["rows"])):
        for mode in sorted(set(r["mode"] for r in report["rows"] if r["case"]==case)):
            for family in ["synthetic","embedding_proxy"]:
                for bound in ["global","block"]:
                    for policy in ["fixed","activation_norm"]:
                        for frac in sorted(set(r["fraction"] for r in report["rows"])):
                            rr=[r for r in report["rows"] if (r["case"],r["mode"],r["input_family"],r["bound"],r["policy"],r["fraction"])==(case,mode,family,bound,policy,frac)]
                            if rr:summary.append(dict(case=case,mode=mode,family=family,bound=bound,policy=policy,fraction=frac,n=len(rr),matches=sum(r["match"] for r in rr),mean_weight_fraction=float(np.mean([r["ideal_weight_fraction"] for r in rr]))))
    report["summary"]=summary;save()
    print(json.dumps(dict(n=len(report["rows"]),matches=sum(r["match"] for r in report["rows"]),best=sorted(summary,key=lambda s:s["mean_weight_fraction"])[:20],range_bytes=rd.bytes,full_head=report["full_head_metadata"])),flush=True)
    assert all(r["match"] for r in report["rows"])
if __name__=="__main__":main()
