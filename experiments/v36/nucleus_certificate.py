"""PEA-036: certify top-p nucleus and exact sample with interval mass bounds.
No assertion of official Kimi sampler semantics, actual full vocab, or formal FP proof.
"""
import argparse, json, os, sys, resource
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v34"))
from residual_certificate import build,Reader,MODEL,REV,read_rows

def nucleus(scores,p):
    order=np.argsort(-scores,kind="stable")
    w=np.exp(scores[order]-np.max(scores))
    cum=np.cumsum(w)
    j=min(len(order),int(np.searchsorted(cum,p*cum[-1],side="left"))+1)
    return order[:j],w[:j]

def draw(ids,w,u):
    cum=np.cumsum(w)
    return int(ids[min(len(ids)-1,int(np.searchsorted(cum,u*cum[-1],side="right")))])

def certified(W,x,lo,hi,p,u,temp):
    # lo and hi are already temperature-scaled bounds on exact scores.
    n=len(lo);order=np.argsort(-hi,kind="stable")
    exact=np.empty(n,np.float64);done=0
    stages=[];shift=float(hi.max())
    # Floating point guard on mass comparisons. Strict separation and conservative
    # fallback are required; not directed-rounding interval arithmetic.
    for count in sorted(set([min(n,16*2**i) for i in range(1+int(np.ceil(np.log2(max(1,n/16)))))] + [n])):
        new=order[done:count];exact[new]=(W[new]@x)/temp;done=count
        known=order[:count]
        if count==n:
            ids,w=nucleus(exact,p)
            return dict(ids=ids,selected=draw(ids,w,u),fallback_rows=n,stages=stages+[count],certified_early=False)
        outside=order[count:]
        ranked=known[np.argsort(-exact[known],kind="stable")]
        w=np.exp(exact[ranked]-shift);cum=np.cumsum(w)
        outside_lo=float(np.exp(lo[outside]-shift).sum())
        outside_hi=float(np.exp(hi[outside]-shift).sum())
        zlo=float(cum[-1]+outside_lo);zhi=float(cum[-1]+outside_hi)
        guard=1e-12*max(zhi,1e-300)
        j=int(np.searchsorted(cum,p*zhi+guard,side="left"))+1
        stages.append(count)
        if j>len(ranked):continue
        before=float(cum[j-2]) if j>1 else 0.
        boundary=float(exact[ranked[j-1]])
        if before+guard<p*zlo and boundary>float(hi[outside].max())+1e-10:
            ids=ranked[:j]
            # Recompute relative to nucleus maximum to match reference scaling.
            ww=np.exp(exact[ids]-exact[ids].max())
            return dict(ids=ids,selected=draw(ids,ww,u),fallback_rows=count,stages=stages,certified_early=True)
    raise AssertionError("full fallback unreachable")

def fixture():
    rng=np.random.default_rng(36);n=0
    for v,d in [(37,64),(128,64)]:
        W=rng.normal(size=(v,d));Q,b,_,_=build(W,8,16)
        for _ in range(12):
            x=rng.normal(size=d);ref=W@x;near=Q@x;rad=b.astype(np.float64)@np.linalg.norm(x.reshape(-1,16),axis=1)+1e-9
            for p in [.5,.9,.95]:
                for temp in [.6,1.]:
                    u=rng.random();ids,w=nucleus(ref/temp,p)
                    got=certified(W,x,(near-rad)/temp,(near+rad)/temp,p,u,temp)
                    assert np.array_equal(ids,got["ids"]) and draw(ids,w,u)==got["selected"];n+=1
    return n

def main():
    a=argparse.ArgumentParser();a.add_argument("--self-test",action="store_true");a.add_argument("--out",default="output/nucleus.json");a=a.parse_args()
    checks=fixture();print("fixture comparisons",checks,flush=True)
    if a.self_test:return
    rd=Reader(MODEL,REV);rng=np.random.default_rng(3607);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(model=MODEL,revision=REV,fixtures=checks,tensors=[],rows=[],scope="Actual Kimi 4096 output-head rows, 8 proxy inputs, not real final hidden states or full vocabulary. FP64 reference, conventional nucleus p in .5/.9/.95 and temperature .6/1.0; stable sort, shared uniform. Exact-real mass and rank certificate with empirical floating-point guard. Full fallback if undecidable. Q8 packed codes, FP16 scales, FP32 residual norms and FP64 row norms counted; logical original BF16 fallback bytes only, no measured I/O or speed. Does not establish official Kimi sampling equivalence.")
    def save():
        report["range_bytes"]=rd.bytes;report["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out.write_text(json.dumps(report,indent=2))
    names=[k for k in rd.index if k.endswith("lm_head.weight")]
    embs=[k for k in rd.index if k.endswith("embed_tokens.weight") and "language_model" in k]
    assert len(names)==len(embs)==1
    name=names[0];_,hh=rd.header(rd.index[name]);V,D=hh[name]["shape"];assert D==7168 and hh[name]["dtype"]=="BF16"
    pieces=[]
    for first in [0,V//4,V//2,3*V//4]:
        w,m=read_rows(rd,name,first,1024);pieces.append(w);report["tensors"].append(m)
    W=np.concatenate(pieces).astype(np.float64);del pieces
    x=rng.standard_normal((4,D),dtype=np.float32);x=(x.view(np.uint32)&0xffff0000).view(np.float32)
    xe,m=read_rows(rd,embs[0],876,4);report["tensors"].append(m)
    xe=xe/np.sqrt(np.mean(xe.astype(np.float64)**2,axis=1,keepdims=True));X=np.concatenate([x,xe]).astype(np.float64)
    wn=np.linalg.norm(W,axis=1);uniform=rng.random((len(X),3,2))
    for block in [64,256]:
        Q,bound,packed,sc=build(W,8,block)
        qbytes=bound.nbytes+packed.nbytes+sc.nbytes+wn.nbytes
        for i,x in enumerate(X):
            near=Q@x;ref=W@x
            rad=bound.astype(np.float64)@np.linalg.norm(x.reshape(-1,block),axis=1)
            rad+=1e-10*(1+abs(near)+rad+wn*np.linalg.norm(x))
            for j,p in enumerate([.5,.9,.95]):
                for k,temp in enumerate([.6,1.]):
                    u=float(uniform[i,j,k])
                    ids,w=nucleus(ref/temp,p)
                    got=certified(W,x,(near-rad)/temp,(near+rad)/temp,p,u,temp)
                    match=bool(np.array_equal(ids,got["ids"]) and draw(ids,w,u)==got["selected"])
                    report["rows"].append(dict(block=block,input=i,family="synthetic" if i<4 else "embedding_proxy",p=p,temp=temp,nucleus_size=len(ids),fallback_rows=got["fallback_rows"],stages=got["stages"],certified_early=got["certified_early"],match=match,logical_total_fraction=(qbytes+got["fallback_rows"]*D*2)/(len(W)*D*2)))
        save()
    summary=[]
    for block in [64,256]:
        for p in [.5,.9,.95]:
            for temp in [.6,1.]:
                rr=[r for r in report["rows"] if (r["block"],r["p"],r["temp"])==(block,p,temp)]
                summary.append(dict(block=block,p=p,temp=temp,n=len(rr),matches=sum(r["match"] for r in rr),early=sum(r["certified_early"] for r in rr),mean_nucleus=float(np.mean([r["nucleus_size"] for r in rr])),mean_fallback=float(np.mean([r["fallback_rows"] for r in rr])),mean_logical_total_fraction=float(np.mean([r["logical_total_fraction"] for r in rr]))))
    report["summary"]=summary;save()
    print(json.dumps(dict(n=len(report["rows"]),matches=sum(r["match"] for r in report["rows"]),summary=summary,range_bytes=rd.bytes)),flush=True)
    assert all(r["match"] for r in report["rows"])
if __name__=="__main__":main()
