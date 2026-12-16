"""PEA-034: low-bit approximate head plus exact BF16 fallback with residual bounds.
Quantized data are actually packed and roundtrip checked. No full-model claim.
"""
import argparse,hashlib,json,os,resource,sys
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v33"))
from kimi_screen import Reader,MODEL,REV,read_rows,vector,sigmoid,ordered_top

def pack(c,bits):
    assert c.dtype==np.uint8 and c.size%(8//bits)==0
    z=c.reshape(-1,8//bits);out=np.zeros(len(z),np.uint8)
    for i in range(z.shape[1]):out|=z[:,i]<<(i*bits)
    return out

def unpack(p,bits,shape):
    a=np.stack([(p>>(i*bits))&((1<<bits)-1) for i in range(8//bits)],axis=-1)
    return a.reshape(shape)

def build(W,bits,block):
    n,d=W.shape;assert d%block==0
    qmax=(1<<(bits-1))-1
    a=W.reshape(n,d//block,block).astype(np.float64)
    # Scale is rounded to the actually stored FP16 value before coding.
    sc=(np.max(abs(a),axis=-1)/qmax).astype(np.float16)
    sc=np.where(sc==0,np.float16(1),sc).astype(np.float16)
    assert np.isfinite(sc).all()
    q=np.rint(a/sc.astype(np.float64)[...,None]).clip(-qmax,qmax).astype(np.int16)
    p=pack((q+qmax).astype(np.uint8),bits)
    u=unpack(p,bits,q.shape).astype(np.int16)-qmax
    assert np.array_equal(u,q)
    approx=u.astype(np.float64)*sc.astype(np.float64)[...,None]
    delta=a-approx
    # Store norm bounds as upward-rounded FP32, not uncounted FP64 metadata.
    norm=np.linalg.norm(delta,axis=-1)
    bound=np.nextafter(norm.astype(np.float32),np.float32(np.inf))
    assert np.all(bound.astype(np.float64)>=norm)
    return approx.reshape(n,d),bound,p,sc

def evaluate(W,X,bits,block,case,bias,rng,original_item=2):
    W=W.astype(np.float64);X=X.astype(np.float64);n,d=W.shape
    Q,bound,packed,sc=build(W,bits,block)
    # Use real packed size and actual storage overheads.
    bbytes=bound.nbytes; qbytes=packed.nbytes+sc.nbytes+bbytes
    full=W@X.T;near=Q@X.T
    rn=np.linalg.norm(X.reshape(len(X),d//block,block),axis=-1)
    rows=[];wnorm=np.linalg.norm(W,axis=1)
    for i,x in enumerate(X):
        R=bound.astype(np.float64)@rn[i]
        R+=1e-10*(1+np.abs(near[:,i])+R+wnorm*np.linalg.norm(x))
        modes=[("router",bias)] if bias is not None else [("greedy",np.zeros(n)),("gumbel",rng[i])]
        for mode,noise in modes:
            K=16 if mode=="router" else 1
            def score(z,no):
                return sigmoid(z)+no if mode=="router" else z+no
            ref=ordered_top(score(full[:,i],noise),K)
            lower=score(near[:,i]-R,noise);upper=score(near[:,i]+R,noise)
            ids=np.flatnonzero(upper>=np.partition(lower,-K)[-K])
            exact=score(W[ids]@x,noise[ids])
            chosen=ids[ordered_top(exact,K)]
            # Actual packed representation and norm table sizes, plus logical
            # exact fallback reads assuming each candidate BF16 row read once.
            fallback=len(ids)*d*original_item
            total=qbytes+fallback
            rows.append(dict(case=case,input=i,family="synthetic" if i<4 else "embedding_proxy",mode=mode,bits=bits,block=block,candidates=len(ids),rows=n,match=bool(np.array_equal(ref,chosen)),uncertified_approx_match=bool(np.array_equal(ref,ordered_top(score(near[:,i],noise),K))),packed_bytes=packed.nbytes,scale_bytes=sc.nbytes,bound_bytes=bbytes,fallback_bytes=fallback,logical_total_fraction=total/(n*d*original_item),max_radius=float(R.max()),median_radius=float(np.median(R))))
    return rows

def smoke():
    rng=np.random.default_rng(34);W=rng.normal(size=(37,64)).astype(np.float32);X=rng.normal(size=(8,64))
    rows=[]
    for b in [2,4,8]:
        for block in [8,16]:
            rows+=evaluate(W,X,b,block,"fixture",None,rng.gumbel(size=(len(X),len(W))))
            rows+=evaluate(W,X,b,block,"fixture_router",rng.normal(size=len(W)),None)
    assert all(r["match"] for r in rows)
    return len(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--out",default="output/residual.json");a=p.parse_args()
    fixtures=smoke();print("fixture comparisons",fixtures,flush=True)
    if a.self_test:return
    rd=Reader(MODEL,REV);rng=np.random.default_rng(3307);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(model=MODEL,revision=REV,fixture_comparisons=fixtures,tensors=[],rows=[],scope="Pinned real Kimi one complete router and 4096 sampled head rows. Four BF16-truncated isotropic and four normalized embedding proxies, no real final activations. Actual packed 2/4/8-bit codes and FP16 scales, FP32 upward-rounded residual block norms. FP64 comparison, empirical numerical guard not native precision proof. Logical traffic = full packed representation plus bounds/scales plus exact original candidate rows; not physical I/O or latency. Full teacher weights needed for fallback, not compressed standalone model.")
    def save():
        report["downloaded_range_bytes"]=rd.bytes;report["peak_process_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out.write_text(json.dumps(report,indent=2))
    names=[k for k in rd.index if k.endswith("lm_head.weight")]
    embeddings=[k for k in rd.index if k.endswith("embed_tokens.weight") and "language_model" in k]
    assert len(names)==len(embeddings)==1
    name=names[0];_,hh=rd.header(rd.index[name]);V,D=hh[name]["shape"];assert D==7168 and hh[name]["dtype"]=="BF16"
    x=rng.standard_normal((4,D),dtype=np.float32);x=(x.view(np.uint32)&0xffff0000).view(np.float32)
    xe,m=read_rows(rd,embeddings[0],100,4);report["tensors"].append(m)
    xe=xe/np.sqrt(np.mean(xe.astype(np.float64)**2,axis=1,keepdims=True));X=np.concatenate([x,xe])
    prefix="language_model.model.layers.47.block_sparse_moe."
    W,m=read_rows(rd,prefix+"gate.weight",0,896);bias,b=vector(rd,prefix+"gate.e_score_correction_bias");report["tensors"] += [m,b]
    assert m["dtype"] in ("BF16","F32","F16") and W.shape==(896,D)
    item=4 if m["dtype"]=="F32" else 2
    for bits in [2,4,8]:
        for block in [64,256]:
            report["rows"]+=evaluate(W,X,bits,block,"router47",bias,None,item);save()
    del W
    pieces=[]
    for first in [0,V//4,V//2,3*V//4]:
        w,m=read_rows(rd,name,first,1024);pieces.append(w);report["tensors"].append(m)
    W=np.concatenate(pieces);del pieces
    noise=np.random.default_rng(3407).gumbel(size=(len(X),len(W)))
    for bits in [2,4,8]:
        for block in [64,256]:
            report["rows"]+=evaluate(W,X,bits,block,"head_subset",None,noise);save()
    summary=[]
    for case in ["router47","head_subset"]:
        for mode in ["router","greedy","gumbel"]:
            for family in ["synthetic","embedding_proxy"]:
                for bits in [2,4,8]:
                    for block in [64,256]:
                        rr=[r for r in report["rows"] if (r["case"],r["mode"],r["family"],r["bits"],r["block"])==(case,mode,family,bits,block)]
                        if rr:summary.append(dict(case=case,mode=mode,family=family,bits=bits,block=block,n=len(rr),matches=sum(r["match"] for r in rr),uncertified_matches=sum(r["uncertified_approx_match"] for r in rr),mean_candidates=float(np.mean([r["candidates"] for r in rr])),mean_logical_total_fraction=float(np.mean([r["logical_total_fraction"] for r in rr]))))
    report["summary"]=summary;save()
    print(json.dumps(dict(n=len(report["rows"]),matches=sum(r["match"] for r in report["rows"]),best=sorted(summary,key=lambda r:r["mean_logical_total_fraction"])[:18],range_bytes=rd.bytes)),flush=True)
    assert all(r["match"] for r in report["rows"])
if __name__=="__main__":main()
