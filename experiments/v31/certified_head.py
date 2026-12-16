"""PEA-031: bounded output projection, exact fallback on trained PEA-027 students.
Real-arithmetic certificate; empirical floating-point check, not formal GPU parity.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np

def screening(w,h,noise,k,order):
    # Permutation is selected using the checkpoint alone (column L2 norm).
    # w,h are FP32 data promoted to FP64. Reference here is FP64 dot product.
    a,b=order[:k],order[k:]
    partial=w[:,a]@h[a]+noise
    radius=np.linalg.norm(w[:,b],axis=1)*np.linalg.norm(h[b])
    # Conservative floating-point guard for these small, bounded finite vectors.
    # Not a general certified interval-arithmetic implementation.
    radius+=1e-10*(1+np.abs(partial)+radius+np.linalg.norm(w,axis=1)*np.linalg.norm(h)+np.abs(noise))
    lower=partial-radius
    upper=partial+radius
    candidate=np.flatnonzero(upper>=lower.max())
    # Ties retained. Complete candidate rows only.
    exact=w[candidate]@h+noise[candidate]
    selected=int(candidate[np.argmax(exact)])
    return selected,len(candidate),float(radius.max())

def fixture():
    g=np.random.default_rng(31);cases=0
    for n,d in [(32,8),(64,16),(128,32)]:
        for i in range(40):
            w=g.normal(size=(n,d));h=g.normal(size=d)
            order=np.argsort(-np.linalg.norm(w,axis=0))
            for noise in (np.zeros(n),g.gumbel(size=n)):
                target=int(np.argmax(w@h+noise))
                for k in (0,d//4,d//2,d-1,d):
                    got,count,_=screening(w,h,noise,k,order)
                    assert got==target and 1<=count<=n
                    cases+=1
    # Exact tie: first vocabulary index wins.
    w=np.ones((5,4));h=np.ones(4)
    assert screening(w,h,np.zeros(5),2,np.arange(4))[0]==0
    return cases+1

def main():
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--directory");p.add_argument("--out",default="output/coverage.json");a=p.parse_args()
    fixtures=fixture();print("fixture comparisons",fixtures,flush=True)
    if a.self_test:return
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v26"))
    from runtime import Runtime
    root=Path(a.directory);rng=np.random.default_rng(3107)
    report={"fixture_comparisons":fixtures,"rows":[],"models":[],"scope":"Trained small students, held-out reference token IDs from PEA-027, FP64 output projection only. Greedy and full-vocabulary categorical Gumbel-max at temperature 1, not top-p or official Kimi sampler. Same noise used for comparison. Bounds use exact-real Cauchy-Schwarz plus empirical rounding guard, not formal native numerical parity. Full checkpoint resident for evaluation; no measured I/O or end-to-end speedup."}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    for mode in ("aux_0","aux_1"):
        path=root/f"student_{mode}.npz";m=Runtime(path)
        with np.load(root/f"reference_{mode}.npz",allow_pickle=False) as z:ids=z["ids"]
        hidden=[]
        original=m.logits
        def capture(x):
            z=m.rms(x,"norm.weight")
            hidden.append(m.linear(z,"write.weight").copy())
            return original(x)
        m.logits=capture
        for token in ids:m.step(int(token))
        w=m.w["code.weight"].astype(np.float64)
        d=w.shape[1];v=w.shape[0];order=np.argsort(-np.linalg.norm(w,axis=0),kind="stable")
        report["models"].append(dict(mode=mode,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),positions=len(hidden),vocab=v,dimensions=d,weight_bytes=w.nbytes,fp16_norm_table_bytes=v*2,fp32_norm_table_bytes=v*4))
        # One fixed ordering and identical random draws across all budgets.
        for pos,h in enumerate(hidden):
            h=h.astype(np.float64);ref=w@h
            noises=[("greedy",0,np.zeros(v))]+[("gumbel",j,rng.gumbel(size=v)) for j in range(4)]
            for sampling,draw,noise in noises:
                exact=int(np.argmax(ref+noise))
                for k in sorted(set([d//8,d//4,d//2,3*d//4,7*d//8,d-1])):
                    start=time.perf_counter();got,n,r=screening(w,h,noise,k,order);elapsed=time.perf_counter()-start
                    # Assumes partial dot products are retained, omitted dimensions
                    # evaluated only for candidates; excludes norms, noise, masks,
                    # metadata and indirect memory access. Current Python executes
                    # full candidate dot products, so this is an optimistic proxy.
                    optimistic=(v*k+n*(d-k))/(v*d)
                    report["rows"].append(dict(mode=mode,pos=pos,sampling=sampling,draw=draw,k=k,candidates=n,vocab=v,exact=exact,selected=got,match=got==exact,max_radius=r,optimistic_weight_fraction=optimistic,elapsed=elapsed))
        out.write_text(json.dumps(report,indent=2))
    report["summary"]=[]
    for mode in ("aux_0","aux_1"):
        for sampling in ("greedy","gumbel"):
            for k in sorted(set(r["k"] for r in report["rows"])):
                rr=[r for r in report["rows"] if r["mode"]==mode and r["sampling"]==sampling and r["k"]==k]
                if not rr:continue
                report["summary"].append(dict(mode=mode,sampling=sampling,k=k,n=len(rr),matches=sum(r["match"] for r in rr),mean_candidates=float(np.mean([r["candidates"] for r in rr])),mean_optimistic_weight_fraction=float(np.mean([r["optimistic_weight_fraction"] for r in rr]))))
    out.write_text(json.dumps(report,indent=2));print(json.dumps(report["summary"]),flush=True)
    assert all(r["match"] for r in report["rows"])
if __name__=="__main__":main()
