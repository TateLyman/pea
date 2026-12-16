"""PEA-042: certified Q8 sparse indexing and exact FP16 fallback.
Synthetic PEA-041 cache, not actual Kimi activations or native arithmetic.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v41"))
from context_stream import N,KD,LD,VH,IH,AH,K,memory,physical,evict,read,top,scores,attention,prepare

def quantize(x):
    x=x.astype(np.float64)
    scale=(np.max(abs(x),axis=1)/127).astype(np.float16)
    scale=np.where(scale==0,np.float16(1),scale).astype(np.float16)
    q=np.rint(x/scale.astype(np.float64)[:,None]).clip(-127,127).astype(np.int8)
    r=np.linalg.norm(x-q.astype(np.float64)*scale.astype(np.float64)[:,None],axis=1)
    b=np.nextafter(r.astype(np.float32),np.float32(np.inf))
    norm=np.nextafter(np.linalg.norm(x,axis=1).astype(np.float32),np.float32(np.inf))
    assert np.all(b>=r)
    return q,scale,b,norm

def bounds(q,scale,b,norm,Q,w):
    # Exact-real per-head intervals and ReLU monotonicity, positive/negative
    # head weights both supported. FP64 guard empirical, not formal intervals.
    z=(q.astype(np.float64)@Q.T)*scale.astype(np.float64)[:,None]
    qn=np.linalg.norm(Q,axis=1)
    r=b.astype(np.float64)[:,None]*qn[None,:]
    guard=1e-10*(1+abs(z)+r+norm.astype(np.float64)[:,None]*qn[None,:])
    lower=np.maximum(z-r-guard,0)
    upper=np.maximum(z+r+guard,0)
    pos=np.maximum(w,0);neg=np.minimum(w,0)
    return lower@pos+upper@neg,upper@pos+lower@neg

def fixture():
    g=np.random.default_rng(42);x=g.normal(size=(3001,KD)).astype(np.float16)
    q,s,b,n=quantize(x)
    for _ in range(6):
        Q=g.normal(size=(IH,KD));w=g.normal(size=IH)
        z=scores(x.astype(np.float64),Q,w);lo,hi=bounds(q,s,b,n,Q,w)
        assert np.all(lo<=z) and np.all(z<=hi)
        ids=np.flatnonzero(hi>=np.partition(lo,-64)[-64])
        a,_=top(ids,z[ids],64);ref,_=top(np.arange(len(z)),z,64)
        assert np.array_equal(a,ref)
    print("six independent interval and top-k fixtures passed",flush=True)

def prep(directory):
    prepare(directory)
    fd=os.open(directory/"keys.bin",os.O_RDONLY)
    outputs=[(directory/(name+".bin")).open("wb") for name in ["q8","scale","radius","norm"]]
    hs=[hashlib.sha256() for _ in outputs]
    try:
        for off in range(0,N,16384):
            n=min(N-off,16384)
            x=np.frombuffer(read(fd,n*KD*2,off*KD*2),dtype="<f2").reshape(n,KD)
            for f,h,a in zip(outputs,hs,quantize(x)):
                raw=a.tobytes();f.write(raw);h.update(raw)
        for f,h in zip(outputs,hs):
            f.flush();os.fsync(f.fileno());evict(f.fileno());print(f.name,h.hexdigest(),flush=True)
    finally:
        os.close(fd)
        for f in outputs:f.close()

def groups(ids,total,group,gap):
    # Coalesce nearby groups, never skip a selected row.
    g=np.unique(ids//group)
    if len(g)==0:return
    starts=np.r_[0,np.flatnonzero(np.diff(g)>1+gap)+1]
    ends=np.r_[starts[1:],len(g)]
    for a,b in zip(starts,ends):
        yield int(g[a])*group,min(total,(int(g[b-1])+1)*group)

def exact_candidates(fd,ids,Q,w,group,gap):
    res=np.empty(len(ids),np.float64);calls=0;requested=0
    for start,end in groups(ids,N,group,gap):
        raw=read(fd,(end-start)*KD*2,start*KD*2);requested+=len(raw);calls+=1
        a,b=np.searchsorted(ids,[start,end]);x=np.frombuffer(raw,dtype="<f2").reshape(end-start,KD)
        res[a:b]=scores(x[ids[a:b]-start].astype(np.float64),Q,w)
    return res,requested,calls

def latent_gather(fd,ids,queries,group,gap):
    ix=np.argsort(ids);si=ids[ix];lat=np.empty((K,LD),np.float64);calls=0;requested=0
    for start,end in groups(si,N,group,gap):
        raw=read(fd,(end-start)*LD*2,start*LD*2);requested+=len(raw);calls+=1
        a,b=np.searchsorted(si,[start,end])
        x=np.frombuffer(raw,dtype="<f2").reshape(end-start,LD)
        lat[ix[a:b]]=x[si[a:b]-start]
    return attention(lat,queries),requested,calls

def main(directory,out):
    initial=memory()
    assert initial["memory.max"]!="max" and 1999995904<=int(initial["memory.max"])<=2000000000 and initial["memory.swap.max"]=="0"
    report=dict(initial_cgroup=initial,rows=[],scope="One synthetic DSA-shaped layer, 1048576 FP16 key rows, 32 weighted ReLU index heads, exact FP64 proxy scores/top2048. Resident Q8 keys + FP16 scales + FP32 residual and original norms; original keys and latent values external. Real arithmetic interval proof plus empirical rounding guard. Three queries, shared synthetic cache, not actual Kimi or full context serving. Both baseline and compressed path carry resident Q8 for identical process conditions. Cold advice, actual process physical counters, not guaranteed hardware cold. Load time reported separately.")
    def save():
        report["last_cgroup"]=memory();out.write_text(json.dumps(report,indent=2))
    out.parent.mkdir(parents=True,exist_ok=True);save()
    st=time.perf_counter()
    q=np.fromfile(directory/"q8.bin",np.int8).reshape(N,KD)
    scale=np.fromfile(directory/"scale.bin",np.float16)
    b=np.fromfile(directory/"radius.bin",np.float32)
    norm=np.fromfile(directory/"norm.bin",np.float32)
    report["resident_index_bytes"]=q.nbytes+scale.nbytes+b.nbytes+norm.nbytes
    report["index_load_seconds"]=time.perf_counter()-st
    report["external_bytes"]=sum(p.stat().st_size for p in directory.glob("*.bin"))
    fd=os.open(directory/"keys.bin",os.O_RDONLY);lfd=os.open(directory/"latent.bin",os.O_RDONLY)
    g=np.random.default_rng(4117)
    try:
        for query in range(3):
            Q=g.normal(size=(IH,KD));w=g.random(IH);queries=g.normal(size=(AH,LD))
            refids=None;refv=None;refout=None
            for method in ["full","q8_certificate"]:
                evict(fd);evict(lfd);before=physical();start=time.perf_counter()
                requested=0;calls=0;block=16384
                if method=="full":
                    ids=np.empty(0,np.int64);v=np.empty(0,np.float64)
                    for off in range(0,N,block):
                        raw=read(fd,block*KD*2,off*KD*2);requested+=len(raw);calls+=1
                        z=scores(np.frombuffer(raw,dtype="<f2").reshape(block,KD).astype(np.float64),Q,w)
                        ids,v=top(np.r_[ids,np.arange(off,off+block)],np.r_[v,z],K)
                    candidate_count=N;coarse_sec=0
                else:
                    lo=np.empty(N,np.float64);hi=np.empty(N,np.float64)
                    for off in range(0,N,block):
                        sl=slice(off,off+block);lo[sl],hi[sl]=bounds(q[sl],scale[sl],b[sl],norm[sl],Q,w)
                    cand=np.flatnonzero(hi>=np.partition(lo,-K)[-K]);candidate_count=len(cand)
                    coarse_sec=time.perf_counter()-start
                    z,requested,calls=exact_candidates(fd,cand,Q,w,16,1)
                    ids,v=top(cand,z,K)
                idx_sec=time.perf_counter()-start;idx_phys=physical()-before
                before=physical();start=time.perf_counter()
                y,latent_bytes,latent_calls=latent_gather(lfd,ids,queries,4,1)
                lat_sec=time.perf_counter()-start;lat_phys=physical()-before
                if method=="full":refids=ids.copy();refv=v.copy();refout=y.copy()
                same=bool(np.array_equal(ids,refids));dv=float(np.max(abs(v-refv)));dy=float(np.max(abs(y-refout)))
                row=dict(query=query,method=method,context=N,candidates=candidate_count,selected=K,match=same,max_score_delta=dv,max_output_delta=dy,coarse_seconds=coarse_sec,index_seconds=idx_sec,latent_attention_seconds=lat_sec,total_seconds=idx_sec+lat_sec,index_requested_bytes=requested,index_physical_bytes=idx_phys,index_read_calls=calls,latent_requested_bytes=latent_bytes,latent_physical_bytes=lat_phys,latent_calls=latent_calls,cgroup=memory())
                report["rows"].append(row);save();print(json.dumps(row),flush=True)
                assert same and dv<1e-9 and dy<1e-9
    finally:os.close(fd);os.close(lfd)
    save()
    print(json.dumps(dict(n=len(report["rows"]),matches=sum(r["match"] for r in report["rows"]),resident_index_bytes=report["resident_index_bytes"],external_bytes=report["external_bytes"],peak=report["last_cgroup"]["memory.peak"])),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--prepare",action="store_true");p.add_argument("--directory",default="/tmp/pea042");p.add_argument("--out",default="output/context_q8.json");a=p.parse_args()
    fixture()
    if a.self_test:pass
    elif a.prepare:prep(Path(a.directory))
    else:main(Path(a.directory),Path(a.out))
