"""PEA-043: measure coalesced/concurrent exact fallback versus full index scan.
Single synthetic million-token layer; no native Kimi or full-model equivalence.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import argparse,concurrent.futures as cf,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v42"))
from certified_context import N,KD,LD,IH,AH,K,memory,physical,evict,read,top,scores,bounds,groups,latent_gather,prep,fixture

def gather(fd,ids,dim,group,gap,workers):
    runs=list(groups(ids,N,group,gap));x=np.empty((len(ids),dim),np.float16)
    def fetch(ab):
        a,b=ab;raw=read(fd,(b-a)*dim*2,a*dim*2)
        i,j=np.searchsorted(ids,[a,b])
        return i,j,np.frombuffer(raw,dtype="<f2").reshape(b-a,dim)[ids[i:j]-a],len(raw)
    total=0
    # Bound in-flight read buffers: batches of at most 2*workers.
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0,len(runs),2*workers):
            for a,b,v,n in pool.map(fetch,runs[i:i+2*workers]):
                x[a:b]=v;total+=n
    return x,total,len(runs)

def main(directory,out):
    initial=memory()
    assert initial["memory.max"]!="max" and 1999995904<=int(initial["memory.max"])<=2000000000 and initial["memory.swap.max"]=="0"
    report=dict(initial_cgroup=initial,rows=[],scope="Same synthetic million-token FP16 cache as PEA-042. Resident Q8 plus exact original file. All original reads measured, threadpool batched pread with bounded in-flight buffers; gather candidates then one BLAS call. Three paired queries, fixed randomized schedule; no Kimi hidden states, official cache layout, end-to-end latency or full model. Baseline holds Q8 resident for matched memory conditions. Cold advice is not guaranteed device-cache eviction.")
    def save():
        report["last_cgroup"]=memory();out.write_text(json.dumps(report,indent=2))
    out.parent.mkdir(parents=True,exist_ok=True);save()
    q=np.fromfile(directory/"q8.bin",np.int8).reshape(N,KD)
    sc=np.fromfile(directory/"scale.bin",np.float16)
    b=np.fromfile(directory/"radius.bin",np.float32)
    norm=np.fromfile(directory/"norm.bin",np.float32)
    report["resident_index_bytes"]=q.nbytes+sc.nbytes+b.nbytes+norm.nbytes
    fd=os.open(directory/"keys.bin",os.O_RDONLY);lfd=os.open(directory/"latent.bin",os.O_RDONLY)
    g=np.random.default_rng(4117);rng=np.random.default_rng(4307)
    schedules=[(16,1,1),(16,1,8),(128,1,8),(1024,0,4),(4096,0,2)]
    try:
        for query in range(3):
            Q=g.normal(size=(IH,KD));w=g.random(IH);queries=g.normal(size=(AH,LD))
            evict(fd);before=physical();start=time.perf_counter();ids=np.empty(0,np.int64);v=np.empty(0,np.float64)
            for off in range(0,N,16384):
                raw=read(fd,16384*KD*2,off*KD*2)
                z=scores(np.frombuffer(raw,dtype="<f2").reshape(16384,KD).astype(np.float64),Q,w)
                ids,v=top(np.r_[ids,np.arange(off,off+16384)],np.r_[v,z],K)
            sec=time.perf_counter()-start;phys=physical()-before
            refids=ids.copy();refv=v.copy();evict(lfd);t=time.perf_counter();refy,_,_=latent_gather(lfd,ids,queries,4,1);lat=time.perf_counter()-t
            report["rows"].append(dict(query=query,method="full",index_seconds=sec,total_seconds=sec+lat,index_requested_bytes=N*KD*2,index_physical_bytes=phys,index_read_calls=N//16384,match=True,cgroup=memory()))
            save()
            for idx in rng.permutation(len(schedules)):
                group,gap,workers=schedules[idx];evict(fd);evict(lfd)
                before=physical();start=time.perf_counter()
                lo=np.empty(N,np.float64);hi=np.empty(N,np.float64)
                for off in range(0,N,16384):
                    sl=slice(off,off+16384);lo[sl],hi[sl]=bounds(q[sl],sc[sl],b[sl],norm[sl],Q,w)
                cand=np.flatnonzero(hi>=np.partition(lo,-K)[-K])
                coarse_sec=time.perf_counter()-start;t=time.perf_counter()
                x,requested,calls=gather(fd,cand,KD,group,gap,workers)
                read_sec=time.perf_counter()-t
                z=scores(x.astype(np.float64),Q,w);ids,v=top(cand,z,K)
                index_sec=time.perf_counter()-start;idx_phys=physical()-before
                t=time.perf_counter();before=physical()
                y,latbytes,latcalls=latent_gather(lfd,ids,queries,4,1)
                lat_sec=time.perf_counter()-t
                row=dict(query=query,method="q8",group=group,gap=gap,workers=workers,candidates=len(cand),match=bool(np.array_equal(ids,refids)),max_score_delta=float(np.max(abs(v-refv))),max_output_delta=float(np.max(abs(y-refy))),coarse_seconds=coarse_sec,read_seconds=read_sec,index_seconds=index_sec,total_seconds=index_sec+lat_sec,index_requested_bytes=requested,index_physical_bytes=idx_phys,index_read_calls=calls,latent_physical_bytes=physical()-before,cgroup=memory())
                report["rows"].append(row);save();print(json.dumps(row),flush=True)
                assert row["match"] and row["max_score_delta"]<1e-9 and row["max_output_delta"]<1e-9
        summary=[]
        for key in [None]+schedules:
            rr=[r for r in report["rows"] if (r["method"]=="full" if key is None else r["method"]=="q8" and (r["group"],r["gap"],r["workers"])==key)]
            summary.append(dict(schedule=key,n=len(rr),matches=sum(r["match"] for r in rr),median_index_seconds=float(np.median([r["index_seconds"] for r in rr])),median_total_seconds=float(np.median([r["total_seconds"] for r in rr])),mean_physical_index_bytes=float(np.mean([r["index_physical_bytes"] for r in rr])),mean_index_calls=float(np.mean([r["index_read_calls"] for r in rr]))))
        report["summary"]=summary;save();print(json.dumps(dict(summary=summary,peak=memory()["memory.peak"])),flush=True)
    finally:os.close(fd);os.close(lfd)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--prepare",action="store_true");p.add_argument("--directory",default="/tmp/pea043");p.add_argument("--out",default="output/schedule.json");a=p.parse_args()
    fixture()
    if a.self_test:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            x=np.arange(512*8,dtype=np.float16).reshape(512,8);p=Path(d)/"x";x.tofile(p);fd=os.open(p,os.O_RDONLY)
            # gather uses N for clipping; only choose interior groups in this fixture.
            ids=np.array([3,7,16,19,63,77,128,301])
            for group,gap,workers in [(4,1,1),(16,2,4),(64,0,8)]:
                got,_,_=gather(fd,ids,8,group,gap,workers);assert np.array_equal(got,x[ids])
            os.close(fd)
        print("grouped gather fixture passed")
    elif a.prepare:prep(Path(a.directory))
    else:main(Path(a.directory),Path(a.out))
