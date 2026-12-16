"""PEA-041: one-layer million-token sparse-attention storage prototype.
Synthetic FP16 keys/latents at Kimi DSA dimensions; NOT native Kimi cache layout,
actual hidden states, trained model, or native arithmetic equivalence.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import argparse,hashlib,json,time,resource
from pathlib import Path
import numpy as np
N=1048576;KD=128;LD=576;VH=512;IH=32;AH=96;K=2048

def memory():
    cg=Path("/sys/fs/cgroup")/next(l.split(":",2)[2] for l in Path("/proc/self/cgroup").read_text().splitlines() if l.startswith("0::")).lstrip("/")
    return {k:(cg/k).read_text().strip() for k in ["memory.max","memory.swap.max","memory.current","memory.peak","memory.swap.current","memory.events"]}

def physical():
    return int(next(l.split()[1] for l in Path("/proc/self/io").read_text().splitlines() if l.startswith("read_bytes:")))

def evict(fd):
    os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)

def read(fd,size,off):
    b=os.pread(fd,size,off)
    if len(b)!=size:raise IOError("short read")
    return b

def top(ids,score,k):
    # Deterministic ties by increasing original token index.
    if len(score)>k:
        threshold=np.partition(score,-k)[-k]
        hi=np.flatnonzero(score>threshold)
        eq=np.flatnonzero(score==threshold)
        eq=eq[np.argsort(ids[eq],kind="stable")[:k-len(hi)]]
        keep=np.concatenate([hi,eq])
    else:keep=np.arange(len(score))
    keep=keep[np.lexsort((ids[keep],-score[keep]))]
    return ids[keep],score[keep]

def scores(keys,Q,w):
    return np.maximum(keys@Q.T,0)@w

def attention(latent,queries):
    z=queries@latent.T/np.sqrt(LD);z-=z.max(axis=1,keepdims=True)
    p=np.exp(z);p/=p.sum(axis=1,keepdims=True)
    return p@latent[:,:VH]

def fixture():
    g=np.random.default_rng(41);x=g.normal(size=(10003,KD)).astype(np.float16).astype(np.float64)
    Q=g.normal(size=(IH,KD));w=g.random(IH);ref=scores(x,Q,w)
    rid,rs=top(np.arange(len(x)),ref,128)
    ids=np.empty(0,np.int64);v=np.empty(0,np.float64)
    for off in range(0,len(x),257):
        y=scores(x[off:off+257],Q,w)
        ids,v=top(np.r_[ids,np.arange(off,off+len(y))],np.r_[v,y],128)
    assert np.array_equal(ids,rid) and np.max(abs(v-rs))<1e-10
    t,_=top(np.array([9,3,5,1]),np.array([2.,2.,2.,1.]),2)
    assert t.tolist()==[3,5]
    print("fixture top-k and tie tests passed",flush=True)

def prepare(directory):
    directory.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(4107)
    for name,d in [("keys",KD),("latent",LD)]:
        h=hashlib.sha256()
        with (directory/(name+".bin")).open("wb") as f:
            for off in range(0,N,8192):
                b=rng.standard_normal((min(8192,N-off),d),dtype=np.float32).astype("<f2").tobytes()
                f.write(b);h.update(b)
            f.flush();os.fsync(f.fileno());evict(f.fileno())
        print(name,"bytes",(directory/(name+".bin")).stat().st_size,"sha256",h.hexdigest(),flush=True)

def run(directory,out):
    initial=memory()
    assert initial["memory.max"]!="max" and 1999995904<=int(initial["memory.max"])<=2000000000 and initial["memory.swap.max"]=="0",initial
    report=dict(initial_cgroup=initial,rows=[],scope="One synthetic DSA-shaped layer; 1,048,576 tokens, FP16 keys/latents, 32 index heads, 96 attention queries, weighted ReLU score proxy, top2048. FP64 arithmetic, not official FP8/NVFP4 layout, native Kimi arithmetic, actual hidden state, recurrent KDA, full model or actual generation. External files required, host OS and externally charged cache excluded. No mmap, no swap. Process-attributed physical reads and cache eviction advice, not SSD hardware guarantee.")
    def save():
        report["last_cgroup"]=memory();report["peak_process_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out.write_text(json.dumps(report,indent=2))
    out.parent.mkdir(parents=True,exist_ok=True);save()
    g=np.random.default_rng(4117);Q=g.normal(size=(IH,KD));w=g.random(IH);queries=g.normal(size=(AH,LD))
    fd=os.open(directory/"keys.bin",os.O_RDONLY);lfd=os.open(directory/"latent.bin",os.O_RDONLY)
    try:
        refids=None;refv=None;refout=None
        for block in [4096,16384,65536]:
            evict(fd);evict(lfd)
            before=physical();start=time.perf_counter();ids=np.empty(0,np.int64);v=np.empty(0,np.float64);requested=0
            for off in range(0,N,block):
                n=min(block,N-off);raw=read(fd,n*KD*2,off*KD*2);requested+=len(raw)
                key=np.frombuffer(raw,dtype="<f2").reshape(n,KD).astype(np.float64)
                score=scores(key,Q,w)
                ids,v=top(np.r_[ids,np.arange(off,off+n)],np.r_[v,score],K)
            score_seconds=time.perf_counter()-start;index_physical=physical()-before
            # Gather selected latent rows by sorted token position, coalesce only adjacent positions.
            start=time.perf_counter();before=physical()
            order=np.argsort(ids);sorted_ids=ids[order];lat=np.empty((K,LD),np.float64);calls=0;latent_bytes=0
            begins=np.r_[0,np.flatnonzero(np.diff(sorted_ids)>1)+1];ends=np.r_[begins[1:],K]
            for a,b in zip(begins,ends):
                raw=read(lfd,(b-a)*LD*2,int(sorted_ids[a])*LD*2);latent_bytes+=len(raw);calls+=1
                lat[order[a:b]]=np.frombuffer(raw,dtype="<f2").reshape(b-a,LD)
            gather_seconds=time.perf_counter()-start;latent_physical=physical()-before
            start=time.perf_counter();y=attention(lat,queries);attention_seconds=time.perf_counter()-start
            if refids is None:refids=ids.copy();refv=v.copy();refout=y.copy()
            assert np.array_equal(ids,refids) and np.max(abs(v-refv))<1e-9 and np.max(abs(y-refout))<1e-9
            row=dict(block=block,context=N,selected=K,selection_hash=hashlib.sha256(ids.tobytes()).hexdigest(),output_hash=hashlib.sha256(y.tobytes()).hexdigest(),max_score_delta=float(np.max(abs(v-refv))),max_output_delta=float(np.max(abs(y-refout))),index_seconds=score_seconds,gather_seconds=gather_seconds,attention_seconds=attention_seconds,total_seconds=score_seconds+gather_seconds+attention_seconds,index_requested_bytes=requested,index_physical_bytes=index_physical,latent_requested_bytes=latent_bytes,latent_physical_bytes=latent_physical,latent_read_calls=calls,cgroup=memory())
            report["rows"].append(row);save();print(json.dumps(row),flush=True)
    finally:os.close(fd);os.close(lfd)
    report["external_cache_bytes"]=sum((directory/(n+".bin")).stat().st_size for n in ["keys","latent"]);save()
    print(json.dumps(dict(n=len(report["rows"]),external_cache_bytes=report["external_cache_bytes"],peak=report["last_cgroup"]["memory.peak"])),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--prepare",action="store_true");p.add_argument("--directory",default="/tmp/pea041");p.add_argument("--out",default="output/context.json");a=p.parse_args()
    fixture()
    if a.self_test:pass
    elif a.prepare:prepare(Path(a.directory))
    else:run(Path(a.directory),Path(a.out))
