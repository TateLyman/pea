"""PEA-035: actual packed kernel and native BF16 baseline on real Kimi head slices.
No full model, no real final hidden states; no physical SSD claim unless counters verify.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import argparse,ctypes as C,hashlib,json,sys,time,tempfile,resource
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v33"))
from kimi_screen import Reader,MODEL,REV,read_rows,ordered_top
U16=np.ctypeslib.ndpointer(dtype=np.uint16,flags="C_CONTIGUOUS")
I8=np.ctypeslib.ndpointer(dtype=np.int8,flags="C_CONTIGUOUS")
I32=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
F32=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
F64=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
def bind(path):
    lib=C.CDLL(path)
    lib.bf16_rows.argtypes=[U16,F64,F64,C.c_int,C.c_int,C.c_int]
    lib.bf16_index.argtypes=[U16,F64,I32,F64,C.c_int,C.c_int,C.c_int]
    lib.q8_rows.argtypes=[I8,U16,F32,F64,F64,F64,F64,C.c_int,C.c_int,C.c_int,C.c_int]
    for f in [lib.bf16_rows,lib.bf16_index,lib.q8_rows]:f.restype=C.c_int
    return lib
def bf16(w):
    a=np.ascontiguousarray(w,dtype=np.float32)
    assert np.isfinite(a).all() and np.all((a.view(np.uint32)&65535)==0)
    return (a.view(np.uint32)>>16).astype(np.uint16)
def quantize(w,b):
    n,d=w.shape;a=w.reshape(n,d//b,b).astype(np.float64)
    scale=(np.max(abs(a),axis=-1)/127).astype(np.float16)
    scale=np.where(scale==0,np.float16(1),scale).astype(np.float16)
    q=np.rint(a/scale.astype(np.float64)[...,None]).clip(-127,127).astype(np.int8)
    residual=a-q.astype(np.float64)*scale.astype(np.float64)[...,None]
    norm=np.linalg.norm(residual,axis=-1)
    bound=np.nextafter(norm.astype(np.float32),np.float32(np.inf))
    assert np.all(bound.astype(np.float64)>=norm)
    return q.reshape(n,d),scale.view(np.uint16),bound
def native(lib,w,x,threads):
    n,d=w.shape;y=np.empty(n,np.float64)
    assert lib.bf16_rows(w,x,y,n,d,threads)==0
    return y
def subset(lib,w,x,ids,threads):
    ids=np.ascontiguousarray(ids,dtype=np.int32)
    y=np.empty(len(ids),np.float64)
    assert lib.bf16_index(w,x,ids,y,len(ids),w.shape[1],threads)==0
    return y
def coarse(lib,q,s,r,x,b,threads):
    n,d=q.shape;y=np.empty(n,np.float64);rad=np.empty_like(y)
    xn=np.linalg.norm(x.reshape(-1,b),axis=1)
    assert lib.q8_rows(q,s,r,x,xn,y,rad,n,d,b,threads)==0
    return y,rad
def candidates(y,r,noise,guard):
    lo=y+noise-r-guard;hi=y+noise+r+guard
    return np.flatnonzero(hi>=lo.max()).astype(np.int32)
def counter():
    try:return int(next(l.split()[1] for l in Path("/proc/self/io").read_text().splitlines() if l.startswith("read_bytes:")))
    except (StopIteration,OSError,ValueError):return None
def pread_exact(fd,n,off):
    data=os.pread(fd,n,off)
    if len(data)!=n:raise IOError("short read")
    return data
def cold(fd):
    if hasattr(os,"posix_fadvise"):
        os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
def file_exact(lib,fd,x,n,d,threads,ids=None,group=16):
    if ids is None:
        raw=pread_exact(fd,n*d*2,0)
        y=native(lib,np.frombuffer(raw,np.uint16).reshape(n,d),x,threads)
        return y,len(raw),1
    groupids=np.unique(ids//group);out=np.empty(len(ids),np.float64);calls=0;total=0
    for g in groupids:
        first=int(g)*group;last=min(first+group,n)
        raw=pread_exact(fd,(last-first)*d*2,first*d*2)
        a=np.frombuffer(raw,np.uint16).reshape(last-first,d)
        sel=np.flatnonzero((ids>=first)&(ids<last))
        out[sel]=subset(lib,a,x,ids[sel]-first,threads)
        total+=len(raw);calls+=1
    return out,total,calls
def fixture(lib):
    rng=np.random.default_rng(35);W=rng.normal(size=(37,256)).astype(np.float32)
    W=(W.view(np.uint32)&0xffff0000).view(np.float32);raw=bf16(W)
    q,s,r=quantize(W,64);checks=0
    for _ in range(16):
        x=rng.normal(size=256);ref=W.astype(np.float64)@x
        y=native(lib,raw,x,1);z,rad=coarse(lib,q,s,r,x,64,1)
        assert np.max(abs(y-ref))<1e-10
        assert np.all(abs(z-ref)<=rad+1e-10)
        for noise in [np.zeros(len(W)),rng.gumbel(size=len(W))]:
            ids=candidates(z,rad,noise,1e-9)
            assert ids[np.argmax(subset(lib,raw,x,ids,1)+noise[ids])]==np.argmax(ref+noise)
            checks+=1
    return checks
def main():
    p=argparse.ArgumentParser();p.add_argument("--lib",required=True);p.add_argument("--self-test",action="store_true");p.add_argument("--out",default="output/packed.json");a=p.parse_args()
    lib=bind(a.lib);checks=fixture(lib);print("fixture comparisons",checks,flush=True)
    if a.self_test:return
    rd=Reader(MODEL,REV);rng=np.random.default_rng(3507)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(model=MODEL,revision=REV,fixture_comparisons=checks,tensors=[],rows=[],scope="Actual Kimi BF16 head subset, 8192 rows, fresh Gaussian and embedding proxy inputs, no genuine final hidden states. Direct AVX2 Q8 with FP16 scales and residual FP32 bounds, native BF16 AVX2 and dense FP64 NumPy comparison. All selected row scores verified against FP64 reference; empirical guard, no formal native numerical parity. Q8 arrays resident for file fallback; file bytes are actual pread requested, /proc/self/io physical counters may be zero; cache eviction advisory. Full evaluator resident, no hard RAM cap or complete model claim. Timings include selection and fallback but exclude preparation.")
    def save():
        report["range_bytes"]=rd.bytes;report["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out.write_text(json.dumps(report,indent=2))
    names=[k for k in rd.index if k.endswith("lm_head.weight")]
    embs=[k for k in rd.index if k.endswith("embed_tokens.weight") and "language_model" in k]
    assert len(names)==len(embs)==1
    name=names[0];_,hh=rd.header(rd.index[name]);V,D=hh[name]["shape"];assert D==7168 and hh[name]["dtype"]=="BF16"
    pieces=[]
    for first in [0,V//4,V//2,3*V//4]:
        w,m=read_rows(rd,name,first,2048);pieces.append(w);report["tensors"].append(m)
    W=np.ascontiguousarray(np.concatenate(pieces));del pieces
    n,d=W.shape;raw=bf16(W);Wd=W.astype(np.float64);wn=np.linalg.norm(Wd,axis=1)
    x=rng.standard_normal((4,d),dtype=np.float32);x=(x.view(np.uint32)&0xffff0000).view(np.float32)
    xe,m=read_rows(rd,embs[0],432,4);report["tensors"].append(m)
    xe=xe/np.sqrt(np.mean(xe.astype(np.float64)**2,axis=1,keepdims=True))
    X=np.ascontiguousarray(np.concatenate([x,xe]),dtype=np.float64)
    noise=rng.gumbel(size=(len(X),n));b=256
    q,s,r=quantize(W,b)
    report["bytes"]=dict(original=raw.nbytes,codes=q.nbytes,scales=s.nbytes,bounds=r.nbytes,guard_norms=wn.nbytes,packed=q.nbytes+s.nbytes+r.nbytes+wn.nbytes)
    save()
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"head.bf16"
        with path.open("wb") as f:f.write(raw.tobytes());f.flush();os.fsync(f.fileno())
        fd=os.open(path,os.O_RDONLY)
        try:
            for i,x in enumerate(X):
                ref=Wd@x
                guard=1e-10*(1+wn*np.linalg.norm(x))
                for sampler,z in [("greedy",np.zeros(n)),("gumbel",noise[i])]:
                    refid=int(np.argmax(ref+z))
                    # Interleave method order to reduce timing order bias.
                    methods=["dense_fp64","native_bf16","q8_resident","file_full_warm","file_q8_warm","file_full_cold_advice","file_q8_cold_advice"]
                    for threads in [1,2]:
                        for rep in range(3):
                            for method in rng.permutation(methods):
                                # BLAS thread count fixed two, not mislabelled as one.
                                if method=="dense_fp64" and threads!=2:continue
                                if method.endswith("cold_advice"):cold(fd)
                                elif method.endswith("_warm"):
                                    # Explicitly warm original file outside timed region.
                                    for off in range(0,raw.nbytes,8*1024**2):pread_exact(fd,min(8*1024**2,raw.nbytes-off),off)
                                before=counter();t=time.perf_counter();read=0;calls=0;nc=n;maxerr=None
                                if method=="dense_fp64":
                                    logits=Wd@x;chosen=int(np.argmax(logits+z))
                                elif method=="native_bf16":
                                    logits=native(lib,raw,x,threads);chosen=int(np.argmax(logits+z))
                                    
                                elif method.startswith("file_full"):
                                    logits,read,calls=file_exact(lib,fd,x,n,d,threads)
                                    chosen=int(np.argmax(logits+z));maxerr=float(np.max(abs(logits-ref)))
                                else:
                                    logits,rad=coarse(lib,q,s,r,x,b,threads)
                                    ids=candidates(logits,rad,z,guard);nc=len(ids)
                                    if method=="q8_resident":exact=subset(lib,raw,x,ids,threads)
                                    else:exact,read,calls=file_exact(lib,fd,x,n,d,threads,ids,16)
                                    chosen=int(ids[np.argmax(exact+z[ids])])
                                    
                                sec=time.perf_counter()-t;after=counter()
                                if method in ("native_bf16","file_full_warm","file_full_cold_advice"):maxerr=float(np.max(abs(logits-ref)))
                                elif "q8" in method:maxerr=float(np.max(abs(exact-ref[ids])))
                                assert chosen==refid
                                if maxerr is not None:assert maxerr<1e-7
                                report["rows"].append(dict(input=i,family="synthetic" if i<4 else "embedding_proxy",sampler=sampler,threads=threads,rep=rep,method=method,match=chosen==refid,selected=chosen,candidates=nc,seconds=sec,requested_file_bytes=read,read_calls=calls,physical_read_bytes=None if before is None or after is None else after-before,max_exact_logit_error=maxerr))
                    save()
        finally:os.close(fd)
    summary=[]
    for method in methods:
        for threads in [1,2]:
            rr=[r for r in report["rows"] if r["method"]==method and r["threads"]==threads]
            if not rr:continue
            summary.append(dict(method=method,threads=threads,n=len(rr),matches=sum(r["match"] for r in rr),median_ms=float(np.median([r["seconds"] for r in rr]))*1000,mean_candidates=float(np.mean([r["candidates"] for r in rr])),mean_requested_file_bytes=float(np.mean([r["requested_file_bytes"] for r in rr])),mean_physical_read_bytes=float(np.mean([r["physical_read_bytes"] or 0 for r in rr])),mean_read_calls=float(np.mean([r["read_calls"] for r in rr]))))
    report["summary"]=summary;save()
    print(json.dumps(dict(n=len(report["rows"]),matches=sum(r["match"] for r in report["rows"]),summary=summary,bytes=report["bytes"],range_bytes=rd.bytes)),flush=True)
if __name__=="__main__":main()
