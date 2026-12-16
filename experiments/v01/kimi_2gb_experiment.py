"""Synthetic K3.1 expert streaming experiment, NOT pretrained Kimi inference.
Run with Python 3 + numpy on Linux. Hard cap is virtual address space, not total OS RAM.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import resource, tempfile, time, json
resource.setrlimit(resource.RLIMIT_AS,(2_000_000_000,2_000_000_000))
import numpy as np
D,H,E=3584,3072,18
rng=np.random.default_rng(42)

def matvec(f, rows, cols, x, scales=None):
    y=np.empty(rows,np.float32)
    for i in range(0,rows,128):
        n=min(128,rows-i)
        packed=np.frombuffer(f.read(n*cols//8),dtype=np.uint8).reshape(n,cols//8)
        w=np.unpackbits(packed,axis=1).astype(np.float32)*2-1
        y[i:i+n]=w@x
        if scales is not None: y[i:i+n]*=scales[i:i+n]
    return y

def silu(x): return x/(1+np.exp(-np.clip(x,-80,80)))
def cos(a,b): return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))

with tempfile.TemporaryDirectory() as td:
    path=os.path.join(td,'synthetic.bin')
    x=rng.standard_normal(D,dtype=np.float32)
    # 1-bit quantize one genuine-size SYNTHETIC expert, per-row mean abs scales.
    scales=[]; full=[]
    with open(path,'wb') as f:
        for rows,cols in [(H,D),(H,D),(D,H)]:
            w=rng.standard_normal((rows,cols),dtype=np.float32)/np.sqrt(np.float32(cols))
            scales.append(np.mean(np.abs(w),axis=1)); full.append(w)
            f.write(np.packbits(w>=0,axis=1).tobytes())
        # Other expert records are synthetic uniform random sign bits.
        for _ in range(E-1):
            f.write(rng.bytes(3*D*H//8))
        f.flush(); os.fsync(f.fileno())
        if hasattr(os,'posix_fadvise'): os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    ref=full[2]@(silu(full[0]@x)*(full[1]@x))
    del full,w
    t=time.perf_counter()
    out=np.zeros(D,np.float32)
    with open(path,'rb') as f:
        for j in range(E):
            s=scales if j==0 else [np.full(H,np.sqrt(2/np.pi/D),np.float32),np.full(H,np.sqrt(2/np.pi/D),np.float32),np.full(D,np.sqrt(2/np.pi/H),np.float32)]
            g=matvec(f,H,D,x,s[0]); u=matvec(f,H,D,x,s[1]); y=matvec(f,D,H,silu(g)*u,s[2]); out+=y/E
            if j==0: similarity=cos(ref,y)
    result={'synthetic_only':True,'selected_and_shared_experts':E,'matrix_weights_processed':E*3*D*H,'packed_sign_bytes_read':os.path.getsize(path),'seconds':time.perf_counter()-t,'peak_process_rss_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'address_space_cap_bytes':2_000_000_000,'one_random_expert_output_cosine':similarity,'output_finite':bool(np.isfinite(out).all())}
    print(json.dumps(result,indent=2))
