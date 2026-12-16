"""Synthetic MXFP4 row-stream benchmark; not Kimi checkpoint or full inference."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse, hashlib, json, resource, tempfile, time
from pathlib import Path
import numpy as np
LUT=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],np.float32)
D=3584; H=3072

def decode(b):
    # custom interleaved 17-byte blocks; not necessarily checkpoint layout
    p=b[...,:16];s=b[...,16].astype(np.int16)
    if np.any(s==255):raise ValueError('NaN scale not supported')
    y=np.empty((*p.shape[:-1],32),np.float32)
    y[...,::2]=LUT[p&15];y[...,1::2]=LUT[p>>4]
    return (y*np.exp2(s.astype(np.float32)-127)[...,None]).reshape(b.shape[0],-1)

def mv(f,off,rows,cols,x,tile):
    width=cols//32*17;out=np.empty(rows,np.float32)
    f.seek(off)
    for i in range(0,rows,tile):
        n=min(tile,rows-i); raw=f.read(n*width)
        if len(raw)!=n*width:raise EOFError('short matrix')
        out[i:i+n]=decode(np.frombuffer(raw,np.uint8).reshape(n,cols//32,17))@x
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--experts',type=int,default=64);p.add_argument('--tile',type=int,default=64);p.add_argument('--cap-mib',type=int,default=256);a=p.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(a.cap_mib*2**20,a.cap_mib*2**20))
    rng=np.random.default_rng(15);shapes=[(H,D),(H,D),(D,H)];sizes=[r*c//32*17 for r,c in shapes];one=sum(sizes)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'experts.bin';t=time.perf_counter()
        with path.open('wb') as f:
            for e in range(a.experts):
                for rows,cols in shapes:
                    for i in range(0,rows,a.tile):
                        b=rng.integers(0,256,(min(a.tile,rows-i),cols//32,17),dtype=np.uint8);b[...,16]=rng.integers(118,123,b.shape[:-1],dtype=np.uint8);f.write(b.tobytes())
            f.flush();os.fsync(f.fileno())
        gen=time.perf_counter()-t;x=rng.standard_normal(D,dtype=np.float32);t=time.perf_counter();hashes=[];max_rel=0.;max_abs=0.
        with path.open('rb') as f:
            for e in range(a.experts):
                o=e*one;g=mv(f,o,H,D,x,a.tile);u=mv(f,o+sizes[0],H,D,x,a.tile);z=(g/(1+np.exp(-np.clip(g,-80,80))))*u;y=mv(f,o+sum(sizes[:2]),D,H,z,a.tile);hashes.append(hashlib.sha256(y.tobytes()).hexdigest())
        secs=time.perf_counter()-t
        # Compare alternate row partition of every matrix for three experts.
        with path.open('rb') as f:
            for e in (0,a.experts//2,a.experts-1):
                o=e*one;g=mv(f,o,H,D,x,a.tile);u=mv(f,o+sizes[0],H,D,x,a.tile);z=(g/(1+np.exp(-np.clip(g,-80,80))))*u;y=mv(f,o+sum(sizes[:2]),D,H,z,a.tile)
                g2=mv(f,o,H,D,x,127);u2=mv(f,o+sizes[0],H,D,x,127);z2=(g2/(1+np.exp(-np.clip(g2,-80,80))))*u2;y2=mv(f,o+sum(sizes[:2]),D,H,z2,127)
                max_rel=max(max_rel,float(np.linalg.norm(y-y2)/np.linalg.norm(y2)));max_abs=max(max_abs,float(np.max(abs(y-y2))));assert np.allclose(y,y2,rtol=1e-4,atol=1e-4)
        print(json.dumps(dict(experts=a.experts,parameters=a.experts*3*D*H,storage_bytes=path.stat().st_size,cap_mib=a.cap_mib,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,generate_s=gen,compute_s=secs,expert_ms=1000*secs/a.experts,logical_read_GB_s=path.stat().st_size/secs/1e9,reference_max_rel_l2=max_rel,reference_max_abs=max_abs,output_sha256=hashlib.sha256(''.join(hashes).encode()).hexdigest(),tile=a.tile,scope='synthetic MXFP4, SwiGLU-like; file cache not counted; no Kimi tensors'),indent=2))
if __name__=='__main__':main()
