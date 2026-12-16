"""PEA-032: progressive certified file-backed output projection.
Measures actual pread-requested bytes, not physical device reads unless separately reported.
Full FP64 reference; not native Kimi precision or top-p equivalence.
"""
import argparse, json, os, sys, time, tempfile, math
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np

def io_read_bytes():
    try:
        return int(next(x.split()[1] for x in Path("/proc/self/io").read_text().splitlines() if x.startswith("read_bytes:")))
    except (OSError,StopIteration,ValueError):return None

class Head:
    def __init__(self,w,block,group,path):
        self.v,self.d=w.shape; self.block=block;self.group=group
        assert self.d%block==0
        self.order=np.argsort(-np.linalg.norm(w,axis=0),kind="stable")
        self.steps=self.d//block
        w=np.ascontiguousarray(w[:,self.order],dtype=np.float64)
        # Tail norms stored once; one scalar per row per possible screening boundary.
        self.tail=np.stack([np.linalg.norm(w[:,k*block:],axis=1) for k in range(self.steps+1)])
        self.fullnorm=self.tail[0]
        self.path=path
        with open(path,"wb") as f:
            for k in range(self.steps):
                f.write(np.ascontiguousarray(w[:,k*block:(k+1)*block]).tobytes())
        self.fd=os.open(path,os.O_RDONLY)
    def close(self):os.close(self.fd)
    def compute(self,h,noise,screen):
        h=h[self.order];scores=noise.copy();alive=np.ones(self.v,dtype=bool)
        read=0;calls=0;counts=[]
        before=io_read_bytes();start=time.perf_counter()
        for k in range(self.steps):
            # Group rows for contiguous pread; merge adjacent groups.
            groups=np.unique(np.flatnonzero(alive)//self.group)
            starts=np.r_[0,np.flatnonzero(np.diff(groups)>1)+1]
            ends=np.r_[starts[1:],len(groups)]
            for lo,hi in zip(starts,ends):
                first=int(groups[lo])*self.group
                last=min(self.v,(int(groups[hi-1])+1)*self.group)
                n=(last-first)*self.block*8
                data=os.pread(self.fd,n,(k*self.v+first)*self.block*8)
                if len(data)!=n:raise IOError("short weight read")
                read+=len(data);calls+=1
                w=np.frombuffer(data,dtype=np.float64).reshape(last-first,self.block)
                scores[first:last]+=w@h[k*self.block:(k+1)*self.block]
            if screen and k+1<self.steps:
                # Discard only if upper is strictly below a surviving lower bound.
                radius=self.tail[k+1]*np.linalg.norm(h[(k+1)*self.block:])
                radius+=1e-10*(1+np.abs(scores)+radius+self.fullnorm*np.linalg.norm(h)+np.abs(noise))
                threshold=np.max((scores-radius)[alive])
                alive &= scores+radius>=threshold
            counts.append(int(alive.sum()))
        ids=np.flatnonzero(alive);selected=int(ids[np.argmax(scores[ids])])
        sec=time.perf_counter()-start;after=io_read_bytes()
        return dict(selected=selected,weight_read_bytes=read,read_calls=calls,candidates=counts,seconds=sec,physical_read_bytes=None if before is None or after is None else after-before)

def fixture():
    rng=np.random.default_rng(32);n=0
    with tempfile.TemporaryDirectory() as td:
        for v,d in [(37,16),(128,32)]:
            w=rng.normal(size=(v,d))
            for b in [4,8]:
                head=Head(w,b,7,Path(td)/"fixture.bin")
                for _ in range(20):
                    h=rng.normal(size=d)
                    for noise in (np.zeros(v),rng.gumbel(size=v)):
                        ref=int(np.argmax(w@h+noise))
                        for mode in [False,True]:
                            r=head.compute(h,noise,mode)
                            assert r["selected"]==ref
                            assert r["weight_read_bytes"]<=w.nbytes
                            n+=1
                head.close()
    return n

def main():
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--directory");p.add_argument("--out",default="output/progressive.json");a=p.parse_args()
    checks=fixture();print("fixture comparisons",checks,flush=True)
    if a.self_test:return
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v26"))
    from runtime import Runtime
    root=Path(a.directory);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(fixture_comparisons=checks,rows=[],models=[],scope="Two actual trained PEA-027 student heads, held-out token IDs, FP64, fixed block schedules and grouped file reads, greedy and one shared Gumbel draw per position; not official sampler, Kimi, hard memory cap or end-to-end performance. Norm metadata precomputed and held in memory. Full model also resident in evaluator. OS file cache may satisfy all preads; physical read bytes separately reported. Timing includes Python overhead.")
    rng=np.random.default_rng(3207)
    with tempfile.TemporaryDirectory() as td:
        for mode in ["aux_0","aux_1"]:
            m=Runtime(root/f"student_{mode}.npz")
            with np.load(root/f"reference_{mode}.npz",allow_pickle=False) as z:ids=z["ids"]
            hs=[];original=m.logits
            def capture(x):
                hs.append(m.linear(m.rms(x,"norm.weight"),"write.weight").copy())
                return original(x)
            m.logits=capture
            for token in ids:m.step(int(token))
            w=m.w["code.weight"].astype(np.float64);v,d=w.shape
            noises=[rng.gumbel(size=v) for h in hs]
            for b,g in [(8,64),(8,256),(16,64),(16,256)]:
                head=Head(w,b,g,Path(td)/"head.bin")
                report["models"].append(dict(mode=mode,block=b,group=g,weight_bytes=w.nbytes,tail_table_bytes=head.tail.nbytes,ordering_bytes=head.order.nbytes,file_bytes=head.path.stat().st_size))
                for pos,h in enumerate(hs):
                    h=h.astype(np.float64)
                    for sampler,noise in [("greedy",np.zeros(v)),("gumbel",noises[pos])]:
                        t=time.perf_counter();ref=int(np.argmax(w@h+noise));dense_sec=time.perf_counter()-t
                        for screen in [False,True]:
                            r=head.compute(h,noise,screen)
                            report["rows"].append(dict(mode=mode,block=b,group=g,pos=pos,sampler=sampler,screen=screen,reference=ref,match=r["selected"]==ref,dense_seconds=dense_sec,**r))
                head.close()
                out.write_text(json.dumps(report,indent=2))
    report["summary"]=[]
    for meta in report["models"]:
        for sampler in ["greedy","gumbel"]:
            for screen in [False,True]:
                rr=[r for r in report["rows"] if all(r[k]==meta[k] for k in ["mode","block","group"]) and r["sampler"]==sampler and r["screen"]==screen]
                report["summary"].append(dict(mode=meta["mode"],block=meta["block"],group=meta["group"],sampler=sampler,screen=screen,n=len(rr),matches=sum(r["match"] for r in rr),mean_weight_fraction=float(np.mean([r["weight_read_bytes"]/meta["weight_bytes"] for r in rr])),mean_calls=float(np.mean([r["read_calls"] for r in rr])),median_seconds=float(np.median([r["seconds"] for r in rr])),median_dense_seconds=float(np.median([r["dense_seconds"] for r in rr])),physical_read_bytes=sum(r["physical_read_bytes"] or 0 for r in rr)))
    out.write_text(json.dumps(report,indent=2));print(json.dumps(report["summary"]),flush=True)
    assert all(r["match"] for r in report["rows"])
if __name__=="__main__":main()
