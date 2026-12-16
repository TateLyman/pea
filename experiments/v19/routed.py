"""PEA-020: bounded real Kimi routed MoE subsystem, synthetic hidden state.
Not complete transformer layer, official GPU parity, or end-to-end inference.
Download at most 512 MiB of tensor ranges, never whole shards.
"""
import os
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"
import argparse, ctypes, hashlib, json, re, sys, time, resource, collections
from pathlib import Path
from urllib.parse import quote
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v07"))
from structure import Reader,MODEL,REV
from verify import reference

class BoundedReader(Reader):
    def get(self,shard,offset,n):
        if not 0<n<=8*1024**2 or self.bytes+n>512*1024**2:raise ValueError("bounded transfer cap")
        end=offset+n-1
        with self.s.get(self.base+quote(shard,safe="/"),headers={"Range":f"bytes={offset}-{end}","Accept-Encoding":"identity"},stream=True,timeout=(20,90)) as r:
            m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers.get("Content-Range",""))
            if r.status_code!=206 or not m or tuple(map(int,m.groups()[:2]))!=(offset,end):raise RuntimeError(f"range rejected {r.status_code}")
            b=r.raw.read(n+1)
            if len(b)!=n:raise RuntimeError("short range")
        self.bytes+=n
        return b
    def tensor(self,name):
        shard=self.index[name];base,h=self.header(shard);v=h[name];lo,hi=v["data_offsets"]
        if hi-lo>100*1024**2:raise ValueError("individual tensor cap")
        b=b"".join(self.get(shard,base+p,min(8*1024**2,hi-p)) for p in range(lo,hi,8*1024**2))
        if v["dtype"]=="BF16":a=(np.frombuffer(b,dtype="<u2").astype(np.uint32)<<16).view(np.float32)
        elif v["dtype"]=="F32":a=np.frombuffer(b,dtype="<f4").copy()
        else:raise ValueError(f"unsupported dense tensor {name} {v}")
        return a.reshape(v["shape"]),dict(name=name,shape=v["shape"],dtype=v["dtype"],sha256=hashlib.sha256(b).hexdigest())

def rel(a,b):
    return float(np.linalg.norm(a.astype("d")-b.astype("d"))/max(np.linalg.norm(b.astype("d")),1e-30))
def bf(x):return torch.from_numpy(np.ascontiguousarray(x)).to(torch.bfloat16).float().numpy()
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-80,80)))
def situ(g,u):return (4*np.tanh(g/4)*sigmoid(g)*25*np.tanh(u/25)).astype(np.float32)
def rms(x,w,eps):return x/np.sqrt(np.mean(x.astype("d")**2)+eps)*w
def select(logits,bias,k):
    raw=sigmoid(logits)
    ids=np.argsort(-(raw+bias),kind="stable")[:k]
    return ids,raw[ids]/raw[ids].sum()

def smoke():
    x=np.array([-1.,0.,1.,2.],np.float32);b=np.array([0.,1.,0.,0.],np.float32)
    ids,w=select(x,b,2);assert ids.tolist()==[1,3] and abs(w.sum()-1)<1e-6
    assert situ(np.zeros(2,np.float32),np.ones(2,np.float32)).tolist()==[0,0]

def main():
    p=argparse.ArgumentParser();p.add_argument("--lib",required=True);p.add_argument("--out",required=True);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    torch.set_num_threads(2);smoke()
    if a.self_test:print("router and SiTU fixtures passed");return
    lib=ctypes.CDLL(a.lib);F=ctypes.POINTER(ctypes.c_float);U=ctypes.POINTER(ctypes.c_uint8)
    lib.matrix_probe.argtypes=[U,ctypes.c_int,ctypes.c_int,F,F]
    report=dict(model=MODEL,revision=REV,layer=47,tensors=[],experts=[],route_traces=[],scope="real Kimi routed MoE subsystem, one synthetic hidden vector; no shared experts, attention, residual, official GPU casts, or token generation; cache trace synthetic; process RSS not total memory cap")
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    def save():out.write_text(json.dumps(report,indent=2))
    save();rd=BoundedReader(MODEL,REV);start=time.perf_counter()
    cfg=rd.s.get(rd.base+"config.json",timeout=(20,60));cfg.raise_for_status();config=cfg.json().get("text_config",cfg.json())
    D=config["hidden_size"];d=config["routed_expert_hidden_size"];k=config["num_experts_per_token"];E=config["num_experts"]
    assert config["moe_router_activation_func"]=="sigmoid" and config["num_expert_group"]==1 and config["moe_renormalize"]
    assert config["latent_moe_use_norm"] and k==16 and D==7168 and d==3584 and E==896
    prefix="language_model.model.layers.47.block_sparse_moe."
    def load(suffix):
        x,m=rd.tensor(prefix+suffix);report["tensors"].append(m);save();return x
    gate=load("gate.weight");bias=load("gate.e_score_correction_bias").reshape(-1)
    assert gate.shape==(E,D) and bias.shape==(E,)
    rng=np.random.default_rng(20261215);x=bf(rng.normal(size=D).astype(np.float32))
    ids,w=select(gate@x,bias,k)
    logits_ref=torch.from_numpy(gate).double()@torch.from_numpy(x).double()
    raw=torch.sigmoid(logits_ref);rid=(raw+torch.from_numpy(bias).double()).topk(k).indices.numpy()
    assert set(ids)==set(rid),"router set mismatch"
    report["routing"]=dict(ids=ids.tolist(),weights=w.tolist(),reference_ids=rid.tolist(),score_margin=float(np.sort(sigmoid(gate@x)+bias)[-k]-np.sort(sigmoid(gate@x)+bias)[-k-1]))
    # Sensitivity to synthetic adjacent hidden-state correlation, not real token traffic.
    for rho in (0,.5,.9,.99):
        X=np.empty((128,D),np.float32);X[0]=rng.normal(size=D)
        for i in range(1,len(X)):X[i]=rho*X[i-1]+np.sqrt(1-rho*rho)*rng.normal(size=D)
        S=sigmoid(X@gate.T)+bias
        routes=np.argsort(-S,axis=1,kind="stable")[:,:k]
        overlap=float(np.mean([len(set(a)&set(b))/k for a,b in zip(routes,routes[1:])]))
        for cap in (0,1,4,16,32,64):
            cache=collections.OrderedDict();hits=0
            for row in routes:
                for e in row:
                    e=int(e)
                    if e in cache:hits+=1;cache.move_to_end(e)
                    elif cap:
                        cache[e]=None
                        if len(cache)>cap:cache.popitem(last=False)
            report["route_traces"].append(dict(rho=rho,cache_experts=cap,adjacent_overlap=overlap,hit_fraction=hits/(len(routes)*k)))
    del gate;save()
    down=load("routed_expert_down_proj.weight")
    assert down.shape==(d,D)
    z=(down@x).astype(np.float32);zr=(torch.from_numpy(down).double()@torch.from_numpy(x).double()).float().numpy();del down
    report["latent_projection_rel_l2"]=rel(z,zr)
    lut=torch.tensor([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype=torch.float64)
    def mat(e,proj,a,b,c):
        # Three candidate paths: native float32, independent FP64 dot/reference FP8,
        # and native with explicit BF16 intermediates (ablation, not official).
        base=prefix+f"experts.{int(e)}.{proj}."
        pk=base+"weight_packed";sk=base+"weight_scale";_,hdr=rd.header(rd.index[pk]);n=hdr[pk]["shape"][0]
        p,hp=rd.rows(pk,0,n);s,hs=rd.rows(sk,0,n);cols=p.shape[1]*2
        assert s.shape==(n,cols//32) and all(len(v)==cols for v in (a,b,c))
        W=np.empty((n,cols//32,17),np.uint8);W[:,:,:16]=p.reshape(n,-1,16);W[:,:,16]=s
        def native(x):
            x=np.ascontiguousarray(x,np.float32);o=np.empty(n,np.float32)
            assert lib.matrix_probe(W.ctypes.data_as(U),n,cols,x.ctypes.data_as(F),o.ctypes.data_as(F))==0
            return o
        y=native(a);yb=native(c);_,qb=reference(np.ascontiguousarray(b,np.float32));q=torch.from_numpy(qb).double()
        ref=[]
        for i in range(0,n,64):
            pp=torch.from_numpy(p[i:i+64].copy()).long()
            dense=torch.stack([lut[pp&15],lut[pp>>4]],dim=-1).reshape(-1,cols//32,32)
            dense=torch.ldexp(dense,torch.from_numpy(s[i:i+64].copy()).int()[:,:,None]-127).reshape(-1,cols)
            ref.append((dense@q).float().numpy())
        yr=np.concatenate(ref)
        assert np.isfinite(y).all() and np.isfinite(yr).all() and np.isfinite(yb).all()
        return y,yr,yb,dict(projection=proj,shape=[n,cols],packed_sha256=hp,scale_sha256=hs,path_relative_l2=rel(y,yr))
    v=np.zeros(d,np.float64);vr=v.copy();vb=v.copy()
    for e,weight in zip(ids,w):
        g,gr,gb,a1=mat(e,"w1",z,zr,bf(z));u,ur,ub,a2=mat(e,"w3",z,zr,bf(z))
        act=situ(g,u);actr=(4*torch.tanh(torch.from_numpy(gr)/4)*torch.sigmoid(torch.from_numpy(gr))*25*torch.tanh(torch.from_numpy(ur)/25)).numpy()
        y,yr,yb,a3=mat(e,"w2",act,actr,bf(situ(bf(gb),bf(ub))))
        v+=float(weight)*y.astype("d");vr+=float(weight)*yr.astype("d");vb+=float(weight)*bf(yb).astype("d")
        report["experts"].append(dict(id=int(e),projections=[a1,a2,a3],output_relative_l2=rel(y,yr),bf16_policy_relative_l2=rel(yb,y)));save()
    norm=load("routed_expert_norm.weight");up=load("routed_expert_up_proj.weight")
    assert norm.shape==(d,) and up.shape==(D,d)
    eps=config["rms_norm_eps"];factor=config["routed_scaling_factor"]
    y=(up@rms((v*factor).astype(np.float32),norm,eps)).astype(np.float32)
    yr=(torch.from_numpy(up).double()@torch.from_numpy(rms((vr*factor).astype(np.float32),norm,eps)).double()).float().numpy()
    yb=bf(up@bf(rms(bf((vb*factor).astype(np.float32)),norm,eps)))
    report.update(output_relative_l2=rel(y,yr),bf16_policy_relative_l2=rel(yb,y),output_sha256=hashlib.sha256(y.tobytes()).hexdigest(),range_bytes=rd.bytes,elapsed_seconds=time.perf_counter()-start,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    save();print(json.dumps({k:v for k,v in report.items() if k not in ("tensors","experts","route_traces")}),flush=True)
    assert len(report["experts"])==16
if __name__=="__main__":main()
