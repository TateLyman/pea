"""PEA-026 standalone NumPy token-ID decoder for PEA-025 student NPZ.
No teacher or torch at inference. FP16 checkpoint expanded to FP32; per-depth KV.
No tokenizer, no official Kimi claim. RLIMIT_AS is not a system RAM cap.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse, hashlib, json, math, resource, time
from pathlib import Path
import numpy as np

class Runtime:
    def __init__(self,path,heads=4):
        with np.load(path,allow_pickle=False) as z:
            self.w={k:np.array(z[k],dtype=np.float32,order='C') for k in z.files}
        self.depth,self.d=self.w['step'].shape
        self.context=self.w['pos'].shape[0];self.heads=heads;self.hd=self.d//heads
        assert self.d%heads==0 and self.context>0
        self.shared='code.weight' in self.w
        self.vocab=self.w['code.weight' if self.shared else 'embed.weight'].shape[0]
        self.tied='blocks.1.qkv.weight' not in self.w
        self.k=np.empty((self.depth,self.heads,self.context,self.hd),np.float32)
        self.v=np.empty_like(self.k);self.n=0
    def reset(self):self.n=0
    def rms(self,x,key):
        return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.finfo(np.float32).eps)*self.w[key]
    def linear(self,x,key):return x@self.w[key].T
    def embed(self,ids):
        if self.shared:return self.linear(self.w['code.weight'][ids],'read.weight')
        return self.w['embed.weight'][ids]
    def logits(self,x):
        z=self.rms(x,'norm.weight')
        if self.shared:return self.linear(self.linear(z,'write.weight'),'code.weight')
        return self.linear(z,'head.weight')
    def ffn(self,x,p):
        z=self.rms(x,p+'n2.weight');g=self.linear(z,p+'g.weight')
        a=g/(1+np.exp(-np.clip(g,-80,80)))
        return x+self.linear(a*self.linear(z,p+'u.weight'),p+'down.weight')
    def step(self,token):
        if self.n>=self.context:raise ValueError('checkpoint context exhausted')
        if not 0<=token<self.vocab:raise ValueError('bad token')
        x=self.embed(token)+self.w['pos'][self.n]
        for l in range(self.depth):
            p=f'blocks.{0 if self.tied else l}.';x=x+self.w['step'][l]
            q,k,v=self.linear(self.rms(x,p+'n1.weight'),p+'qkv.weight').reshape(3,self.heads,self.hd)
            self.k[l,:,self.n]=k;self.v[l,:,self.n]=v
            scores=np.einsum('hd,htd->ht',q,self.k[l,:,:self.n+1])/math.sqrt(self.hd)
            probs=np.exp(scores-scores.max(-1,keepdims=True));probs/=probs.sum(-1,keepdims=True)
            y=np.einsum('ht,htd->hd',probs,self.v[l,:,:self.n+1]).reshape(self.d)
            x=self.ffn(x+self.linear(y,p+'out.weight'),p)
        self.n+=1
        return self.logits(x)
    def full(self,ids):
        # Reference full-prefix NumPy computation, with no KV state.
        t=len(ids);x=self.embed(np.asarray(ids))+self.w['pos'][:t]
        for l in range(self.depth):
            p=f'blocks.{0 if self.tied else l}.';x=x+self.w['step'][l]
            q,k,v=self.linear(self.rms(x,p+'n1.weight'),p+'qkv.weight').reshape(t,3,self.heads,self.hd).transpose(1,2,0,3)
            s=q@k.transpose(0,2,1)/math.sqrt(self.hd);s=np.where(np.tri(t,dtype=bool),s,-np.inf)
            a=np.exp(s-s.max(-1,keepdims=True));a/=a.sum(-1,keepdims=True)
            y=(a@v).transpose(1,0,2).reshape(t,self.d)
            x=self.ffn(x+self.linear(y,p+'out.weight'),p)
        return self.logits(x)

def distribution(x):
    z=x.astype(np.float64);p=np.exp(z-z.max());return p/p.sum()

def evaluate(path,reps=5,seed=19):
    m=Runtime(path);g=np.random.default_rng(seed);tokens=g.integers(m.vocab,size=m.context).tolist()
    full=m.full(tokens);m.reset();incremental=np.stack([m.step(t) for t in tokens])
    maxdiff=float(np.max(np.abs(full-incremental)))
    tv=max(float(np.abs(distribution(a)-distribution(b)).sum()/2) for a,b in zip(full,incremental))
    agree=int(np.sum(full.argmax(-1)==incremental.argmax(-1)))
    if maxdiff>1e-3 or tv>1e-4 or agree!=len(tokens):raise RuntimeError(f'prefix mismatch {maxdiff} {tv} {agree}')
    timings={}
    prefix=min(8,m.context//2);n=min(32,m.context-prefix)
    for mode in ('full_prefix','cached'):
        times=[];allout=[]
        for _ in range(reps):
            ids=tokens[:prefix];m.reset()
            if mode=='cached':
                for t in ids:out=m.step(t)
            else:out=m.full(ids)[-1]
            start=time.perf_counter()
            for _ in range(n):
                t=int(out.argmax());ids.append(t)
                out=m.step(t) if mode=='cached' else m.full(ids)[-1]
            times.append(time.perf_counter()-start);allout.append(ids[prefix:])
        timings[mode]={'seconds':times,'median_tokens_per_second':n/float(np.median(times)),'output':allout[0],'deterministic':all(a==allout[0] for a in allout)}
    if timings['full_prefix']['output']!=timings['cached']['output']:raise RuntimeError('greedy mismatch')
    return dict(checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),checkpoint_bytes=Path(path).stat().st_size,fp32_weight_bytes=sum(v.nbytes for v in m.w.values()),kv_allocated_bytes=m.k.nbytes+m.v.nbytes,context=m.context,depth=m.depth,checked_positions=len(tokens),max_logit_abs=maxdiff,max_probability_tv=tv,argmax_matches=agree,generated_tokens=n,timings=timings,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='standalone token-ID NumPy runtime, no tokenizer; FP16 weight file expanded to FP32; process RSS not total system memory; actual checkpoint quality assessed separately')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('--out',required=True);p.add_argument('--reps',type=int,default=5);p.add_argument('--cap',type=int,default=2000000000);a=p.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(a.cap,a.cap))
    r=evaluate(a.checkpoint,a.reps);r['address_space_cap_bytes']=a.cap
    Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
