"""PEA-DELTA: exact greedy speculative verification with disk expert union.
Synthetic causal MoE, not Kimi; logical file reads, uncontrolled OS cache."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,json,time,tempfile,resource,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
class Teacher:
    def __init__(self,path,seed,d=48,h=64,v=64,L=4,E=64,k=4):
        self.d,self.h,self.v,self.L,self.E,self.k=d,h,v,L,E,k
        r=np.random.default_rng(seed)
        self.emb=r.normal(0,.4,(v,d)).astype('f4');self.head=r.normal(0,.6,(v,d)).astype('f4')
        self.routers=r.normal(0,1/d**.5,(L,E,d)).astype('f4');self.size=2*d*h*4
        with open(path,'wb') as f:
            for _ in range(L*E):
                f.write(r.normal(0,1/d**.5,(h,d)).astype('f4').tobytes());f.write(r.normal(0,.5/h**.5,(d,h)).astype('f4').tobytes())
        self.f=open(path,'rb');self.reset()
    def reset(self):self.reads=0;self.calls=0;self.positions=0
    def get(self,l,e):
        self.f.seek((l*self.E+e)*self.size);b=self.f.read(self.size)
        if len(b)!=self.size:raise EOFError('expert')
        self.reads+=len(b);a=np.frombuffer(b,dtype='f4');return a[:self.h*self.d].reshape(self.h,self.d),a[self.h*self.d:].reshape(self.d,self.h)
    def forward(self,prefix,last_n=1):
        x=self.emb[np.asarray(prefix)];z=np.cumsum(x,axis=0,dtype=np.float32)/np.sqrt(np.arange(1,len(x)+1,dtype='f4'))[:,None]
        z=(x+.35*z)[-last_n:].copy();self.calls+=1;self.positions+=len(z)
        for l in range(self.L):
            groups=defaultdict(list)
            for i,q in enumerate(z):
                for e in np.argsort(-(self.routers[l]@q),kind='stable')[:self.k]:groups[int(e)].append(i)
            delta=np.zeros_like(z)
            for e in sorted(groups):
                a,b=self.get(l,e)
                for i in groups[e]:delta[i]+=b@np.tanh(a@z[i])/self.k
            z=z+delta
        return np.stack([self.head@q for q in z])
    def greedy(self,prefix,n):
        out=list(prefix)
        for _ in range(n):out.append(int(self.forward(out)[0].argmax()))
        return out
class Draft:
    def __init__(self,seqs):
        tables=[defaultdict(Counter) for _ in range(3)];freq=Counter()
        for seq in seqs:
            for i,t in enumerate(seq):
                freq[t]+=1
                for k in range(1,min(3,i)+1):tables[k-1][tuple(seq[i-k:i])][t]+=1
        self.tables=[{k:min(c,key=lambda x:(-c[x],x)) for k,c in t.items()} for t in tables];self.default=min(freq,key=lambda x:(-freq[x],x))
    def next(self,prefix):
        for k in range(min(3,len(prefix)),0,-1):
            t=self.tables[k-1].get(tuple(prefix[-k:]))
            if t is not None:return t
        return self.default
    def bytes(self):return 1+sum((i+2)*len(t) for i,t in enumerate(self.tables))
def decode(t,d,prefix,n,block,mode,seed):
    out=list(prefix);end=len(prefix)+n;accepted=proposed=cycles=0;rng=np.random.default_rng(seed)
    hist=[];opts=[1,2,4,8];stats={k:[0,0] for k in opts}
    while len(out)<end:
        if block=='adaptive':
            untried=[k for k in opts if not stats[k][1]];k=untried[0] if untried else min(opts,key=lambda k:stats[k][0]/stats[k][1])
        else:k=int(block)
        chosen=k;k=min(k,end-len(out));draft=list(out)
        for _ in range(k):draft.append(d.next(draft) if mode=='learned' else int(rng.integers(t.v)))
        before=t.reads;start=len(out);truth=t.forward(draft,last_n=k+1).argmax(-1).tolist();m=0
        while m<k and truth[m]==draft[start+m]:m+=1
        out.extend(draft[start:start+m]);accepted+=m;proposed+=k;cycles+=1
        if len(out)<end:out.append(truth[m])
        emitted=len(out)-start;cost=t.reads-before;hist.append([k,m,emitted,cost])
        if block=='adaptive':stats[chosen][0]+=cost;stats[chosen][1]+=emitted
    return out,dict(accepted=accepted,proposed=proposed,cycles=cycles,history=hist)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results.json');p.add_argument('--tokens',type=int,default=48);a=p.parse_args();rows=[]
    variants=[('baseline',0),('learned',1),('learned',2),('learned',4),('learned',8),('learned','adaptive'),('random',4)]
    for seed in (7,19,41):
        with tempfile.TemporaryDirectory() as tmp:
            t=Teacher(Path(tmp)/'experts.bin',seed);rng=np.random.default_rng(seed+1000);prompts=[rng.integers(t.v,size=6).tolist() for _ in range(20)]
            d=Draft([t.greedy(q,48) for q in prompts[:16]])
            for i,q in enumerate(prompts[16:]):
                for mode,block in variants:
                    t.reset();start=time.perf_counter()
                    if mode=='baseline':out=t.greedy(q,a.tokens);ref=out;info=dict(accepted=0,proposed=0,cycles=t.calls)
                    else:out,info=decode(t,d,q,a.tokens,block,mode,seed+i)
                    sec=time.perf_counter()-start;exact=out==ref
                    rows.append(dict(seed=seed,prompt=i,mode=mode,block=block,exact=exact,tokens=a.tokens,seconds=sec,draft_bytes_est=d.bytes() if mode=='learned' else 0,**info,read_bytes=t.reads,teacher_calls=t.calls,positions_verified=t.positions,bytes_per_token=t.reads/a.tokens,output_sha=hashlib.sha256(bytes(out)).hexdigest()));assert exact
            t.f.close()
    report=dict(config=vars(a),scope='synthetic causal MoE; logical file reads; OS cache uncontrolled; draft bytes theoretical; not Kimi',peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows)
    Path(a.out).write_text(json.dumps(report,indent=2));print('rows',len(rows),'all exact',all(r['exact'] for r in rows),'rss',report['peak_rss_mib'])
    for mode,block in variants:
        rs=[r for r in rows if r['mode']==mode and r['block']==block];print(mode,block,'read MB/token',round(np.mean([r['bytes_per_token'] for r in rs])/1e6,4),'seconds',round(np.mean([r['seconds'] for r in rs]),4),'accepted',round(sum(r['accepted'] for r in rs)/max(1,sum(r['proposed'] for r in rs)),4),'calls',round(np.mean([r['teacher_calls'] for r in rs]),2))
if __name__=='__main__':main()
