"""PEA-BRANCH: target-driven prefix-tree decoding, exact conditional on target logits.
The draft chooses which prefixes to evaluate, never which output to accept.
Local test: finite Markov teacher, synthetic routing. No Kimi performance claim.
"""
import argparse, heapq, json, math, time
from pathlib import Path
import numpy as np


def tree(probs, prefix, budget, depth, mode='best', routes=None):
    """Returns non-root paths, parents always before children. probs(prefix) normalized."""
    if budget <= 0: return []
    if mode == 'chain':
        path=();out=[]
        for _ in range(min(depth,budget)):
            path=path+(int(np.argmax(probs(prefix+path))),);out.append(path)
        return out
    if mode not in ('best','cost'): raise ValueError(mode)
    if mode=='cost' and routes is None: raise ValueError('cost requires route prediction')
    # Each node's marginal value under draft = probability of reaching its prefix.
    # With unit node cost and exact draft probabilities, max-heap is optimal for
    # expected covered edges, since descendant mass cannot exceed parent mass.
    heap=[];out=[]
    def expand(path,mass):
        if len(path)>=depth:return
        p=probs(prefix+path)
        # Only top budget candidates can ever fit in the remaining tree.
        for k in np.argsort(-p,kind='stable')[:budget]:
            if p[k]>0:heapq.heappush(heap,(-mass*float(p[k]),path+(int(k),)))
    expand((),1.)
    active=routes(prefix).copy() if mode=='cost' else set();expected=1.
    while heap and len(out)<budget:
        if mode=='cost':
            # Optimistic route oracle in the synthetic test. Real predictions can be wrong.
            # Pick the candidate with largest reduction in predicted bytes / expected output.
            def rate(item):
                neg,path=item;extra=len(routes(prefix+path)-active)
                return (len(active)+extra)/(expected-neg)
            j=min(range(len(heap)),key=lambda j:rate(heap[j]))
            if rate(heap[j])>=len(active)/expected:break
            neg,path=heap.pop(j);heapq.heapify(heap)
            active.update(routes(prefix+path));expected-=neg
        else:neg,path=heapq.heappop(heap)
        out.append(path);expand(path,-neg)
    return out


def pick(p,u):
    return min(len(p)-1,int(np.searchsorted(np.cumsum(p),u,side='right')))


def decode(prefix,uniforms,target,draft,budget,depth,mode,routes=None):
    seq=tuple(prefix);i=0;calls=loads=nodes=0
    while i<len(uniforms):
        paths=[()]+tree(draft,seq,budget,min(depth,len(uniforms)-i),mode,routes)
        lookup={path:target(seq+path) for path in paths};calls+=1;nodes+=len(paths)
        if routes is not None:
            loads+=len(set().union(*(routes(seq+path) for path in paths)))
        path=()
        while path in lookup and i<len(uniforms):
            token=pick(lookup[path],uniforms[i]);i+=1;seq+= (token,);path+=(token,)
    return seq,dict(calls=calls,logical_expert_loads=loads,verified_nodes=nodes)


def selftest():
    rows=[];start=time.perf_counter()
    for seed in (7,19,41):
        rng=np.random.default_rng(seed);v=16;layers=6;experts=48;k=4
        target_p=rng.dirichlet(np.full(v,.3),size=v)
        random_p=rng.dirichlet(np.ones(v),size=v)
        for noise in (0.,.25,.75):
            draft_p=(1-noise)*target_p+noise*random_p
            target=lambda s:target_p[s[-1]];draft=lambda s:draft_p[s[-1]]
            for locality in (0.,.75):
                # Every state/layer chooses k distinct experts; common experts are shared.
                tab=np.empty((v,layers,k),int)
                common=int(k*locality)
                for l in range(layers):
                    base=rng.choice(experts,common,replace=False)
                    rest=np.setdiff1d(np.arange(experts),base)
                    for i in range(v):tab[i,l]=np.r_[base,rng.choice(rest,k-common,replace=False)]
                route_sets=[set((l,int(e)) for l in range(layers) for e in tab[i,l]) for i in range(v)];route=lambda s:route_sets[s[-1]]
                scenarios=[(0,0,'chain')]+[(b,b,'chain') for b in (2,4,8)]+[(b,4,'best') for b in (2,4,8,16)]+[(b,4,'cost') for b in (2,4,8,16)]
                totals={str(x):dict(calls=0,logical_expert_loads=0,verified_nodes=0,matches=0,tokens=0) for x in scenarios}
                for j in range(6):
                    prefix=(int(rng.integers(v)),);u=rng.random(64)
                    ref,_=decode(prefix,u,target,draft,0,0,'chain',route)
                    for sc in scenarios:
                        seq,m=decode(prefix,u,target,draft,*sc,route);assert seq==ref
                        t=totals[str(sc)];t['matches']+=1;t['tokens']+=len(u)
                        for key,val in m.items():t[key]+=val
                for (b,d,m),t in zip(scenarios,totals.values()):
                    rows.append(dict(seed=seed,draft_noise=noise,shared_route_fraction=locality,budget=b,depth=d,mode=m,**t))
    return {'scope':'synthetic finite Markov teacher; unit expert load costs; routes depend on last token; no physical I/O or Kimi inference', 'elapsed_s':time.perf_counter()-start,'rows':rows}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='branch_selftest.json');a=p.parse_args();d=selftest();Path(a.out).write_text(json.dumps(d,indent=2));print('rows',len(d['rows']),'exact sequences',sum(r['matches'] for r in d['rows']),'tokens',sum(r['tokens'] for r in d['rows']),'elapsed',d['elapsed_s'])
