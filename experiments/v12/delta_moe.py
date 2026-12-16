"""PEA-012: DELTA with KV rollback on a real pretrained sparse MoE.
Greedy exactness and sampling-law correction; disk-backed external storage.
No Kimi-equivalence claim. /proc read_bytes is physical process-attributed IO, often zero when cached.
"""
import argparse, collections, hashlib, json, math, os, resource, tempfile, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
import numpy as np

def accept(p,q,x,u,rng):
    if q[x]<=0: raise ValueError('proposal outside support')
    if u<min(1.,p[x]/q[x]): return x,True
    r=np.maximum(p-q,0)
    return int(rng.choice(len(r),p=r/r.sum())),False

def selftest():
    rng=np.random.default_rng(7);rows=[]
    for v in (3,17,128):
        for scenario in ('random','matched','disjoint','point_draft'):
            p=rng.dirichlet(np.ones(v));q=rng.dirichlet(np.ones(v))
            if scenario=='matched':q=p.copy()
            if scenario=='disjoint':
                p[v//2:]=0;p/=p.sum();q[:v//2]=0;q/=q.sum()
            if scenario=='point_draft':q[:]=0;q[int(np.argmax(p))]=1
            n=100000;x=rng.choice(v,n,p=q);ok=rng.random(n)<np.minimum(1,p[x]/q[x]);z=x.copy();r=np.maximum(p-q,0)
            if (~ok).any():z[~ok]=rng.choice(v,(~ok).sum(),p=r/r.sum())
            empirical=np.bincount(z,minlength=v)/n;analytic=np.minimum(p,q)+r
            assert np.max(abs(analytic-p))<1e-14
            rows.append(dict(vocab=v,scenario=scenario,draws=n,acceptance=float(ok.mean()),expected_acceptance=float(np.minimum(p,q).sum()),empirical_tv=float(abs(empirical-p).sum()/2),exact_identity_error=float(np.max(abs(analytic-p)))))
    return rows

def top_p(logits,p=.95):
    z=np.asarray(logits,dtype=np.float64);z-=z.max();z=np.exp(z);z/=z.sum()
    ids=np.argsort(-z,kind='stable');cut=np.searchsorted(np.cumsum(z[ids]),p,side='left')+1
    z[ids[cut:]]=0;z/=z.sum();return z

def io_read():
    return int(next(x.split()[1] for x in Path('/proc/self/io').read_text().splitlines() if x.startswith('read_bytes:')))

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',default='output/v12.json');a.add_argument('--self-test',action='store_true');a.add_argument('--tokens',type=int,default=16);a=a.parse_args()
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);report={'sampling_selftest':selftest(),'rows':[]}
    def save():out.write_text(json.dumps(report,indent=2))
    save()
    if a.self_test:return
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache
    from accelerate import disk_offload
    from accelerate.utils.offload import OffloadedWeightsLoader
    from huggingface_hub import HfApi
    from datasets import load_dataset
    torch.set_num_threads(2);torch.manual_seed(7)
    mid='FlameF0X/TinyMoE-100m-2x8-retrained';rev=HfApi().model_info(mid).sha
    ds='roneneldan/TinyStories';dr=HfApi().dataset_info(ds).sha
    tok=AutoTokenizer.from_pretrained(mid,revision=rev)
    m=AutoModelForCausalLM.from_pretrained(mid,revision=rev,torch_dtype=torch.float32,attn_implementation='eager').eval()
    report.update(model=mid,revision=rev,dataset=ds,dataset_revision=dr,config=vars(a),params=sum(p.numel() for p in m.parameters()),scope='real small Mixtral-style MoE, not Kimi; process RSS not hard system RAM cap; sampling distribution conditional on numerically identical target probabilities')
    # Training-only ngram counts, independent of held-out prompts.
    tables=[collections.defaultdict(collections.Counter) for _ in range(3)];freq=collections.Counter();hashes=[]
    for row in load_dataset(ds,revision=dr,split='train',streaming=True).skip(4096).take(256):
        text=row['text'];hashes.append(hashlib.sha256(text.encode()).hexdigest());ids=tok(text,truncation=True,max_length=128).input_ids
        for i,t in enumerate(ids):
            freq[t]+=1
            for k in range(1,min(i,3)+1):tables[k-1][tuple(ids[i-k:i])][t]+=1
    default=freq.most_common(1)[0][0]
    draft=[{k:v.most_common(1)[0][0] for k,v in t.items()} for t in tables]
    def propose(seq):
        for k in range(min(3,len(seq)),0,-1):
            p=draft[k-1].get(tuple(seq[-k:]))
            if p is not None:return p
        return default
    prompts=[];ph=[]
    for row in load_dataset(ds,revision=dr,split='validation',streaming=True).skip(4096):
        text=row['text'];h=hashlib.sha256(text.encode()).hexdigest();ids=tok(text,truncation=True,max_length=12).input_ids
        if len(ids)!=12 or h in hashes or h in ph:continue
        prompts.append(ids);ph.append(h)
        if len(prompts)==3:break
    assert len(prompts)==3
    report.update(train_hashes=hashes,prompt_hashes=ph,draft_entries=sum(len(t) for t in draft));save()
    def resident_ref(prompt):
        seq=list(prompt)
        with torch.inference_mode():
            for _ in range(a.tokens):seq.append(int(m(torch.tensor([seq]),use_cache=False).logits[0,-1].argmax()))
        return seq
    refs=[resident_ref(p) for p in prompts]
    count={'bytes':0,'expert_bytes':0,'calls':0};original=OffloadedWeightsLoader.__getitem__
    def read(self,key):
        x=original(self,key)
        if key not in self.state_dict:
            n=x.numel()*x.element_size();count['bytes']+=n
            if '.experts.' in key:count['expert_bytes']+=n
        return x
    OffloadedWeightsLoader.__getitem__=read
    with tempfile.TemporaryDirectory() as tmp:
        m=disk_offload(m,offload_dir=tmp,execution_device=torch.device('cpu'))
        report['teacher_disk_bytes']=sum(p.stat().st_size for p in Path(tmp).rglob('*') if p.is_file())
        def forward(ids,cache):
            count['calls']+=1
            with torch.inference_mode():
                o=m(torch.tensor([ids]),past_key_values=cache,use_cache=True)
                return o.logits[0].float().cpu().numpy(),o.past_key_values
        def generate(prompt,block,stochastic,seed):
            seq=list(prompt);end=len(seq)+a.tokens;count.update(bytes=0,expert_bytes=0,calls=0)
            before=io_read();t=time.perf_counter();rng=np.random.default_rng(seed);accepted=proposed=0;max_tv=0.
            _,cache=forward(seq[:-1],DynamicCache())
            while len(seq)<end:
                n=min(block,end-len(seq));d=[]
                for _ in range(n):d.append(propose(seq+d))
                logits,cache=forward([seq[-1]]+d,cache)
                k=0
                while k<n:
                    if stochastic:
                        p=top_p(logits[k]);q=np.zeros_like(p);q[d[k]]=1
                        token,ok=accept(p,q,d[k],rng.random(),rng)
                    else:
                        token=int(logits[k].argmax());ok=token==d[k]
                    proposed+=1
                    if not ok:
                        seq.append(token);break
                    seq.append(d[k]);accepted+=1;k+=1
                else:
                    if len(seq)<end:
                        p=top_p(logits[n]) if stochastic else None
                        seq.append(int(rng.choice(len(p),p=p)) if stochastic else int(logits[n].argmax()))
                # Cache holds committed prefix except last token, plus any rejected suffix.
                cache.crop(len(seq)-1)
                assert cache.get_seq_length()==len(seq)-1
            return seq,dict(seconds=time.perf_counter()-t,physical_read_bytes=io_read()-before,logical_bytes=count['bytes'],expert_bytes=count['expert_bytes'],teacher_calls=count['calls'],accepted=accepted,proposals_tested=proposed)
        for i,prompt in enumerate(prompts):
            for b in (0,1,4,8):
                seq,metrics=generate(prompt,b,False,7+i);row=dict(prompt=i,block=b,mode='greedy',exact=seq==refs[i],tokens=a.tokens,**metrics)
                report['rows'].append(row);save();print(row,flush=True)
            for b in (0,4):
                seq,metrics=generate(prompt,b,True,77+i);row=dict(prompt=i,block=b,mode='top_p_0.95',tokens=a.tokens,output_sha256=hashlib.sha256(np.asarray(seq,dtype='<u4').tobytes()).hexdigest(),**metrics)
                report['rows'].append(row);save();print(row,flush=True)
        # Compare cached batched logits to independently reconstructed prefix logits for a fixed draft.
        checks=[]
        for prompt in prompts:
            d=[]
            for _ in range(4):d.append(propose(prompt+d))
            _,cache=forward(prompt[:-1],DynamicCache());batch,_=forward([prompt[-1]]+d,cache)
            for k in range(5):
                with torch.inference_mode():ref=m(torch.tensor([prompt+d[:k]]),use_cache=False).logits[0,-1].float().cpu().numpy()
                checks.append(dict(position=k,max_abs_logit_delta=float(np.max(np.abs(ref-batch[k]))),top_p_tv=float(np.abs(top_p(ref)-top_p(batch[k])).sum()/2)))
        report['prefix_checks']=checks;report['peak_process_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024;save()
        assert all(r['exact'] for r in report['rows'] if r['mode']=='greedy')
        assert any(r['expert_bytes']>0 for r in report['rows']), 'expert IO counters empty'
if __name__=='__main__':main()
