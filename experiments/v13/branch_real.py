"""PEA-013: packed prefix trees with actual pretrained MoE router traces.
No KV cache or physical offload here; measure both full packed route union and
an idealized incremental-node union (not measured SSD bytes). No Kimi claim.
"""
import argparse, collections, hashlib, json, os, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
import numpy as np
import torch
from branch import tree, pick

MODEL="FlameF0X/TinyMoE-100m-2x8-retrained"
REV="0c1d097c964b949bc0092fa8e99c88c325421167"
DATA="roneneldan/TinyStories"
DREV="f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"

def top_p(logits,p=.95):
    x=np.asarray(logits,dtype=np.float64).copy()
    x-=x.max();x=np.exp(x);x/=x.sum()
    ids=np.argsort(-x,kind="stable")
    cut=np.searchsorted(np.cumsum(x[ids]),p,side="left")+1
    x[ids[cut:]]=0;x/=x.sum()
    return x

def pack(prefix,paths):
    n=len(prefix);assert n>0 and paths[0]==()
    ids=list(prefix);pos=list(range(n));node={():n-1}
    for path in paths[1:]:
        assert path[:-1] in node and path not in node
        node[path]=len(ids);ids.append(path[-1]);pos.append(n+len(path)-1)
    mask=torch.full((1,1,len(ids),len(ids)),torch.finfo(torch.float32).min)
    for i in range(n):mask[0,0,i,:i+1]=0
    for path in paths[1:]:
        i=node[path];mask[0,0,i,:n]=0
        for k in range(1,len(path)+1):mask[0,0,i,node[path[:k]]]=0
    return torch.tensor([ids]),torch.tensor([pos]),mask,node

def smoke():
    ids,pos,mask,node=pack((1,2),[(),(3,),(4,),(3,5)])
    assert ids.tolist()==[[1,2,3,4,5]]
    assert pos.tolist()==[[0,1,2,2,3]]
    assert (mask[0,0,node[(3,5)]]==0).nonzero().flatten().tolist()==[0,1,2,4]
    assert (mask[0,0,node[(4,)]]==0).nonzero().flatten().tolist()==[0,1,3]

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default="output/v13_real.json");p.add_argument("--tokens",type=int,default=16);p.add_argument("--prompts",type=int,default=3);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(7);smoke()
    if a.self_test:print("packed-tree mask selftest passed");return
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from datasets import load_dataset
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    m=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.float32,attn_implementation="eager").eval()
    k=m.config.num_experts_per_tok;v=m.config.vocab_size
    report=dict(model=MODEL,revision=REV,dataset=DATA,dataset_revision=DREV,config=vars(a),rows=[],prefix_checks=[],scope="packed tree, resident model, no KV cache; full union counts actual routed positions, node union is hypothetical incremental expert loads; no physical I/O; one small model")
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    def save():out.write_text(json.dumps(report,indent=2))
    save()
    def get(split,skip,n):
        rows=[];hashes=[]
        for row in load_dataset(DATA,revision=DREV,split=split,streaming=True).skip(skip):
            text=row["text"];ids=tok(text,truncation=True,max_length=64).input_ids
            h=hashlib.sha256(text.encode()).hexdigest()
            if len(ids)<16 or h in hashes:continue
            rows.append(ids);hashes.append(h)
            if len(rows)==n:break
        assert len(rows)==n
        return rows,hashes
    train,trh=get("train",8192,128);test,teh=get("validation",8192,a.prompts)
    assert not set(trh)&set(teh);report.update(train_hashes=trh,prompt_hashes=teh);save()
    tables=[collections.defaultdict(collections.Counter) for _ in range(3)]
    unigram=collections.Counter()
    for seq in train:
        for i,t in enumerate(seq):
            unigram[t]+=1
            for n in range(1,min(i,3)+1):tables[n-1][tuple(seq[i-n:i])][t]+=1
    def draft(prefix):
        c=unigram
        for n in range(min(3,len(prefix)),0,-1):
            if tuple(prefix[-n:]) in tables[n-1]:c=tables[n-1][tuple(prefix[-n:])];break
        x=np.zeros(v,np.float64)
        for t,n in c.items():x[t]=n
        return x/x.sum()
    def route_arrays(o):
        assert o.router_logits is not None
        return [x.topk(k,dim=-1).indices.cpu().numpy() for x in o.router_logits]
    route_counts=collections.defaultdict(collections.Counter)
    global_counts=collections.defaultdict(collections.Counter)
    with torch.inference_mode():
        for seq in train[:32]:
            o=m(torch.tensor([seq]),use_cache=False,output_router_logits=True)
            for l,arr in enumerate(route_arrays(o)):
                assert len(arr)==len(seq)
                for t,ex in zip(seq,arr):
                    route_counts[l,t].update(map(int,ex));global_counts[l].update(map(int,ex))
    layers=len(global_counts)
    def routes(prefix):
        t=prefix[-1]
        return {(l,e) for l in range(layers) for e,_ in (route_counts.get((l,t)) or global_counts[l]).most_common(k)}
    def forward(prefix,paths):
        ids,pos,mask,node=pack(prefix,paths)
        with torch.inference_mode():
            o=m.model(ids,position_ids=pos,attention_mask=mask,use_cache=False,output_router_logits=True)
            # Bypass auxiliary router-training loss: it assumes a 2D mask.
            # Use the same final normalized hidden state and original LM head.
            logits=m.lm_head(o.last_hidden_state)[0].float().cpu().numpy()
        arrays=route_arrays(o);assert all(len(ar)==len(ids[0]) for ar in arrays)
        by_path={path:{(l,int(e)) for l,ar in enumerate(arrays) for e in ar[node[path]]} for path in paths}
        full={(l,int(e)) for l,ar in enumerate(arrays) for e in ar.ravel()}
        return {path:logits[node[path]] for path in paths},by_path,full
    # Independent prefix forwards validate mask, positions, router selection and probabilities.
    for prompt in test:
        prefix=tuple(prompt[:12]);paths=[()]+tree(draft,prefix,8,4,"best")
        bat,routes_b,_=forward(prefix,paths)
        for path in paths:
            with torch.inference_mode():
                o=m(torch.tensor([prefix+path]),use_cache=False,output_router_logits=True)
            ref=o.logits[0,-1].cpu().numpy();rt={(l,int(e)) for l,ar in enumerate(route_arrays(o)) for e in ar[-1]}
            report["prefix_checks"].append(dict(path=list(path),logit_max_abs=float(np.max(abs(bat[path]-ref))),top_p_tv=float(abs(top_p(bat[path])-top_p(ref)).sum()/2),routes_exact=routes_b[path]==rt))
        save()
    assert max(x["logit_max_abs"] for x in report["prefix_checks"])<.001,"packed attention numerical mismatch"
    for pi,prompt in enumerate(test):
        prefix=tuple(prompt[:12])
        for sample_mode in ("greedy","top_p"):
            uniforms=np.random.default_rng(7+pi).random(a.tokens)
            ref=None
            for mode,budget in [("chain",0),("chain",4),("best",8),("cost",8)]:
                seq=prefix;i=0;calls=nodes=full_loads=incremental_loads=0;hits=possible=0;start=time.perf_counter()
                while i<a.tokens:
                    paths=[()]+tree(draft,seq,budget,min(4,a.tokens-i),mode,routes)
                    log,actual,full=forward(seq,paths)
                    calls+=1;nodes+=len(paths);full_loads+=len(full);incremental_loads+=len(set().union(*actual.values()))
                    for path in paths:
                        hits+=len(routes(seq+path)&actual[path]);possible+=len(actual[path])
                    path=()
                    while path in log and i<a.tokens:
                        token=int(np.argmax(log[path])) if sample_mode=="greedy" else pick(top_p(log[path]),uniforms[i])
                        i+=1;seq+=(token,);path+=(token,)
                if budget==0:ref=seq
                row=dict(prompt=pi,sampling=sample_mode,method=mode,budget=budget,exact_seeded_sequence=seq==ref,tokens=a.tokens,calls=calls,nodes=nodes,full_union_loads=full_loads,hypothetical_incremental_union_loads=incremental_loads,route_prediction_recall=hits/possible,seconds=time.perf_counter()-start,output_sha256=hashlib.sha256(np.asarray(seq,dtype="<u4").tobytes()).hexdigest())
                report["rows"].append(row);save();print(row,flush=True)
    assert all(r["exact_seeded_sequence"] for r in report["rows"]),"seeded comparison failed"
if __name__=="__main__":main()
