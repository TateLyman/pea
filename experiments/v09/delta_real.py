"""PEA-DELTA real-model verification, dense teacher via accelerate disk offload.
Exact greedy sequences are tested, not assumed. Logical offloaded weight requests
are measured; OS cache, physical SSD I/O, and inference-only peak RSS are not.
"""
import argparse,collections,hashlib,json,os,resource,tempfile,time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
import numpy as np
import torch
from accelerate import disk_offload
from accelerate.utils.offload import OffloadedWeightsLoader
from transformers import AutoModelForCausalLM,AutoTokenizer
from datasets import load_dataset
from huggingface_hub import HfApi

MODEL="roneneldan/TinyStories-8M"
REV="8612e3b15c66ffa94eaa6ee0de5c96edd2d630af"
DATA="roneneldan/TinyStories"

class Draft:
    def __init__(self,seqs):
        tables=[collections.defaultdict(collections.Counter) for _ in range(4)]
        freq=collections.Counter()
        for seq in seqs:
            for i,t in enumerate(seq):
                freq[t]+=1
                for k in range(1,min(4,i)+1):
                    tables[k-1][tuple(seq[i-k:i])][t]+=1
        self.tables=[{k:min(c,key=lambda x:(-c[x],x)) for k,c in t.items()} for t in tables]
        self.default=min(freq,key=lambda x:(-freq[x],x))
    def next(self,prefix):
        # Use exact repeated context from the current sequence before the fixed table.
        for k in range(min(4,len(prefix)),0,-1):
            key=tuple(prefix[-k:])
            for i in range(len(prefix)-k-1,-1,-1):
                if tuple(prefix[i:i+k])==key:return prefix[i+k]
            t=self.tables[k-1].get(key)
            if t is not None:return t
        return self.default
    def pack(self,path):
        np.savez(path,default=np.array([self.default],dtype=np.uint32),
            **{f"n{k}":np.array([(*a,b) for a,b in sorted(t.items())],dtype=np.uint32).reshape(-1,k+1)
            for k,t in enumerate(self.tables,1)})
        with np.load(path) as z:
            other=object.__new__(Draft)
            other.default=int(z["default"][0])
            other.tables=[{tuple(int(x) for x in row[:-1]):int(row[-1]) for row in z[f"n{k}"]} for k in range(1,5)]
        assert self.default==other.default and self.tables==other.tables
        return other,Path(path).stat().st_size

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default="output/v09_real.json")
    p.add_argument("--tokens",type=int,default=24);p.add_argument("--prompts",type=int,default=4)
    p.add_argument("--draft-train-n",type=int,default=512);a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(7)
    dsrev=HfApi().dataset_info(DATA).sha
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    m=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV).float().eval()
    m.config.use_cache=False
    train=[];train_hash=[]
    for row in load_dataset(DATA,revision=dsrev,split="train",streaming=True).skip(1024).take(a.draft_train_n):
        train.append(tok(row["text"],truncation=True,max_length=128).input_ids)
        train_hash.append(hashlib.sha256(row["text"].encode()).hexdigest())
    prompts=[];prompt_hash=[]
    for row in load_dataset(DATA,revision=dsrev,split="validation",streaming=True).skip(1024):
        h=hashlib.sha256(row["text"].encode()).hexdigest()
        if h in train_hash or h in prompt_hash:continue
        ids=tok(row["text"],truncation=True,max_length=12).input_ids
        if len(ids)!=12:continue
        prompts.append(ids);prompt_hash.append(h)
        if len(prompts)==a.prompts:break
    assert len(prompts)==a.prompts
    d=Draft(train);del train
    report=dict(model=MODEL,model_revision=REV,dataset=DATA,dataset_revision=dsrev,config=vars(a),
        train_hashes=train_hash,prompt_hashes=prompt_hash,rows=[],
        scope="Dense TinyStories teacher; exact greedy sequence comparison; logical offload requests not physical I/O; peak RSS includes setup; no Kimi MoE")
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    def save():out.write_text(json.dumps(report,indent=2))
    counter={"bytes":0,"loads":0,"calls":0}
    original=OffloadedWeightsLoader.__getitem__
    def read(self,key):
        x=original(self,key)
        if key not in self.state_dict:
            counter["bytes"]+=x.numel()*x.element_size();counter["loads"]+=1
        return x
    OffloadedWeightsLoader.__getitem__=read
    def pred(seq,last=1):
        counter["calls"]+=1
        with torch.inference_mode():
            y=m(torch.tensor([seq]),use_cache=False).logits[0,-last:]
        return y.argmax(-1).tolist()
    def baseline(prompt):
        seq=list(prompt)
        for _ in range(a.tokens):seq.append(pred(seq)[0])
        return seq
    with tempfile.TemporaryDirectory() as tmp:
        d,size=d.pack(Path(tmp)/"draft.npz");report["draft_npz_bytes"]=size
        refs=[baseline(q) for q in prompts]
        m=disk_offload(m,offload_dir=str(Path(tmp)/"weights"),execution_device=torch.device("cpu"))
        report["teacher_disk_bytes"]=sum(p.stat().st_size for p in (Path(tmp)/"weights").rglob("*") if p.is_file())
        save()
        for i,q in enumerate(prompts):
            for block in (0,1,2,4,8):
                counter.update(bytes=0,loads=0,calls=0)
                t=time.perf_counter();accepted=proposed=0
                if not block:seq=baseline(q)
                else:
                    seq=list(q);end=len(q)+a.tokens
                    while len(seq)<end:
                        n=min(block,end-len(seq));draft=list(seq)
                        for _ in range(n):draft.append(d.next(draft))
                        target=pred(draft,n+1);start=len(seq);k=0
                        while k<n and draft[start+k]==target[k]:k+=1
                        seq.extend(draft[start:start+k]);accepted+=k;proposed+=n
                        if len(seq)<end:seq.append(target[k])
                row=dict(prompt=i,block=block,exact=seq==refs[i],tokens=a.tokens,accepted=accepted,proposed=proposed,
                    seconds=time.perf_counter()-t,logical_bytes=counter["bytes"],weight_loads=counter["loads"],teacher_calls=counter["calls"],
                    output_sha256=hashlib.sha256(np.asarray(seq,dtype="<u4").tobytes()).hexdigest())
                report["rows"].append(row);save();print(row,flush=True)
        report["peak_process_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        save()
        assert all(r["exact"] for r in report["rows"]),"greedy mismatch"
        assert all(r["logical_bytes"]>0 for r in report["rows"]),"offload instrumentation did not capture loads"
if __name__=="__main__":main()
