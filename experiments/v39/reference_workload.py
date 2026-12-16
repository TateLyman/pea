"""PEA-039: offline reference workload generator, no API calls or credentials.
Generates fresh deterministic benign algorithmic and context-retrieval tasks.
A screening suite, not a substitute for full Kimi capability evaluation.
Keep generated holdout prompts and answer keys out of training data.
"""
import argparse,hashlib,json,random
from pathlib import Path

def digest(x):
    return hashlib.sha256(x.encode("utf-8")).hexdigest()

def workload(seed):
    rng=random.Random(seed);rows=[]
    def add(name,task,answer,category):
        rows.append(dict(id=name,category=category,prompt=task,answer=answer,prompt_sha256=digest(task)))
    for i in range(4):
        n=12+i*5;values=[rng.randint(-25,25) for _ in range(n)]
        # maximum nonempty contiguous subsequence with length constrained
        lo,hi=3,5+i
        best=max(sum(values[a:b]) for a in range(n) for b in range(a+lo,min(n,a+hi)+1))
        add(f"algorithm-{i}",f"Given integer sequence {values}, find the largest sum of any contiguous subsequence whose length is from {lo} through {hi}, inclusive. Return only the integer.",str(best),"algorithm")
    for i in range(4):
        a,b,c,d=[rng.randint(2,99) for _ in range(4)]
        x=rng.randint(12,80);y=rng.randint(15,60)
        while a*d==b*c:d+=1
        add(f"algebra-{i}",f"Two integers x and y satisfy {a}x + {b}y = {a*x+b*y} and {c}x + {d}y = {c*x+d*y}. Return only x,y with a comma between them.",f"{x},{y}","algebra")
    for i,n in enumerate([100,1000,4000]):
        keys=[f"REC-{j:05d}" for j in range(n)]
        codes=[f"{rng.getrandbits(64):016x}" for _ in keys]
        target=rng.randrange(n);order=list(range(n));rng.shuffle(order)
        body="\n".join(f"{keys[j]} = {codes[j]}" for j in order)
        add(f"retrieval-{i}",f"Read the following registry. Return only the exact hexadecimal value of {keys[target]}.\n\n{body}",codes[target],"context_retrieval")
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int);p.add_argument("--out",default="output/reference");p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if a.self_test:
        w=workload(39);assert len(w)==11 and w==workload(39) and w!=workload(40)
        assert all(r["prompt_sha256"]==digest(r["prompt"]) for r in w)
        assert all(r["answer"] in r["prompt"] for r in w if r["category"]=="context_retrieval")
        print("offline workload fixtures passed");return
    if a.seed is None:p.error("choose a fresh private holdout seed; never train on the generated evaluation cases")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);w=workload(a.seed)
    (out/"prompts.json").write_text(json.dumps([{k:v for k,v in r.items() if k!="answer"} for r in w],indent=2))
    (out/"answer_key.json").write_text(json.dumps([dict(id=r["id"],answer=r["answer"],prompt_sha256=r["prompt_sha256"]) for r in w],indent=2))
    (out/"capture_template.json").write_text(json.dumps(dict(model="kimi-k3.1-pro",reasoning_effort="max",temperature=1.0,top_p=.95,service_tier=None,region=None,notes="Fill actual service tier/settings; unknown fields remain null. Do not claim hidden states from API output. Do not include API keys. Record truncation and failed responses.",rows=[dict(id=r["id"],prompt_sha256=r["prompt_sha256"],answer=None,elapsed_seconds=None,time_to_first_token_seconds=None,completion_tokens=None,finish_reason=None) for r in w]),indent=2))
    print(f"Created {len(w)} prompts and separate answer key at {out}; no network calls.")
if __name__=="__main__":main()
