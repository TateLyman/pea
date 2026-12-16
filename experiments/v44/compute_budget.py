"""PEA-044: fixed generation-budget reasoning vs self-consistency under 2GB.
Actual pretrained compact model, fresh GSM8K questions. Not Kimi equivalence.
"""
import argparse,hashlib,json,os,random,re,time
from collections import Counter
from fractions import Fraction
from pathlib import Path
def parse(raw,finish,think):
    if finish=="length":return None
    if think and "</think>" not in raw:return None
    visible=raw.split("</think>",1)[-1]
    matches=re.findall(r"(?im)^\s*(?:final answer|answer|####)\s*:?\s*\$?\s*(-?[\d,]+(?:\.\d+)?(?:/\d+)?)\s*\.?\s*$",visible)
    if not matches:
        m=re.fullmatch(r"\s*\$?(-?[\d,]+(?:\.\d+)?(?:/\d+)?)\s*\.?\s*",visible)
        matches=[m.group(1)] if m else []
    try:return str(Fraction(matches[-1].replace(",",""))) if matches else None
    except (ValueError,ZeroDivisionError):return None
def vote(xs):
    c=Counter(x for x in xs if x is not None)
    if not c:return None
    a=c.most_common()
    return a[0][0] if len(a)==1 or a[0][1]>a[1][1] else None
def fixture():
    assert parse("Final answer: 42","stop",False)=="42"
    assert parse("Final answer: 42","length",False) is None
    assert parse("Final answer: 42","stop",True) is None
    assert parse("stuff</think>\nFinal answer: 1,234","stop",True)=="1234"
    assert vote(["1","2",None]) is None and vote(["2","2","1",None])=="2"
def prepare(path):
    from huggingface_hub import HfApi,hf_hub_download
    from datasets import load_dataset
    repo="ggml-org/Qwen3-1.7B-GGUF";rev=HfApi().model_info(repo,revision="daeb8e2").sha
    file="Qwen3-1.7B-Q4_K_M.gguf";p=Path(hf_hub_download(repo,file,revision=rev))
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8*1024**2),b""):h.update(b)
    ds=load_dataset("openai/gsm8k","main",revision="740312add88f781978c0658806c59bc2815b9866",split="test")
    old=set(random.Random(2807).sample(range(len(ds)),16))
    old.update(random.Random(2907).sample([i for i in range(len(ds)) if i not in old],24))
    ids=random.Random(4407).sample([i for i in range(len(ds)) if i not in old],12)
    cases=[]
    for i in ids:
        q=ds[i]["question"];gold=str(Fraction(ds[i]["answer"].rsplit("####",1)[-1].strip().replace(",","")))
        cases.append(dict(index=i,question=q,gold=gold,sha256=hashlib.sha256(q.encode()).hexdigest()))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(model=repo,revision=rev,file=file,local_path=str(p.resolve()),weight_bytes=p.stat().st_size,weight_sha256=h.hexdigest(),cases=cases),indent=2))
def main(prepared,out):
    p=json.loads(prepared.read_text());model=p.pop("local_path")
    cg=Path("/sys/fs/cgroup")/next(l.split(":",2)[2] for l in Path("/proc/self/cgroup").read_text().splitlines() if l.startswith("0::")).lstrip("/")
    def memory():return {k:(cg/k).read_text().strip() for k in ["memory.max","memory.swap.max","memory.current","memory.peak","memory.swap.current","memory.events"]}
    initial=memory()
    assert initial["memory.max"]!="max" and 1999995904<=int(initial["memory.max"])<=2000000000 and initial["memory.swap.max"]=="0",initial
    report=dict(**p,initial_cgroup=initial,rows=[],scope="Pinned Qwen3-1.7B Q4_K_M, CPU2 threads, no mmap, isolated hard 2e9 cap/no swap, 2048 context. Fresh 12 GSM8K questions excluding v28/v29/v30. Each method maximum 768 completion tokens/question: greedy no-think 1x768, greedy think 1x768, no-think self-consistency 4x192 temperature .7 top_p .95. Strict completed answer parser, tie abstention, oracle pass@4 diagnostic not deployable. Same token budget ceiling, not same actual compute/time. No teacher or gold used in generation or vote. Not Kimi, no universal capability claim.")
    def save():
        report["last_cgroup"]=memory();out.write_text(json.dumps(report,indent=2))
    out.parent.mkdir(parents=True,exist_ok=True);save()
    from llama_cpp import Llama
    t=time.perf_counter()
    llm=Llama(model_path=model,n_ctx=2048,n_threads=2,n_threads_batch=2,n_batch=128,n_gpu_layers=0,seed=4407,verbose=False,use_mmap=False)
    report["load_seconds"]=time.perf_counter()-t;save()
    rng=random.Random(4417)
    for case in p["cases"]:
        modes=["direct","think","vote4"];rng.shuffle(modes)
        for method in modes:
            think=method=="think";suffix="<think>\n" if think else "<think>\n\n</think>\n\n"
            prompt="<|im_start|>user\nSolve the problem. End with a separate line Final answer: followed by the number.\n\n"+case["question"]+(" /think" if think else " /no_think")+"<|im_end|>\n<|im_start|>assistant\n"+suffix
            trials=[]
            for k in range(4 if method=="vote4" else 1):
                llm.reset();seed=440700+case["index"]*4+k;t=time.perf_counter()
                r=llm.create_completion(prompt=prompt,temperature=.7 if method=="vote4" else 0,top_p=.95,max_tokens=192 if method=="vote4" else 768,seed=seed,stop=["<|im_end|>","<|im_start|>"])
                sec=time.perf_counter()-t;raw=r["choices"][0]["text"];finish=r["choices"][0]["finish_reason"]
                pred=parse(raw,finish,think)
                trials.append(dict(raw=raw,finish=finish,prediction=pred,seconds=sec,usage=r["usage"],seed=seed))
            preds=[x["prediction"] for x in trials];pred=vote(preds)
            row=dict(index=case["index"],method=method,prediction=pred,correct=pred==case["gold"],oracle_any_correct=case["gold"] in preds,parsed=sum(x is not None for x in preds),trials=trials,seconds=sum(x["seconds"] for x in trials),tokens=sum(x["usage"]["completion_tokens"] for x in trials),truncated=sum(x["finish"]=="length" for x in trials),memory=memory())
            report["rows"].append(row);save()
            print(json.dumps({k:v for k,v in row.items() if k not in ["trials","memory"]}),flush=True)
    report["summary"]={}
    for m in ["direct","think","vote4"]:
        a=[r for r in report["rows"] if r["method"]==m]
        report["summary"][m]=dict(n=len(a),correct=sum(r["correct"] for r in a),oracle_any_correct=sum(r["oracle_any_correct"] for r in a),parsed=sum(r["parsed"] for r in a),truncated=sum(r["truncated"] for r in a),tokens=sum(r["tokens"] for r in a),seconds=sum(r["seconds"] for r in a))
    save();print(json.dumps(report["summary"]),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--self-test",action="store_true");a.add_argument("--prepare",action="store_true");a.add_argument("--prepared",default="output/prepared.json");a.add_argument("--out",default="output/compute.json");a=a.parse_args()
    fixture()
    if a.self_test:print("parser and vote fixtures passed")
    elif a.prepare:prepare(Path(a.prepared))
    else:main(Path(a.prepared),Path(a.out))
