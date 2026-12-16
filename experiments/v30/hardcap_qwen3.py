"""PEA-030: physical cgroup limit and stronger compact Qwen3 generation baseline."""
import argparse, ast, hashlib, json, math, os, random, re, resource, time
from pathlib import Path
from fractions import Fraction

def answer(s):
    # Prefer explicit final marker; otherwise last number, disclose heuristic.
    m=re.findall(r"(?i)(?:####|final answer\s*:|answer\s*:)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)",s)
    if not m:m=re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?",s)
    if not m:return None
    try:return Fraction(m[-1].replace(",",""))
    except ValueError:return None

def arithmetic(s):
    # Accept a single expression, no Python evaluation, names, calls or arbitrary code.
    lines=[x.strip() for x in s.splitlines() if x.strip()]
    if len(lines)!=1:return None
    s=lines[0].removeprefix("Expression:").strip()
    if len(s)>200 or not re.fullmatch(r"[0-9.()+*/ \-]+",s):return None
    try:
        tree=ast.parse(s,mode="eval")
        if sum(1 for _ in ast.walk(tree))>80:return None
        def walk(n):
            if isinstance(n,ast.Constant) and type(n.value) in (int,float):
                v=Fraction(str(n.value))
            elif isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
                v=walk(n.operand)
                if isinstance(n.op,ast.USub):v=-v
            elif isinstance(n,ast.BinOp) and type(n.op) in (ast.Add,ast.Sub,ast.Mult,ast.Div):
                a,b=walk(n.left),walk(n.right)
                v={ast.Add:lambda:a+b,ast.Sub:lambda:a-b,ast.Mult:lambda:a*b,ast.Div:lambda:a/b}[type(n.op)]()
            else:raise ValueError("unsupported expression")
            if v.numerator.bit_length()>128 or v.denominator.bit_length()>128:raise ValueError("too large")
            return v
        return walk(tree.body)
    except (ValueError,SyntaxError,ZeroDivisionError,OverflowError,RecursionError):return None

def smoke():
    assert arithmetic("2*(3+4)/7")==2
    assert arithmetic("1/3+1/6")==Fraction(1,2)
    assert arithmetic("1/0") is None and arithmetic("2**1000") is None
    assert arithmetic("__import__('os')") is None and arithmetic("4\n5") is None
    assert answer("First 2. Final answer: 42")==42
    assert answer("#### 1,234")==1234

def main():
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    p.add_argument("--model",choices=["qwen06","qwen17"],default="qwen06")
    p.add_argument("--out",default="output/baseline.json");p.add_argument("--n",type=int,default=16)
    p.add_argument("--cap",type=int,default=2000000000);p.add_argument("--prepare",action="store_true");p.add_argument("--prepared",default="output/prepared.json")
    a=p.parse_args();smoke()
    if a.self_test:print("bounded arithmetic parser fixtures passed");return
    if not 1<=a.n<=24:raise ValueError("bounded screen")
    if a.prepare:
        from huggingface_hub import HfApi,hf_hub_download
        from datasets import load_dataset
        models={"qwen06":("Qwen/Qwen3-0.6B-GGUF","23749fe","Qwen3-0.6B-Q8_0.gguf"),"qwen17":("ggml-org/Qwen3-1.7B-GGUF","daeb8e2","Qwen3-1.7B-Q4_K_M.gguf")}
        repo,rev,file=models[a.model]
        info=HfApi().model_info(repo,revision=rev);rev=info.sha
        path=Path(hf_hub_download(repo,file,revision=rev))
        # Hash weights in bounded chunks, do not materialize in memory.
        h=hashlib.sha256()
        with path.open("rb") as f:
            for b in iter(lambda:f.read(1<<20),b""):h.update(b)
        ds=load_dataset("openai/gsm8k","main",revision="740312add88f781978c0658806c59bc2815b9866",split="test")
        # Fresh deterministic random test screen; use no gold answer at inference.
        excluded=set(random.Random(2807).sample(range(len(ds)),16))
        indices=random.Random(2907).sample([i for i in range(len(ds)) if i not in excluded],24)[:a.n]
        cases=[dict(index=i,question=ds[i]["question"],gold=str(answer(ds[i]["answer"])),sha256=hashlib.sha256(ds[i]["question"].encode()).hexdigest()) for i in indices]
        del ds
        prepared=Path(a.prepared);prepared.parent.mkdir(parents=True,exist_ok=True)
        prepared.write_text(json.dumps(dict(model=repo,revision=rev,file=file,local_path=str(path.resolve()),weight_bytes=path.stat().st_size,weight_sha256=h.hexdigest(),cases=cases)))
        return
    prepared=json.loads(Path(a.prepared).read_text())
    path=Path(prepared.pop("local_path"))
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    cgpath=next(x.split(":",2)[2] for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::"))
    cg=Path("/sys/fs/cgroup")/cgpath.lstrip("/")
    def memory():
        keys=["memory.max","memory.swap.max","memory.current","memory.peak","memory.swap.current","memory.stat","memory.events"]
        return {k:(cg/k).read_text().strip() for k in keys}
    initial=memory()
    print("cgroup initial",json.dumps(initial),flush=True)
    out.write_text(json.dumps(dict(prepared=prepared,initial_cgroup=initial,cgroup_path=cgpath,requested_cap=a.cap),indent=2))
    effective=initial["memory.max"];page=os.sysconf("SC_PAGE_SIZE")
    if effective=="max" or not a.cap-page<=int(effective)<=a.cap or initial["memory.swap.max"]!="0":
        raise RuntimeError("Required hard cgroup memory limit/no swap not enforced: "+repr(initial))
    report=dict(**prepared,rows=[],initial_cgroup=initial,cgroup_path=cgpath,scope="CPU only, process tree cgroup v2 2e9 bytes no swap; no mmap; OS outside cgroup excluded, host page cache may be charged elsewhere. 12 shared PEA-029 heldout questions, Qwen3 raw ChatML no-think vs think, greedy, 512 tokens, context1024. No Kimi comparison.")
    def save():
        report["last_cgroup"]=memory()
        out.write_text(json.dumps(report,indent=2))
    save()
    from llama_cpp import Llama
    t=time.perf_counter()
    llm=Llama(model_path=str(path),n_ctx=1024,n_threads=2,n_threads_batch=2,n_batch=128,n_gpu_layers=0,seed=7,verbose=False,use_mmap=False)
    report["load_seconds"]=time.perf_counter()-t
    report["model_metadata"]={k:v for k,v in llm.metadata.items() if k in ("general.name","general.architecture","tokenizer.chat_template")}
    save()
    for mode in ["no_think","think"]:
        for case in prepared["cases"]:
            inst="Solve the problem. End with Final answer: followed by the number."
            suffix="<think>\n\n</think>\n\n" if mode=="no_think" else "<think>\n"
            prompt="<|im_start|>user\n"+inst+"\n\n"+case["question"]+" /"+mode+"<|im_end|>\n<|im_start|>assistant\n"+suffix
            llm.reset()
            start=time.perf_counter()
            r=llm.create_completion(prompt=prompt,temperature=0,max_tokens=512,seed=7,stop=["<|im_end|>","<|im_start|>"])
            elapsed=time.perf_counter()-start
            raw=r["choices"][0]["text"]; finish=r["choices"][0]["finish_reason"]
            visible=raw.split("</think>",1)[-1] if "</think>" in raw else (raw if mode=="no_think" else "")
            explicit=bool(re.search(r"(?i)(?:####|final answer\s*:|answer\s*:)\s*\$?\s*-?[\d,]+(?:\.\d+)?",visible))
            pred=answer(visible) if explicit and finish!="length" else None
            heuristic=answer(visible)
            m=memory()
            row=dict(mode=mode,index=case["index"],raw=raw,visible=visible,finish_reason=finish,prediction=None if pred is None else str(pred),heuristic=None if heuristic is None else str(heuristic),correct=pred is not None and str(pred)==case["gold"],seconds=elapsed,usage=r.get("usage"),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cgroup_current_bytes=int(m["memory.current"]),cgroup_peak_bytes=int(m["memory.peak"]),swap_current_bytes=int(m["memory.swap.current"]))
            report["rows"].append(row);save();print(row,flush=True)
    report["summary"]={}
    for mode in ["no_think","think"]:
        rows=[r for r in report["rows"] if r["mode"]==mode]
        report["summary"][mode]=dict(n=len(rows),correct=sum(r["correct"] for r in rows),truncated=sum(r["finish_reason"]=="length" for r in rows),seconds=sum(r["seconds"] for r in rows),tokens=sum(r["usage"]["completion_tokens"] for r in rows))
    save()
if __name__=="__main__":main()
