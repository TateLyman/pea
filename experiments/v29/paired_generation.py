"""PEA-029: paired generation-budget and grammar-constrained decoding ablations.
Local llama.cpp CPU inference only; no remote inference, no execution of model code.
Measure small held-out GSM8K generation screen, not universal capability or Kimi parity.
"""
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
    p.add_argument("--model",choices=["qwen","smol"],default="qwen")
    p.add_argument("--out",default="output/baseline.json");p.add_argument("--n",type=int,default=16)
    p.add_argument("--cap",type=int,default=2000000000);p.add_argument("--prepare",action="store_true");p.add_argument("--prepared",default="output/prepared.json")
    a=p.parse_args();smoke()
    if a.self_test:print("bounded arithmetic parser fixtures passed");return
    if not 1<=a.n<=32:raise ValueError("bounded screen")
    if a.prepare:
        from huggingface_hub import HfApi,hf_hub_download
        from datasets import load_dataset
        models={"qwen":("Qwen/Qwen2.5-0.5B-Instruct-GGUF","9217f5d","qwen2.5-0.5b-instruct-q4_k_m.gguf"),"smol":("HuggingFaceTB/SmolLM2-360M-Instruct-GGUF","593b5a2","smollm2-360m-instruct-q8_0.gguf")}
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
        indices=random.Random(2907).sample([i for i in range(len(ds)) if i not in excluded],a.n)
        cases=[dict(index=i,question=ds[i]["question"],gold=str(answer(ds[i]["answer"])),sha256=hashlib.sha256(ds[i]["question"].encode()).hexdigest()) for i in indices]
        del ds
        prepared=Path(a.prepared);prepared.parent.mkdir(parents=True,exist_ok=True)
        prepared.write_text(json.dumps(dict(model=repo,revision=rev,file=file,local_path=str(path.resolve()),weight_bytes=path.stat().st_size,weight_sha256=h.hexdigest(),cases=cases)))
        return
    # Fresh inference process: no dataset loader or network client.
    prepared=json.loads(Path(a.prepared).read_text());path=Path(prepared.pop("local_path"))
    cases=prepared["cases"]
    from llama_cpp import Llama, LlamaGrammar
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(**prepared,rows=[],address_space_cap_bytes=a.cap,scope="Small held-out free-generation math screen; no Kimi or full capability parity. RLIMIT_AS applied in fresh inference process after llama_cpp import, before model load; not cgroup physical memory. Preparation performed in separate process. Two CPU threads, context1024, paired 128/512 token budgets and grammar/no-grammar expression decoding; fresh test indices excluding v28. GGUF precision differs by model; comparison not controlled for training or quantization.")
    def save():out.write_text(json.dumps(report,indent=2))
    save()
    resource.setrlimit(resource.RLIMIT_AS,(a.cap,a.cap))
    st=time.perf_counter()
    llm=Llama(model_path=str(path),n_ctx=1024,n_threads=2,n_threads_batch=2,n_batch=128,n_gpu_layers=0,seed=7,verbose=False,use_mmap=True)
    report["load_seconds"]=time.perf_counter()-st;report["chat_template"]=llm.metadata.get("tokenizer.chat_template");save()
    reasoning="Solve step by step. End with Final answer: followed by the number."
    expression="Translate the problem into ONE arithmetic expression containing only numbers, +, -, *, / and parentheses. Output only the expression, no prose, no equals sign."
    instructions={"reason128":(reasoning,128,False),"reason512":(reasoning,512,False),"execute_free":(expression,128,False),"execute_grammar":(expression,128,True)}
    grammar_text = r'''root ::= ws expr ws
expr ::= term (ws ("+" | "-") ws term)*
term ::= atom (ws ("*" | "/") ws atom)*
atom ::= ("+" | "-")? (number | "(" ws expr ws ")")
number ::= [0-9]+ ("." [0-9]+)?
ws ::= [ ]*
'''
    # Fail before evaluation if the grammar is rejected by llama.cpp.
    LlamaGrammar.from_string(grammar_text, verbose=False)
    for method,(inst,budget,constrained) in instructions.items():
        for case in cases:
            llm.reset()
            prompt=inst+"\n\n"+case["question"]
            t=time.perf_counter()
            kwargs={"grammar":LlamaGrammar.from_string(grammar_text,verbose=False)} if constrained else {}
            r=llm.create_chat_completion(messages=[{"role":"user","content":prompt}],temperature=0,max_tokens=budget,seed=7,**kwargs)
            sec=time.perf_counter()-t
            raw=r["choices"][0]["message"]["content"] or ""
            finish=r["choices"][0].get("finish_reason")
            explicit=bool(re.search(r"(?i)(?:####|final answer\s*:|answer\s*:)\s*\$?\s*-?[\d,]+(?:\.\d+)?",raw))
            parsed_expression=arithmetic(raw) if method.startswith("execute") else None
            pred=(parsed_expression if finish!="length" else None) if method.startswith("execute") else (answer(raw) if explicit and finish!="length" else None)
            heuristic=answer(raw) if method.startswith("reason") else None
            usage=r.get("usage",{})
            row=dict(method=method,index=case["index"],budget=budget,constrained=constrained,explicit_final=explicit,expression_parse=None if parsed_expression is None else str(parsed_expression),heuristic_prediction=None if heuristic is None else str(heuristic),raw=raw,prediction=None if pred is None else str(pred),correct=pred is not None and str(pred)==case["gold"],seconds=sec,prompt_tokens=usage.get("prompt_tokens"),completion_tokens=usage.get("completion_tokens"),finish_reason=r["choices"][0].get("finish_reason"),peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            report["rows"].append(row);save();print(row,flush=True)
    report["summary"]={}
    for method in instructions:
        rr=[r for r in report["rows"] if r["method"]==method]
        report["summary"][method]=dict(n=len(rr),correct=sum(r["correct"] for r in rr),parsed=sum(r["prediction"] is not None for r in rr),total_seconds=sum(r["seconds"] for r in rr),completion_tokens=sum(r["completion_tokens"] or 0 for r in rr),truncated=sum(r["finish_reason"]=="length" for r in rr))
    save()
if __name__=="__main__":main()
