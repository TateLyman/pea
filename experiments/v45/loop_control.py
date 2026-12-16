"""PEA-045: cache-controlled benchmark a real pretrained looped model under a hard cgroup cap.
Server is loopback only; no paid API or remote inference.
"""
import argparse,hashlib,json,os,re,socket,subprocess,sys,time,urllib.request,urllib.error
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v39"))
from reference_workload import workload
def req(url,data=None,timeout=20):
    r=urllib.request.Request(url,data=None if data is None else json.dumps(data).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(r,timeout=timeout) as v:return json.load(v)
def score(answer,raw):
    text=raw.strip()
    # Formatting-aware answer extraction; no arbitrary last-number heuristic.
    boxes=re.findall(r"\\boxed\{\s*([+-]?\d+(?:\s*,\s*[+-]?\d+)?)\s*\}",text)
    if boxes:return boxes[-1].replace(" ","")==answer,"boxed_explicit"
    text=re.sub(r"[*$]","",text)
    if text==answer:return True,"exact"
    # Accept final explicitly identified answer, not an arbitrary number from thinking.
    m=re.search(r"(?im)^\s*(?:final answer|answer)\s*:\s*([+-]?\d+(?:\s*,\s*[+-]?\d+)?)\s*\.?\s*$",text)
    if m and m.group(1).replace(" ","")==answer:return True,"marker"
    if re.fullmatch(r"\\boxed\{[+-]?\d+(?:\s*,\s*[+-]?\d+)?\}",text) and text[7:-1].replace(" ","")==answer:return True,"boxed"
    return False,"unmatched"
def main():
    p=argparse.ArgumentParser();p.add_argument("--server",required=True);p.add_argument("--model",required=True);p.add_argument("--loops",type=int,required=True);p.add_argument("--out",required=True);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    cg=Path("/sys/fs/cgroup")/next(x.split(":",2)[2] for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::")).lstrip("/")
    def memory():return {k:(cg/k).read_text().strip() for k in ["memory.max","memory.swap.max","memory.current","memory.peak","memory.swap.current","memory.events"]}
    initial=memory()
    report=dict(loops=a.loops,initial_cgroup=initial,rows=[],scope="Ouro fixed loop counts, prompt cache and context checkpoints disabled, dynamically selected distinct loopback port, four fresh algorithm/algebra cases, context 1024, max768 completion, format-aware strict completed scoring. No mmap, cap includes server and evaluator, OS/externally charged cache excluded. Not Kimi or full capabilities; no adaptive early exit.")
    def save():
        report["last_cgroup"]=memory();(out/"report.json").write_text(json.dumps(report,indent=2))
    save()
    assert initial["memory.max"]!="max" and 1_999_995_904<=int(initial["memory.max"])<=2_000_000_000 and initial["memory.swap.max"]=="0",initial
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
    cmd=[a.server,"-m",a.model,"--host","127.0.0.1","--port",str(port),"--ctx-size","1024","--parallel","1","--threads","2","--threads-batch","2","--n-gpu-layers","0","--load-mode","none","--cache-ram","0","--ctx-checkpoints","0","--no-cache-prompt","--no-cache-idle-slots","--override-kv",f"ouro.num_loops=int:{a.loops}"]
    report["command"]=cmd;save()
    with (out/"server.log").open("wb") as f:
        st=time.perf_counter();srv=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
        try:
            base=f"http://127.0.0.1:{port}"
            for _ in range(240):
                if srv.poll() is not None:
                    print((out/"server.log").read_text(errors="replace")[-12000:],flush=True)
                    raise RuntimeError(f"server exited {srv.returncode}")
                try:
                    if req(base+"/health",timeout=2).get("status")=="ok":break
                except (OSError,ValueError):pass
                time.sleep(.5)
            else:raise TimeoutError("server not ready")
            report["load_seconds"]=time.perf_counter()-st;save()
            for case in [workload(4507)[i] for i in [0,1,4,5]]:
                prompt=case["prompt"].replace("Return only the integer.","Return the integer as your final answer.").replace("Return only x,y with a comma between them.","Return x,y with a comma between them as your final answer.")
                prompt+=" End with a line 'Final answer: ' followed by the requested value."
                data=dict(model="local",messages=[{"role":"user","content":prompt}],temperature=0,max_tokens=768,stream=False,seed=4507)
                start=time.perf_counter()
                r=req(base+"/v1/chat/completions",data,timeout=600)
                elapsed=time.perf_counter()-start
                choice=r["choices"][0];msg=choice["message"];raw=msg.get("content") or ""
                correct,method=score(case["answer"],raw)
                row=dict(id=case["id"],prompt=prompt,answer=case["answer"],response=r,correct=correct and choice.get("finish_reason")!="length",parsed_correct=correct,score_method=method,seconds=elapsed,finish_reason=choice.get("finish_reason"),memory=memory())
                report["rows"].append(row);save()
                print(json.dumps(dict(id=case["id"],correct=row["correct"],finish=row["finish_reason"],seconds=elapsed,usage=r.get("usage"),peak=row["memory"]["memory.peak"])),flush=True)
            report["summary"]=dict(n=len(report["rows"]),correct=sum(r["correct"] for r in report["rows"]),seconds=sum(r["seconds"] for r in report["rows"]),completion_tokens=sum(r["response"].get("usage",{}).get("completion_tokens",0) for r in report["rows"]))
            save();print(json.dumps(report["summary"]),flush=True)
        finally:
            srv.terminate()
            try:srv.wait(timeout=15)
            except subprocess.TimeoutExpired:srv.kill();srv.wait()
            save()
if __name__=="__main__":main()
