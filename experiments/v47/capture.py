"""PEA-047: explicitly authorized Kimi reference capture.
Default is dry-run; no network or credentials needed. Single-turn visible outputs only.
No inference secrets, hidden activations or private reasoning content persisted.
"""
import argparse,hashlib,json,os,sys,time,urllib.request,urllib.parse
from pathlib import Path

def digest(s):return hashlib.sha256(s.encode("utf-8")).hexdigest()
def load(path):
    rows=json.loads(path.read_text())
    assert isinstance(rows,list) and rows
    assert len({r["id"] for r in rows})==len(rows)
    for r in rows:assert digest(r["prompt"])==r["prompt_sha256"]
    return rows
def payload(row,model,limit):
    return dict(model=model,messages=[dict(role="user",content=row["prompt"])],reasoning_effort="max",temperature=1.0,top_p=.95,max_tokens=limit,stream=True,stream_options={"include_usage":True})
def events(lines,clock,start):
    result=dict(answer="",first_generated_seconds=None,first_visible_seconds=None,usage=None,finish_reason=None,response_model=None,response_id=None,complete=False)
    for raw in lines:
        line=raw.decode("utf-8").strip() if isinstance(raw,bytes) else raw.strip()
        if not line.startswith("data:"):continue
        data=line[5:].strip()
        if data=="[DONE]":result["complete"]=True;break
        d=json.loads(data)
        if "error" in d:raise RuntimeError("Provider returned stream error")
        result["response_model"]=d.get("model") or result["response_model"]
        result["response_id"]=d.get("id") or result["response_id"]
        if d.get("usage") is not None:result["usage"]=d["usage"]
        for c in d.get("choices",[]):
            if c.get("index",0)!=0:continue
            delta=c.get("delta",{});visible=delta.get("content") or ""
            # Detect first generation event but never retain reasoning text.
            if (visible or delta.get("reasoning_content")) and result["first_generated_seconds"] is None:result["first_generated_seconds"]=clock()-start
            if visible:
                if result["first_visible_seconds"] is None:result["first_visible_seconds"]=clock()-start
                result["answer"]+=visible
            if c.get("finish_reason") is not None:result["finish_reason"]=c["finish_reason"]
    result["elapsed_seconds"]=clock()-start
    return result
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):return None

def request(url,body,key):
    r=urllib.request.Request(url,data=json.dumps(body).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+key,"Accept":"text/event-stream"},method="POST")
    start=time.perf_counter()
    with urllib.request.build_opener(NoRedirect()).open(r,timeout=300) as response:
        if "text/event-stream" not in response.headers.get("Content-Type",""):raise RuntimeError("Unexpected stream content type")
        return events(response,time.perf_counter,start)
def fixture():
    lines=['data: {"model":"test","choices":[{"delta":{"reasoning_content":"discard me"}}]}','data: {"choices":[{"delta":{"content":"42"}}]}','data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":3}}','data: [DONE]']
    r=events(lines,lambda:2.,0.)
    assert r["answer"]=="42" and r["complete"] and r["finish_reason"]=="stop" and r["usage"]["completion_tokens"]==3
    assert "discard me" not in json.dumps(r)
    assert not events(lines[:-1],lambda:2.,0.)["complete"]
    print("Offline streaming fixtures passed.")
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true");p.add_argument("--prompts",type=Path)
    p.add_argument("--model",choices=["kimi-k3.1-pro","kimi-k3.1-pro-highspeed"],default="kimi-k3.1-pro");p.add_argument("--endpoint",default="https://api.moonshot.ai/v1/chat/completions")
    p.add_argument("--max-calls",type=int,default=3);p.add_argument("--max-tokens",type=int,default=4096)
    p.add_argument("--out",type=Path,default=Path("reference_capture.json"))
    p.add_argument("--execute",action="store_true");p.add_argument("--accept-paid-api",action="store_true")
    p.add_argument("--tier",default="unverified");p.add_argument("--region",default="unverified")
    a=p.parse_args();fixture()
    if a.self_test:return
    if a.prompts is None:p.error("--prompts required")
    if not 1<=a.max_calls<=100 or not 1<=a.max_tokens<=32768:p.error("bounded capture only")
    rows=load(a.prompts)[:a.max_calls]
    u=urllib.parse.urlsplit(a.endpoint)
    if u.scheme!="https" or u.hostname not in {"api.moonshot.ai","api.kimi.ai"} or u.username or u.password or u.query or u.fragment or u.port not in (None,443) or u.path!="/v1/chat/completions":p.error("Use an official HTTPS endpoint")
    plan=dict(model=a.model,endpoint=a.endpoint,tier=a.tier,region=a.region,reasoning_effort="max",temperature=1.,top_p=.95,max_calls=len(rows),max_completion_tokens_per_call=a.max_tokens,max_completion_tokens_total=len(rows)*a.max_tokens,prompt_bytes=sum(len(r["prompt"].encode()) for r in rows),calls=[dict(id=r["id"],prompt_sha256=r["prompt_sha256"]) for r in rows])
    print(json.dumps(plan,indent=2))
    if not a.execute:
        print("Dry run: zero API calls. Input charges are additional; completion cap is not a dollar cap.");return
    if not a.accept_paid_api:p.error("--execute requires --accept-paid-api; provider billing applies")
    key=os.environ.get("MOONSHOT_API_KEY")
    if not key:p.error("Set MOONSHOT_API_KEY in your own environment; never paste it into chat or commit it")
    if a.out.exists():p.error("Refusing to overwrite existing capture")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(plan=plan,scope="Single-turn official API visible answers, client-side wall timing, no native logits/hidden states, API tier self-reported unless independently verified. No proof of highest subscription plan speed. Reasoning events timed but reasoning text discarded. No retry.",rows=[])
    def save():
        tmp=a.out.with_suffix(a.out.suffix+".tmp");tmp.write_text(json.dumps(report,indent=2));tmp.replace(a.out)
    save()
    for row in rows:
        try:
            r=request(a.endpoint,payload(row,a.model,a.max_tokens),key)
            report["rows"].append(dict(id=row["id"],prompt_sha256=row["prompt_sha256"],**r));save()
            print(row["id"],"complete",r["complete"],"finish",r["finish_reason"],"seconds",r["elapsed_seconds"])
            if not r["complete"]:break
        except Exception as e:
            report["rows"].append(dict(id=row["id"],prompt_sha256=row["prompt_sha256"],error_type=type(e).__name__,http_status=getattr(e,"code",None)));save()
            print("Stopped after error; no automatic retry.",file=sys.stderr);return 1
    return 0
if __name__=="__main__":sys.exit(main())
