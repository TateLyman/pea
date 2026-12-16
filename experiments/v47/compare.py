"""PEA-047 compare identical single-turn reference workloads, not universal parity."""
import argparse,json,statistics,re
from pathlib import Path
from fractions import Fraction
def norm(s):
    s=s.strip().replace("**","")
    if re.fullmatch(r"[0-9a-f]{16}",s):return s.lower()
    m=re.fullmatch(r"\\boxed\{\s*(.*?)\s*\}",s)
    if m:s=m.group(1)
    s=re.sub(r"(?i)^final answer:\s*","",s).strip()
    if re.fullmatch(r"[+-]?\d+\s*,\s*[+-]?\d+",s):return ",".join(x.strip() for x in s.split(","))
    try:return str(Fraction(s))
    except (ValueError,ZeroDivisionError):return None
def analyze(a,b,key):
    keys={r["id"]:r for r in key}
    assert len(keys)==len(key)
    x={r["id"]:r for r in a["rows"]};y={r["id"]:r for r in b["rows"]}
    assert len(x)==len(a["rows"]) and len(y)==len(b["rows"])
    assert set(x)==set(y) and set(x)<=set(keys) and x
    for field in ["reasoning_effort","temperature","top_p","max_completion_tokens_per_call"]:
        assert a["plan"][field]==b["plan"][field],field
    rows=[]
    for i,r in x.items():
        q=y[i];k=keys[i]
        assert r["prompt_sha256"]==q["prompt_sha256"]==k["prompt_sha256"]
        def metrics(z):
            ok=z.get("complete") is True and z.get("finish_reason")=="stop"
            ans=norm(z.get("answer",""))
            gold=norm(k["answer"])
            return dict(completed=ok,correct=ok and ans is not None and ans==gold,
                elapsed=z.get("elapsed_seconds"),first_generated=z.get("first_generated_seconds"),
                first_visible=z.get("first_visible_seconds"),usage=z.get("usage"),
                response_model=z.get("response_model"))
        rows.append(dict(id=i,a=metrics(r),b=metrics(q)))
    def summ(side):
        m=[r[side] for r in rows]
        return dict(n=len(m),complete=sum(z["completed"] for z in m),correct=sum(z["correct"] for z in m),
            median_completed_elapsed=statistics.median([z["elapsed"] for z in m if z["completed"] and z["elapsed"] is not None]) if any(z["completed"] and z["elapsed"] is not None for z in m) else None)
    return dict(scope="Matched prompt hashes and declared sampling settings; single-turn exact-answer screen, client latency, no proof of full parity or subscription-plan equivalence.",a_plan=a["plan"],b_plan=b["plan"],a_summary=summ("a"),b_summary=summ("b"),rows=rows)
def fixture():
    plan=dict(reasoning_effort="max",temperature=1.,top_p=.95,max_completion_tokens_per_call=100)
    k=[dict(id="x",prompt_sha256="hash",answer="42")]
    row=dict(id="x",prompt_sha256="hash",answer="42",complete=True,finish_reason="stop",elapsed_seconds=2)
    a=dict(plan=plan,rows=[row]);b=dict(plan=plan,rows=[dict(row,finish_reason="length")])
    r=analyze(a,b,k);assert r["a_summary"]["correct"]==1 and r["b_summary"]["correct"]==0
    print("Offline comparison fixture passed.")
def main():
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--a",type=Path);p.add_argument("--b",type=Path);p.add_argument("--key",type=Path);p.add_argument("--out",type=Path)
    a=p.parse_args();fixture()
    if a.self_test:return
    if not all([a.a,a.b,a.key,a.out]):p.error("provide --a --b --key --out")
    r=analyze(*(json.loads(p.read_text()) for p in (a.a,a.b,a.key)))
    if a.out.exists():p.error("refusing overwrite")
    a.out.write_text(json.dumps(r,indent=2));print(json.dumps({k:r[k] for k in ["a_summary","b_summary"]},indent=2))
if __name__=="__main__":main()
