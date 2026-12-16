"""PEA-046: audit archived compact model answers, not new inference.
Preserve original scores and use only explicit completed answer markers.
"""
import ast,json,re,zipfile
from fractions import Fraction
from pathlib import Path
def normalize(s):
    try:return str(Fraction(s.replace(",","").strip()))
    except (ValueError,ZeroDivisionError):return None
def parse(raw,finish,think=False):
    if finish=="length" or (think and "</think>" not in raw):return None
    s=raw.split("</think>")[-1]
    boxes=re.findall(r"\\boxed\{\s*(-?[\d,]+(?:\.\d+)?(?:/\d+)?)\s*\}",s)
    if boxes:return normalize(boxes[-1])
    s=re.sub(r"[*$]","",s)
    # Accept explicitly identified number even when followed by a unit.
    m=re.findall(r"(?im)^\s*(?:#{1,6}\s*)?(?:final answer|answer|####)\s*:?\s*(-?[\d,]+(?:\.\d+)?(?:/\d+)?)(?![\d.,/])(?:\s+[a-zA-Z][a-zA-Z ]*)?\.?\s*$",s)
    if m:return normalize(m[-1])
    m=re.fullmatch(r"\s*(-?[\d,]+(?:\.\d+)?(?:/\d+)?)\s*\.?\s*",s)
    return normalize(m.group(1)) if m else None
def fixture():
    assert parse("### Final answer:\n$$\n\\boxed{45}\n$$","stop")=="45"
    assert parse("**Final answer:** 22.5 pounds.","stop")=="45/2"
    assert parse("**Final answer:** 22.5 pounds.","length") is None
    assert parse("calculation 42","stop") is None
    assert parse("Final answer: 42","stop",True) is None
def main():
    fixture()
    report={"scope":"Post hoc uniform format audit of previously archived outputs. No new inference, no arbitrary last-number parsing. Truncated responses remain incorrect. Keep original expression-execution scores. No gold used for extraction. Not preregistered or independent; do not generalize to Kimi.","archives":[]}
    for v,model in [(29,"smol"),(29,"qwen"),(30,"qwen06"),(30,"qwen17")]:
        path=Path(f"experiments/v{v}/{model}_original.zip")
        with zipfile.ZipFile(path) as z:
            docs={}
            for name in z.namelist():
                if name.endswith(".json"):
                    try:docs[name]=json.loads(z.read(name))
                    except (ValueError,UnicodeDecodeError):pass
            candidates=[(n,d) for n,d in docs.items() if isinstance(d,dict) and isinstance(d.get("rows"),list) and len(d["rows"])>0 and isinstance(d["rows"][0],dict) and "raw" in d["rows"][0]]
            assert len(candidates)==1,(str(path),[(n,list(d)[:10]) for n,d in docs.items() if isinstance(d,dict)])
            name,d=candidates[0]
            gold={}
            for obj in [d,*docs.values()]:
                if not isinstance(obj,dict):continue
                for key in ["cases","questions","examples","test_cases"]:
                    for c in obj.get(key,[]) if isinstance(obj.get(key),list) else []:
                        if isinstance(c,dict) and "index" in c:
                            value=c.get("gold",c.get("answer"))
                            if value is not None:
                                value=normalize(str(value))
                                if value is not None:gold[int(c["index"])]=value
            rows=[]
            for r in d["rows"]:
                idx=int(r["index"]);mode=r.get("mode",r.get("method"))
                g=gold.get(idx)
                if g is None and r.get("gold") is not None:g=normalize(str(r["gold"]))
                assert g is not None,(str(path),idx,list(d))
                if mode.startswith("execute"):
                    pred=r.get("prediction")
                else:pred=parse(r["raw"],r["finish_reason"],mode=="think")
                rows.append(dict(index=idx,mode=mode,original_prediction=r.get("prediction"),original_correct=bool(r["correct"]),audited_prediction=pred,gold=g,audited_correct=pred is not None and normalize(str(pred))==g,finish_reason=r["finish_reason"]))
            summary={}
            for mode in sorted(set(r["mode"] for r in rows)):
                rr=[r for r in rows if r["mode"]==mode]
                summary[mode]=dict(n=len(rr),original=sum(r["original_correct"] for r in rr),audited=sum(r["audited_correct"] for r in rr),parsed=sum(r["audited_prediction"] is not None for r in rr),truncated=sum(r["finish_reason"]=="length" for r in rr))
            report["archives"].append(dict(experiment=v,model=model,source=str(path),json_entry=name,summary=summary,rows=rows))
            print(json.dumps(dict(experiment=v,model=model,summary=summary)),flush=True)
    Path("output").mkdir(exist_ok=True)
    Path("output/audit.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
