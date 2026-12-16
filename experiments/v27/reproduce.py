"""Replay PEA-027 trained student validation using the independent PEA-026 runtime.
Extract original state_results.zip to a local directory, then pass that directory.
"""
import os,sys,json,resource,time,hashlib,argparse
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1";os.environ["OMP_NUM_THREADS"]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v26"))
from runtime import Runtime,distribution,evaluate
import numpy as np
p=argparse.ArgumentParser();p.add_argument("directory");p.add_argument("--out",required=True);a=p.parse_args()
root=Path(a.directory)
resource.setrlimit(resource.RLIMIT_AS,(2000000000,2000000000))
res=[]
for mode in ("aux_0","aux_1"):
    p=root/f"student_{mode}.npz"
    m=Runtime(p)
    with np.load(root/f"reference_{mode}.npz") as z:ids=z["ids"];ref=z["logits"]
    got=np.stack([m.step(int(t)) for t in ids])
    tv=max(float(np.abs(distribution(x)-distribution(y)).sum()/2) for x,y in zip(got,ref))
    diff=float(abs(got-ref).max());ag=int((got.argmax(-1)==ref.argmax(-1)).sum())
    assert ag==len(ids) and tv<1e-4 and diff<1e-3
    timing=evaluate(p,5)
    res.append(dict(mode=mode,reference_positions=len(ids),reference_max_logit_abs=diff,reference_max_tv=tv,reference_argmax_agreement=ag,checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),benchmark=timing))
    print(mode,"argmax",ag,"tv",tv,"delta",diff,"cached",timing["timings"]["cached"]["median_tokens_per_second"],"rss KiB",timing["peak_rss_kib"])
Path(a.out).write_text(json.dumps(res,indent=2))
