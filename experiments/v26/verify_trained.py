"""Independent trained checkpoint verification; NumPy only."""
import argparse,json,resource
from pathlib import Path
import numpy as np
from runtime import Runtime,distribution,evaluate
def main():
    p=argparse.ArgumentParser();p.add_argument("checkpoint");p.add_argument("reference");p.add_argument("--out",required=True);a=p.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(2_000_000_000,2_000_000_000))
    m=Runtime(a.checkpoint)
    with np.load(a.reference,allow_pickle=False) as f:ids=f["ids"];ref=f["logits"]
    got=np.stack([m.step(int(i)) for i in ids])
    err=float(np.abs(ref-got).max());tv=max(float(np.abs(distribution(a)-distribution(b)).sum()/2) for a,b in zip(ref,got));matches=int((ref.argmax(-1)==got.argmax(-1)).sum())
    r=evaluate(a.checkpoint)
    r.update(reference_positions=len(ids),reference_max_logit_abs=err,reference_max_probability_tv=tv,reference_argmax_matches=matches,address_space_cap_bytes=2_000_000_000)
    Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
    assert err<1e-3 and tv<1e-4 and matches==len(ids)
if __name__=="__main__":main()
