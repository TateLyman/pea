"""PEA-017: download at most three full experts via bounded HTTP ranges.
Repack without modifying weight codes/scales, benchmark C++ kernel, discard weights.
No official activation-path equivalence, no end-to-end Kimi claim.
"""
import argparse, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v07"))
from structure import Reader,MODEL,REV

def interleave(p,s):
    if p.ndim!=2 or p.shape[1]%16 or s.shape!=(p.shape[0],p.shape[1]//16) or np.any(s==255):
        raise ValueError("bad MXFP4 shapes or scale")
    a=np.empty((p.shape[0],s.shape[1],17),dtype=np.uint8)
    a[...,:16]=p.reshape(p.shape[0],s.shape[1],16);a[...,16]=s
    assert np.array_equal(a[...,:16].reshape(p.shape),p)
    assert np.array_equal(a[...,16],s)
    return a

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--binary",required=True);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    rng=np.random.default_rng(7);x=rng.integers(0,256,(32,64),dtype=np.uint8);s=rng.integers(115,125,(32,4),dtype=np.uint8);assert interleave(x,s).shape==(32,4,17)
    if a.self_test:print("repacking fixtures passed");return
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(model=MODEL,revision=REV,cases=[],errors=[],scope="three complete original expert functions, synthetic FP32 activations, no official MXFP8 quantization, no actual routing or token generation; process memory only; physical IO depends on OS")
    def save():out.write_text(json.dumps(report,indent=2))
    save();reader=Reader(MODEL,REV)
    for layer,e in [(1,0),(47,383),(92,895)]:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                file=Path(tmp)/"expert.bin";provenance=[];shapes=[]
                with file.open("wb") as f:
                    for proj in ("w1","w3","w2"):
                        prefix=f"language_model.model.layers.{layer}.block_sparse_moe.experts.{e}.{proj}."
                        pk=prefix+"weight_packed";sk=prefix+"weight_scale"
                        _,h=reader.header(reader.index[pk]);rows=h[pk]["shape"][0]
                        codes,hp=reader.rows(pk,0,rows);scales,hs=reader.rows(sk,0,rows)
                        a17=interleave(codes,scales);f.write(a17.tobytes())
                        shapes.append([codes.shape[0],codes.shape[1]*2]);provenance.append(dict(projection=proj,packed=pk,scale=sk,packed_sha256=hp,scale_sha256=hs,packed_shape=list(codes.shape),scale_shape=list(scales.shape),scale_min=int(scales.min()),scale_max=int(scales.max())))
                    f.flush();os.fsync(f.fileno())
                H,D=shapes[0]
                if shapes!=[[H,D],[H,D],[D,H]]:raise ValueError(f"unexpected shapes: {shapes}")
                case=dict(layer=layer,expert=e,shapes=shapes,bytes=file.stat().st_size,provenance=provenance,rows=[])
                report["cases"].append(case);save()
                for b in (1,4,8):
                    proc=subprocess.run([a.binary,str(file),str(D),str(H),str(b),"5"],capture_output=True,text=True,timeout=120)
                    if proc.returncode:raise RuntimeError(f"native failed {proc.returncode}: {proc.stderr[-2000:]}")
                    case["rows"].extend(json.loads(line) for line in proc.stdout.splitlines())
                    save();print(layer,e,b,case["rows"][-1],flush=True)
        except Exception as exc:
            report["errors"].append(dict(layer=layer,expert=e,error=repr(exc)));save()
    report["range_bytes"]=reader.bytes;save()
    if report["errors"] or len(report["cases"])!=3 or any(len(c["rows"])!=12 for c in report["cases"]):raise RuntimeError("incomplete real expert benchmark")
if __name__=="__main__":main()
