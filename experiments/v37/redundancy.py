"""PEA-037: bounded cross-expert redundancy audit of actual pinned Kimi MXFP4.
Tests row dedup, cross-expert XOR, nibble frequency, scale-conditioned entropy
and lossless codec combinations. Does not infer a global information lower bound.
"""
import argparse,collections,hashlib,json,lzma,math,os,sys,time,zlib
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v07"))
import numpy as np
from structure import Reader,MODEL,REV

def entropy(count):
    a=np.asarray(count,dtype=np.float64);a=a[a>0];p=a/a.sum()
    return float(-(p*np.log2(p)).sum())
def codecs(a):
    raw=np.ascontiguousarray(a).tobytes()
    z=zlib.compress(raw,9);xz=lzma.compress(raw,preset=3)
    assert zlib.decompress(z)==raw and lzma.decompress(xz)==raw
    return dict(raw=len(raw),zlib=len(z),xz=len(xz))
def analyze(p,s):
    # [expert,row,packed byte], scales [expert,row,block]
    E,R,D=p.shape
    assert s.shape==(E,R,D//16)
    low=p&15;high=p>>4
    codes=np.stack([low,high],axis=-1).reshape(E,R,D//16,32)
    hist=np.bincount(codes.ravel(),minlength=16)
    count=0.;num=codes.size
    for scale in np.unique(s):
        v=codes[s==scale]
        count+=v.size*entropy(np.bincount(v.ravel(),minlength=16))
    # Expert-aligned XOR is reversible via sequential prefix XOR.
    px=p.copy();px[1:]=p[1:]^p[:-1]
    sx=s.copy();sx[1:]=s[1:]^s[:-1]
    assert np.array_equal(np.bitwise_xor.accumulate(px,axis=0),p)
    assert np.array_equal(np.bitwise_xor.accumulate(sx,axis=0),s)
    # Dedup complete MXFP4 blocks (16 code bytes and one scale), retaining indices.
    blocks=np.concatenate([p.reshape(E,R,D//16,16),s[...,None]],axis=-1).reshape(-1,17)
    opaque=np.ascontiguousarray(blocks).view(np.dtype((np.void,17))).reshape(-1)
    uni,inv=np.unique(opaque,return_inverse=True)
    assert np.array_equal(uni[inv],opaque)
    indexbits=max(1,math.ceil(math.log2(len(uni))))
    dictbytes=len(uni)*17+math.ceil(len(inv)*indexbits/8)
    # Nibble bit planes, actual packbits output. Each code occupies 4 bits.
    planes=np.packbits(((codes.ravel()[None,:]>>np.arange(4,dtype=np.uint8)[:,None])&1),axis=1)
    rebuild=np.sum(np.unpackbits(planes,axis=1)[:,:num]<<(np.arange(4,dtype=np.uint8)[:,None]),axis=0)
    assert np.array_equal(rebuild,codes.ravel())
    rawbytes=p.nbytes+s.nbytes
    representations={
        "packed_then_scales":np.concatenate([p.ravel(),s.ravel()]),
        "cross_expert_xor":np.concatenate([px.ravel(),sx.ravel()]),
        "scale_interleaved":blocks,
        "nibble_bitplanes":np.concatenate([planes.ravel(),s.ravel()]),
        "expert_axis_contiguous":np.concatenate([p.transpose(1,2,0).ravel(),s.transpose(1,2,0).ravel()])
    }
    compressed={k:codecs(v) for k,v in representations.items()}
    best=min(min(v["zlib"],v["xz"]) for v in compressed.values())
    return dict(experts=E,rows=R,packed_cols=D,raw_bytes=rawbytes,nibble_entropy_bits=entropy(hist),
        scale_conditioned_nibble_entropy_bits=count/num,scale_entropy_bits=entropy(np.bincount(s.ravel(),minlength=256)),
        unique_block_fraction=len(uni)/len(inv),dictionary_estimated_bytes=dictbytes,
        aligned_adjacent_expert_code_agreement=float(np.mean(codes[1:]==codes[:-1])),
        aligned_adjacent_expert_exact_block_agreement=float(np.mean(np.all(blocks.reshape(E,-1,17)[1:]==blocks.reshape(E,-1,17)[:-1],axis=-1))),
        codecs=compressed,best_codec_bytes=best,best_codec_fraction=best/rawbytes)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--self-test",action="store_true");ap.add_argument("--out",default="output/redundancy.json");a=ap.parse_args()
    rng=np.random.default_rng(37)
    q=rng.integers(0,256,size=(4,8,128),dtype=np.uint8);s=rng.integers(0,255,size=(4,8,8),dtype=np.uint8)
    r=analyze(q,s);assert r["unique_block_fraction"]>.9
    r=analyze(np.repeat(q[:1],4,axis=0),np.repeat(s[:1],4,axis=0));assert r["unique_block_fraction"]<=.25 and r["aligned_adjacent_expert_exact_block_agreement"]==1
    print("roundtrip fixtures passed",flush=True)
    if a.self_test:return
    rd=Reader(MODEL,REV);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(model=MODEL,revision=REV,cases=[],scope="Actual MXFP4 sampled code/scale rows, 3 layers, 3 projections, 16 experts, 2 row windows of 32. All original bytes local to runner; no weights redistributed. Codec roundtrips, entropy and dedup diagnostic only; not global entropy bound or trained alternative representation.")
    ids=[0,1,2,3,127,128,255,256,383,384,511,512,639,640,895,894]
    def save():
        report["range_bytes"]=rd.bytes;out.write_text(json.dumps(report,indent=2))
    for layer in [1,47,92]:
        for proj in ["w1","w2","w3"]:
            pp=[];ss=[];meta=[]
            for e in ids:
                prefix=f"language_model.model.layers.{layer}.block_sparse_moe.experts.{e}.{proj}."
                pk=prefix+"weight_packed";sk=prefix+"weight_scale"
                _,h=rd.header(rd.index[pk]);n=h[pk]["shape"][0]
                a1=[];a2=[]
                for first in [0,n//2]:
                    p,hp=rd.rows(pk,first,32);s,hs=rd.rows(sk,first,32)
                    a1.append(p);a2.append(s);meta.append(dict(expert=e,first=first,packed_sha256=hp,scale_sha256=hs))
                pp.append(np.concatenate(a1));ss.append(np.concatenate(a2))
            r=analyze(np.stack(pp),np.stack(ss));report["cases"].append(dict(layer=layer,projection=proj,provenance=meta,**r));save()
            print(json.dumps(dict(layer=layer,projection=proj,**r)),flush=True)
    summary=dict(cases=len(report["cases"]),raw_bytes=sum(c["raw_bytes"] for c in report["cases"]),best_codec_bytes=sum(c["best_codec_bytes"] for c in report["cases"]),mean_unique_block_fraction=float(np.mean([c["unique_block_fraction"] for c in report["cases"]])),mean_nibble_entropy=float(np.mean([c["nibble_entropy_bits"] for c in report["cases"]])),mean_scale_conditional_entropy=float(np.mean([c["scale_conditioned_nibble_entropy_bits"] for c in report["cases"]])))
    report["summary"]=summary;save();print(json.dumps(summary),flush=True)
if __name__=="__main__":main()
