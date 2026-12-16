"""Bounded real-checkpoint lossless compression screen. Never downloads full shards.
Outputs metrics only; does not redistribute weights. HTTP range support required.
"""
import argparse, hashlib, json, lzma, math, re, struct, time, zlib
from collections import Counter
from pathlib import Path
from urllib.parse import quote
import numpy as np
import requests

def exact_range(url, start, size):
    if not 0 < size <= 8*1024**2: raise ValueError("range exceeds cap")
    end=start+size-1
    with requests.get(url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},stream=True,timeout=(20,60)) as r:
        match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers.get("Content-Range",""))
        if r.status_code!=206 or not match or tuple(map(int,match.groups()[:2]))!=(start,end):
            raise RuntimeError(f"range refused: HTTP {r.status_code}, Content-Range={r.headers.get('Content-Range')}")
        b=r.raw.read(size+1)
        if len(b)!=size: raise RuntimeError("unexpected range length")
        return b

def entropy(b):
    n=len(b)
    return -sum(c/n*math.log2(c/n) for c in Counter(b).values())

def codecs(raw):
    a=np.frombuffer(raw,dtype=np.uint8)
    # Separate high and low nibbles; an invertible transformation.
    split=np.concatenate((a&15,a>>4)).tobytes()
    # Transpose bitplanes and pack each plane, reducing cross-symbol mixing.
    n=(len(a)//8)*8
    planes=np.packbits(((a[:n,None]>>np.arange(8,dtype=np.uint8))&1).T,axis=1,bitorder="little").tobytes()+a[n:].tobytes()
    def unplanes(x):
        q=np.frombuffer(x[:n],np.uint8).reshape(8,-1)
        b=np.unpackbits(q,axis=1,bitorder="little").T
        return np.sum(b<<np.arange(8,dtype=np.uint8),axis=1,dtype=np.uint8).tobytes()+x[n:]
    def unsplit(x):
        b=np.frombuffer(x,np.uint8);k=len(a)
        return (b[:k]|(b[k:]<<4)).tobytes()
    results=[]
    for transform,data,inv in [("raw",raw,lambda x:x),("nibble",split,unsplit),("bitplane",planes,unplanes)]:
        for codec,enc,dec in [("zlib9",lambda x:zlib.compress(x,9),zlib.decompress),("xz3",lambda x:lzma.compress(x,preset=3),lzma.decompress)]:
            t=time.perf_counter();c=enc(data);elapsed=time.perf_counter()-t
            assert inv(dec(c))==raw
            results.append(dict(transform=transform,codec=codec,bytes=len(c),ratio=len(c)/len(raw),seconds=elapsed,roundtrip=True))
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",default="moonshotai/Kimi-K3.1-Pro");p.add_argument("--out",required=True);p.add_argument("--shards",type=int,default=3);p.add_argument("--sample-bytes",type=int,default=1048576);a=p.parse_args()
    if not 1<=a.shards<=6 or not 1<=a.sample_bytes<=2*1024**2: raise ValueError("sample cap")
    response=requests.get("https://huggingface.co/api/models/"+a.model,timeout=30);response.raise_for_status();meta=response.json();rev=meta["sha"]
    shards=sorted(x["rfilename"] for x in meta["siblings"] if x["rfilename"].endswith(".safetensors"))
    if not shards:raise RuntimeError("no safetensors")
    selected=[shards[i] for i in np.linspace(0,len(shards)-1,min(a.shards,len(shards)),dtype=int)]
    report=dict(model=a.model,revision=rev,shards=selected,samples=[],errors=[],scope="byte-level lossless compression of bounded slices; not representative model-wide entropy or quality")
    def save():Path(a.out).write_text(json.dumps(report,indent=2))
    save()
    for shard in selected:
        try:
            url=f"https://huggingface.co/{a.model}/resolve/{rev}/{quote(shard,safe='/')}"
            n=struct.unpack("<Q",exact_range(url,0,8))[0]
            if not 1<=n<=8*1024**2:raise ValueError("header exceeds cap")
            hdr=json.loads(exact_range(url,8,n));base=8+n
            candidates=[(k,v) for k,v in hdr.items() if k!="__metadata__" and "data_offsets" in v and v["data_offsets"][1]-v["data_offsets"][0]>=a.sample_bytes]
            def priority(item):
                k,v=item;return (not ("expert" in k.lower() and v.get("dtype") in ("U8","I8")),not ("expert" in k.lower()),k)
            candidates.sort(key=priority)
            for k,v in candidates[:3]:
                lo,hi=v["data_offsets"]
                for offset in sorted(set([lo,lo+(hi-lo-a.sample_bytes)//2])):
                    raw=exact_range(url,base+offset,a.sample_bytes)
                    report["samples"].append(dict(shard=shard,tensor=k,dtype=v["dtype"],shape=v["shape"],offset=offset-lo,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),byte_entropy=entropy(raw),codecs=codecs(raw)));save()
        except Exception as e:
            report["errors"].append(dict(shard=shard,error=repr(e)));save()
    if not report["samples"]:raise RuntimeError("no successful real checkpoint samples; inspect report")
if __name__=="__main__":main()
