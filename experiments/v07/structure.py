"""Bounded Kimi expert shared-subspace diagnostic, with offline self-test.
No weight redistribution. No full shard downloads. No end-to-end inference.
"""
import argparse, json, hashlib, os, re, struct, sys, time
from pathlib import Path
from urllib.parse import quote
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import requests
LUT=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype=np.float32)
MODEL='moonshotai/Kimi-K3.1-Pro'
REV='80aff651e9b2d2f5b9f70f92a0a7a77054418e16'

def decode(p,s):
    if p.ndim!=2 or s.shape!=(p.shape[0],p.shape[1]//16) or p.shape[1]%16 or np.any(s==255):raise ValueError('unexpected MXFP4 layout or NaN scale')
    out=np.empty((p.shape[0],p.shape[1]*2),np.float32)
    out[:,::2]=LUT[p&15];out[:,1::2]=LUT[p>>4]
    return (out.reshape(p.shape[0],-1,32)*np.exp2(s.astype(np.float32)-127)[...,None]).reshape(out.shape)

class Reader:
    def __init__(self,model,rev):
        self.base=f'https://huggingface.co/{model}/resolve/{rev}/';self.s=requests.Session();self.headers={};self.bytes=0
        r=self.s.get(self.base+'model.safetensors.index.json',timeout=(20,90));r.raise_for_status();self.index=r.json()['weight_map']
    def get(self,shard,offset,n):
        if not 0<n<=8*1024**2 or self.bytes+n>256*1024**2:raise ValueError('bounded transfer cap')
        end=offset+n-1
        with self.s.get(self.base+quote(shard,safe='/'),headers={'Range':f'bytes={offset}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(20,90)) as r:
            m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''))
            if r.status_code!=206 or not m or tuple(map(int,m.groups()[:2]))!=(offset,end):raise RuntimeError(f'range rejected {r.status_code} {r.headers.get("Content-Range")}')
            b=r.raw.read(n+1)
            if len(b)!=n:raise RuntimeError('short or excess response')
        self.bytes+=n;return b
    def header(self,shard):
        if shard not in self.headers:
            n=struct.unpack('<Q',self.get(shard,0,8))[0];self.headers[shard]=(8+n,json.loads(self.get(shard,8,n)))
        return self.headers[shard]
    def rows(self,name,first,n):
        shard=self.index[name];base,h=self.header(shard);v=h[name];shape=v['shape'];lo,hi=v['data_offsets']
        if v['dtype'] not in ('U8','I8') or len(shape)!=2 or first+n>shape[0] or hi-lo!=shape[0]*shape[1]:raise ValueError(f'unexpected tensor {name}: {v}')
        b=self.get(shard,base+lo+first*shape[1],n*shape[1]);return np.frombuffer(b,np.uint8).reshape(n,shape[1]),hashlib.sha256(b).hexdigest()

def fit(X,rank):
    # Shared right subspace learned from training experts only.
    _,_,v=np.linalg.svd(X,full_matrices=False);return v[:rank]

def evaluate(train,test,ranks,seed):
    # Sample rows across experts; hold out entire expert IDs from shared basis fit.
    # Random isotropic activation proxy is NOT a teacher activation distribution.
    rng=np.random.default_rng(seed);d=train.shape[-1];A=train.reshape(-1,d);B=test.reshape(-1,d)
    maxr=min(max(ranks),min(A.shape),test.shape[1]);V=fit(A,maxr)
    x=rng.standard_normal((d,32),dtype=np.float32);rows=[]
    for r in ranks:
        if r>maxr:continue
        Q=V[:r];pred=(B@Q.T)@Q
        own=[]
        for W in test:
            u,s,v=np.linalg.svd(W,full_matrices=False);own.append((u[:,:r]*s[:r])@v[:r])
        local=np.concatenate(own,axis=0)
        for name,P in [('shared_heldout',pred),('individual_oracle',local)]:
            rows.append(dict(rank=r,method=name,weight_rel_l2=float(np.linalg.norm(B-P)/np.linalg.norm(B)),output_rel_l2=float(np.linalg.norm((B-P)@x)/np.linalg.norm(B@x)),energy_retained=float(1-(np.linalg.norm(B-P)/np.linalg.norm(B))**2)))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--self-test',action='store_true');a=p.parse_args();out=Path(a.out)
    report=dict(model=MODEL,revision=REV,scope='sampled rows; held-out expert IDs; isotropic probe; no end-to-end quality',cases=[],errors=[])
    def save():out.write_text(json.dumps(report,indent=2))
    if a.self_test:
        packed=np.array([[0x21]*16],np.uint8);sc=np.array([[128]],np.uint8);assert np.array_equal(decode(packed,sc),np.tile([1.,2.],16)[None,:])
        rng=np.random.default_rng(7);v=rng.normal(size=(8,64)).astype(np.float32);w=(rng.normal(size=(6,32,8)).astype(np.float32)@v);q=evaluate(w[:4],w[4:],[4,8,16],7);assert next(x for x in q if x['rank']==8 and x['method']=='shared_heldout')['weight_rel_l2']<1e-5
        report['self_test']=q;save();return
    save();reader=Reader(MODEL,REV)
    # 8 expert IDs spanning the router; 6 fit / 2 held out. Two row windows per matrix.
    ids=[0,127,255,383,511,639,767,895];train_ids=ids[:6];test_ids=ids[6:]
    for layer in (1,47,92):
        for proj in ('w1','w2','w3'):
            try:
                weights=[];metadata=[]
                for e in ids:
                    prefix=f'language_model.model.layers.{layer}.block_sparse_moe.experts.{e}.{proj}.'
                    pk=prefix+'weight_packed'; candidates=[k for k in reader.index if k.startswith(prefix) and ('scale' in k.lower())];
                    if len(candidates)!=1:raise ValueError(f'scale lookup ambiguous {prefix}: {candidates}')
                    sk=candidates[0];_,h=reader.header(reader.index[pk]);n=h[pk]['shape'][0];pieces=[]
                    for first in (0,n//2):
                        codes,hp=reader.rows(pk,first,32);scales,hs=reader.rows(sk,first,32);pieces.append(decode(codes,scales));metadata.append(dict(expert=e,first=first,packed=pk,scale=sk,packed_sha256=hp,scale_sha256=hs))
                    weights.append(np.concatenate(pieces))
                W=np.stack(weights);r=evaluate(W[:6],W[6:],[4,8,16,32,64],layer);report['cases'].append(dict(layer=layer,projection=proj,shape=list(W.shape),train_ids=train_ids,test_ids=test_ids,rows=r,provenance=metadata));save()
            except Exception as e:report['errors'].append(dict(layer=layer,projection=proj,error=repr(e)));save()
    report['downloaded_range_bytes']=reader.bytes;save()
    if not report['cases']:raise RuntimeError('no real tensor cases succeeded')
if __name__=='__main__':main()
