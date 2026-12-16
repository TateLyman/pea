"""Shared dictionary + sparse residual (SBDR). Synthetic sequence benchmark."""
import os
os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import io,csv,torch,numpy as np
from torch import nn
from sklearn.cluster import MiniBatchKMeans
torch.set_num_threads(1)
def pack(q,b):
    n=8//b; q=np.pad(q.astype('uint8').ravel(),(0,(-q.size)%n)).reshape(-1,n)
    return np.bitwise_or.reduce(q << (np.arange(n,dtype='uint8')*b),axis=1)
def unpack(q,b,n):
    return ((q[:,None] >> (np.arange(8//b,dtype='uint8')*b)) & ((1<<b)-1)).ravel()[:n]
def encode(**kw):
    f=io.BytesIO(); np.savez(f,**kw); return f.getvalue()
def scalar(w,b):
    a=w.ravel().reshape(-1,64); s=np.maximum(np.abs(a).max(1),1e-6).astype('float16'); k=(1<<b)-1
    q=np.clip(np.rint((a/s[:,None]+1)*k/2),0,k).astype('uint8'); blob=encode(q=pack(q,b),s=s,shape=np.array(w.shape),bits=np.uint8(b))
    with np.load(io.BytesIO(blob)) as z:
        y=(unpack(z['q'],b,a.size).astype('float32').reshape(a.shape)*2/k-1)*z['s'][:,None]
    return y.reshape(w.shape),len(blob)
def shared(ws,block,b,sparse,seed):
    shape=ws[0].shape; scale=np.array([np.sqrt(np.mean(w*w)) for w in ws],dtype='float16'); x=np.concatenate([w.ravel().reshape(-1,block)/s for w,s in zip(ws,scale)]).astype('float32')
    km=MiniBatchKMeans(n_clusters=1<<b,batch_size=512,n_init=1,max_iter=20,random_state=seed).fit(x); c=km.cluster_centers_.astype('float16'); q=km.predict(x).astype('uint8'); r=x-c[q].astype('float32'); n=int(r.size*sparse)
    ix=np.sort(np.argpartition(np.abs(r.ravel()),-n)[-n:]).astype('uint32') if n else np.array([],dtype='uint32'); val=r.ravel()[ix].astype('float16')
    blob=encode(q=pack(q,b),c=c,scale=scale,ix=ix,val=val,shape=np.array(shape),bits=np.uint8(b))
    with np.load(io.BytesIO(blob)) as z:
        y=z['c'][unpack(z['q'],b,len(x))].astype('float32'); y.ravel()[z['ix']]+=z['val']; out=[(a*s).reshape(shape) for a,s in zip(np.split(y,len(ws)),z['scale'])]
    return out,len(blob)
class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(16,32); self.pos=nn.Parameter(torch.zeros(12,32)); self.layers=nn.ModuleList([nn.TransformerEncoderLayer(32,4,64,dropout=0,batch_first=True) for _ in range(3)]); self.out=nn.Linear(32,16)
    def forward(self,x):
        z=self.emb(x)+self.pos[:x.shape[1]]; mask=torch.ones(x.shape[1],x.shape[1],dtype=torch.bool).triu(1)
        for l in self.layers:z=l(z,src_mask=mask)
        return self.out(z)
def main():
    rows=[]
    for seed in (7,19,41):
        torch.manual_seed(seed); rng=np.random.default_rng(seed); pairs=np.array([(a,d) for a in range(16) for d in range(1,16)]); rng.shuffle(pairs); seq=torch.tensor((pairs[:,:1]+pairs[:,1:]*np.arange(12))%16); train,test=seq[:192],seq[192:]; m=Model(); opt=torch.optim.AdamW(m.parameters(),lr=.004)
        for _ in range(200):
            x=train[rng.integers(len(train),size=64)]; p=m(x[:,:-1]); loss=nn.functional.cross_entropy(p.reshape(-1,16),x[:,1:].reshape(-1)); opt.zero_grad();loss.backward();opt.step()
        m.eval(); targets=[(n,v) for n,v in m.named_parameters() if 'linear' in n and n.endswith('weight')]; W=[v.detach().numpy().copy() for n,v in targets]; fixed=sum(v.numel()*v.element_size() for n,v in m.named_parameters() if n not in dict(targets)); truth=test[:,1:]
        with torch.no_grad():teacher=m(test[:,:-1])
        def evaluate(name,ws,sz):
            with torch.no_grad():
                for (_,v),w in zip(targets,ws):v.copy_(torch.from_numpy(w))
                out=m(test[:,:-1]); ce=nn.functional.cross_entropy(out.reshape(-1,16),truth.reshape(-1)).item(); kl=nn.functional.kl_div(out.log_softmax(-1),teacher.softmax(-1),reduction='none').sum(-1).mean().item(); acc=(out[:,1:].argmax(-1)==truth[:,1:]).float().mean().item(); agree=(out.argmax(-1)==teacher.argmax(-1)).float().mean().item()
            rows.append(dict(seed=seed,method=name,mlp_bytes=sz,total_weight_bytes=fixed+sz,mlp_bpp=8*sz/sum(w.size for w in W),ce=ce,kl=kl,accuracy=acc,agreement=agree));print(seed,name,round(acc,4),round(ce,4),sz,flush=True)
        evaluate('fp32',W,sum(w.nbytes for w in W))
        for b in (1,2,4,8):
            q=[scalar(w,b) for w in W];evaluate(f'scalar{b}',[x[0] for x in q],sum(x[1] for x in q))
        for block,b in ((4,4),(8,4),(8,8),(16,4)):
            for sparse in (0.,.005):
                ws=[None]*len(W); sz=0
                for shape in sorted(set(w.shape for w in W)):
                    ids=[i for i,w in enumerate(W) if w.shape==shape]; q,s=shared([W[i] for i in ids],block,b,sparse,seed); sz+=s
                    for i,w in zip(ids,q):ws[i]=w
                evaluate(f'sbdr_B{block}_K{1<<b}_s{sparse}',ws,sz)
        with open('results.csv','w',newline='') as f:
            dw=csv.DictWriter(f,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
if __name__=='__main__':main()
