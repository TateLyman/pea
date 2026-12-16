"""Teacher-output-trained shared codebooks. Synthetic causal benchmark; not Kimi."""
import os,sys, pathlib
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,torch,csv,io
from torch import nn
from torch.func import functional_call
from sklearn.cluster import MiniBatchKMeans
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'v02'))
try: from experiment import Model,pack,unpack,encode
except ModuleNotFoundError:
    sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'pea_v2'));from experiment import Model,pack,unpack,encode
torch.set_num_threads(1)
class Group(nn.Module):
    def __init__(self,ws,block,seed,dynamic):
        super().__init__();self.block=block;self.shape=ws[0].shape;self.n=len(ws);self.dynamic=dynamic
        scale=np.array([np.sqrt(np.mean(w*w)) for w in ws],dtype='float16'); x=np.concatenate([w.ravel().reshape(-1,block)/s for w,s in zip(ws,scale)]).astype('float32');km=MiniBatchKMeans(n_clusters=16,batch_size=512,n_init=1,max_iter=20,random_state=seed).fit(x)
        self.code=nn.Parameter(torch.tensor(km.cluster_centers_)); self.register_buffer('scale',torch.tensor(scale.astype('float32')));self.register_buffer('ids',torch.tensor(km.predict(x),dtype=torch.long));self.latent=nn.Parameter(torch.tensor(x),requires_grad=dynamic)
    def rounded(self):return self.code+(self.code.half().float()-self.code).detach()
    def forward(self):
        c=self.rounded(); q=c[self.ids]; z=q+(self.latent-self.latent.detach()) if self.dynamic else q
        return [(a*s).reshape(self.shape) for a,s in zip(z.chunk(self.n),self.scale)]
    @torch.no_grad()
    def reassign(self):
        c=self.rounded();self.ids.copy_(((self.latent[:,None,:]-c[None,:,:])**2).sum(-1).argmin(-1))
    def penalty(self):return ((self.latent-self.rounded()[self.ids].detach())**2).mean() if self.dynamic else self.code.sum()*0
    @torch.no_grad()
    def serialized(self):
        blob=encode(q=pack(self.ids.numpy(),4),c=self.code.half().numpy(),scale=self.scale.half().numpy(),ix=np.array([],dtype='uint32'),val=np.array([],dtype='float16'),shape=np.array(self.shape),bits=np.uint8(4))
        with np.load(io.BytesIO(blob)) as z:
            a=z['c'][unpack(z['q'],4,len(self.ids))].astype('float32');ws=[torch.tensor((x*s).reshape(self.shape)) for x,s in zip(np.split(a,self.n),z['scale'])]
        return ws,len(blob)
def main():
    rows=[]
    for seed in (7,19,41):
        torch.manual_seed(seed);rng=np.random.default_rng(seed);pairs=np.array([(a,d) for a in range(16) for d in range(1,16)]);rng.shuffle(pairs);seq=torch.tensor((pairs[:,:1]+pairs[:,1:]*np.arange(12))%16);train,test=seq[:192],seq[192:];m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.004)
        for _ in range(200):
            x=train[rng.integers(len(train),size=64)];p=m(x[:,:-1]);loss=nn.functional.cross_entropy(p.reshape(-1,16),x[:,1:].reshape(-1));opt.zero_grad();loss.backward();opt.step()
        m.eval(); targets=[(n,v) for n,v in m.named_parameters() if 'linear' in n and n.endswith('weight')]; W=[v.detach().numpy().copy() for n,v in targets];fixed=sum(v.numel()*v.element_size() for n,v in m.named_parameters() if n not in dict(targets));
        for p in m.parameters():p.requires_grad_(False)
        with torch.no_grad(): teacher=m(train[:,:-1]); ttest=m(test[:,:-1]); baseline=(ttest[:,1:].argmax(-1)==test[:,2:]).float().mean().item()
        groups=[[i for i,w in enumerate(W) if w.shape==shape] for shape in sorted(set(w.shape for w in W))]
        for block in (4,8,16):
            for dynamic in (False,True):
                gr=nn.ModuleList([Group([W[i] for i in ix],block,seed,dynamic) for ix in groups]);opt=torch.optim.AdamW([p for p in gr.parameters() if p.requires_grad],lr=.008)
                def mapping(serial=False):
                    out={};size=0
                    for ids,g in zip(groups,gr):
                        if serial: ws,n=g.serialized();size+=n
                        else:ws=g()
                        out.update({targets[i][0]:w for i,w in zip(ids,ws)})
                    return out,size
                def evaluate(step):
                    with torch.no_grad():
                        weights,size=mapping(True); y=functional_call(m,weights,(test[:,:-1],));kl=nn.functional.kl_div(y.log_softmax(-1),ttest.softmax(-1),reduction='sum').item()/y.shape[0]/y.shape[1];acc=(y[:,1:].argmax(-1)==test[:,2:]).float().mean().item();agree=(y.argmax(-1)==ttest.argmax(-1)).float().mean().item();ce=nn.functional.cross_entropy(y.reshape(-1,16),test[:,1:].reshape(-1)).item()
                    rows.append(dict(seed=seed,block=block,dynamic=int(dynamic),step=step,mlp_bytes=size,total_weight_bytes=fixed+size,accuracy=acc,teacher_accuracy=baseline,ce=ce,kl=kl,agreement=agree));print(rows[-1],flush=True)
                evaluate(0)
                for step in range(1,101):
                    ids=rng.integers(len(train),size=64);x=train[ids]; weights,_=mapping();y=functional_call(m,weights,(x[:,:-1],));loss=nn.functional.kl_div(y.log_softmax(-1),teacher[ids].softmax(-1),reduction='sum')/y.shape[0]/y.shape[1]+.05*sum(g.penalty() for g in gr);opt.zero_grad();loss.backward();opt.step()
                    if dynamic and step%5==0:
                        for g in gr:g.reassign()
                    if step in (50,100):evaluate(step)
        with open('results.csv','w',newline='') as f:
            dw=csv.DictWriter(f,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
if __name__=='__main__':main()
