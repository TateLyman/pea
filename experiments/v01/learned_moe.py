"""Real-data tiny routed SwiGLU network. Not Kimi or a language model."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np, torch, csv, pathlib
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from pea_quant import quant,tucker,basis
D=64; E=8; torch.set_num_threads(1)
def one_sided(W,X,r,bits=4):
    V=basis(X.T@X,r); V,b=quant(V,bits)
    C=(W@X.T)@np.linalg.pinv(V.T@X.T); C,bc=quant(C,bits)
    return C@V.T,b+bc
class MoE(nn.Module):
    def __init__(self):
        super().__init__();self.router=nn.Linear(D,E);self.out=nn.Linear(D,10)
        self.w=nn.ParameterList([nn.Parameter(torch.randn(E,D,D)*.08) for _ in range(3)])
    def forward(self,x):
        logits=self.router(x); top,idx=logits.topk(2,dim=1); a=torch.zeros_like(logits).scatter(1,idx,top.softmax(1))
        g=torch.einsum('eij,bj->bei',self.w[0],x); u=torch.einsum('eij,bj->bei',self.w[1],x); h=torch.nn.functional.silu(g)*u
        z=torch.einsum('eij,bej->bei',self.w[2],h)
        return self.out((z*a[:,:,None]).sum(1)),h
def main():
    rows=[]
    for seed in (7,19,41):
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        data=load_digits(); x=(data.data/16.).astype('float32');y=data.target
        a,b=train_test_split(np.arange(len(y)),test_size=.25,random_state=seed,stratify=y)
        train,cal=train_test_split(a,test_size=.20,random_state=seed,stratify=y[a]);xt=torch.tensor(x);yt=torch.tensor(y);m=MoE();opt=torch.optim.AdamW(m.parameters(),lr=.008)
        for epoch in range(25):
            for ids in np.array_split(rng.permutation(train),max(1,len(train)//64)):
                opt.zero_grad(); pred,_=m(xt[ids]);loss=nn.functional.cross_entropy(pred,yt[ids]);loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
            logits,h=m(xt[cal]); W=[w.detach().numpy().copy() for w in m.w]; X=[x[cal],x[cal],h.numpy().reshape(-1,D)];base=m(xt[b])[0].argmax(1).numpy(); true=y[b]; baseline=(base==true).mean()
            fixed=sum(p.numel()*4 for p in list(m.router.parameters())+list(m.out.parameters()))
            methods=[('fp32',None,None)]+[(f'group_{q}',q,None) for q in (1,2,4,8)]+[(f'{name}_{r}',name,r) for name in ('tucker','act','one_sided') for r in (1,2,4,8,16,32)]
            for name,mode,r in methods:
                total=fixed
                for i in range(3):
                    if mode is None: Q=W[i]; sz=Q.nbytes
                    elif isinstance(mode,int): Q,sz=quant(W[i],mode)
                    elif mode=='one_sided': Q,sz=one_sided(W[i],X[i],r)
                    else: Q,sz=tucker(W[i],X[i],r,aware=mode=='act')
                    total+=sz; m.w[i].copy_(torch.from_numpy(Q))
                pred=m(xt[b])[0].argmax(1).numpy(); rows.append(dict(seed=seed,method=name,bytes_est=total,accuracy=float((pred==true).mean()),teacher_agreement=float((pred==base).mean()),teacher_accuracy=float(baseline)))
    with open(pathlib.Path(__file__).parent/'learned_results.csv','w') as f:
        dw=csv.DictWriter(f,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
    print(len(rows),'learned-network trials')
    for name in dict.fromkeys(r['method'] for r in rows):
        rr=[r for r in rows if r['method']==name];print(name,rr[0]['bytes_est'],round(np.mean([r['accuracy'] for r in rr])*100,2),round(np.mean([r['teacher_agreement'] for r in rr])*100,2))
if __name__=='__main__':main()
