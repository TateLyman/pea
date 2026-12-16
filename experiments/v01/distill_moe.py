"""Train compressed shared-basis students from a learned toy MoE teacher."""
from learned_moe import *
import torch.nn.functional as F
class Student(nn.Module):
    def __init__(self,teacher,r):
        super().__init__(); self.router=nn.Linear(D,E);self.router.load_state_dict(teacher.router.state_dict());self.out=nn.Linear(D,10);self.out.load_state_dict(teacher.out.state_dict());self.router.requires_grad_(False)
        self.u=nn.ParameterList(); self.v=nn.ParameterList(); self.c=nn.ParameterList()
        for w in teacher.w:
            W=w.detach().numpy();U=basis(np.einsum('eij,ekj->ik',W,W),r);V=basis(np.einsum('eji,ejk->ik',W,W),r);C=U.T@W@V
            self.u.append(nn.Parameter(torch.from_numpy(U.copy())));self.v.append(nn.Parameter(torch.from_numpy(V.copy())));self.c.append(nn.Parameter(torch.from_numpy(C.copy())))
    def forward(self,x,quantize=False):
        def fq(t,b):
            if not quantize: return t
            q,_=quant(t.detach().numpy(),b);return t+(torch.from_numpy(q)-t).detach()
        w=[fq(u,4)@fq(c,8)@fq(v,4).T for u,v,c in zip(self.u,self.v,self.c)]
        logits=self.router(x); top,idx=logits.topk(2,dim=1); a=torch.zeros_like(logits).scatter(1,idx,top.softmax(1))
        g=torch.einsum('eij,bj->bei',w[0],x);u=torch.einsum('eij,bj->bei',w[1],x);h=F.silu(g)*u;z=torch.einsum('eij,bej->bei',w[2],h)
        return self.out((z*a[:,:,None]).sum(1))
    def size(self):
        return sum(p.numel()*4 for p in list(self.router.parameters())+list(self.out.parameters()))+sum(quant(t.detach().numpy(),b)[1] for l,b in [(self.u,4),(self.v,4),(self.c,8)] for t in l)
def main():
    rows=[]
    for seed in (7,19,41):
        torch.manual_seed(seed);rng=np.random.default_rng(seed);data=load_digits();x=(data.data/16.).astype('float32');y=data.target;a,b=train_test_split(np.arange(len(y)),test_size=.25,random_state=seed,stratify=y);train,cal=train_test_split(a,test_size=.20,random_state=seed,stratify=y[a]);xt=torch.tensor(x);yt=torch.tensor(y);m=MoE();opt=torch.optim.AdamW(m.parameters(),lr=.008)
        for ep in range(25):
            for ids in np.array_split(rng.permutation(train),max(1,len(train)//64)):
                opt.zero_grad();p,_=m(xt[ids]);F.cross_entropy(p,yt[ids]).backward();opt.step()
        with torch.no_grad(): teacher=m(xt)[0];base=teacher[b].argmax(1);acc=(base==yt[b]).float().mean().item()
        for r in (1,2,4,8,16):
            s=Student(m,r);opt=torch.optim.AdamW(s.parameters(),lr=.008);T=2.
            for ep in range(31):
                if ep in (0,10,30):
                    with torch.no_grad():p=s(xt[b],True).argmax(1);rows.append(dict(seed=seed,rank=r,epoch=ep,bytes_est=s.size(),accuracy=(p==yt[b]).float().mean().item(),teacher_agreement=(p==base).float().mean().item(),teacher_accuracy=acc))
                if ep==30:break
                for ids in np.array_split(rng.permutation(train),max(1,len(train)//96)):
                    opt.zero_grad();p=s(xt[ids],True);loss=.5*F.cross_entropy(p,yt[ids])+.5*T*T*F.kl_div(F.log_softmax(p/T,1),F.softmax(teacher[ids]/T,1),reduction='batchmean');loss.backward();opt.step()
    with open(pathlib.Path(__file__).parent/'distill_results.csv','w') as f:
        dw=csv.DictWriter(f,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
    print(len(rows),'distillation evaluations')
    for r in (1,2,4,8,16):
        print('rank',r,[(ep,round(np.mean([z['accuracy'] for z in rows if z['rank']==r and z['epoch']==ep])*100,2)) for ep in (0,10,30)])
if __name__=='__main__':main()
