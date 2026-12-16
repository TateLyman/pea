"""PEA: prototype shared expert atom compression. Synthetic benchmarks only.
Run: OPENBLAS_NUM_THREADS=1 python pea_quant.py
All byte estimates include quantizer scales, but exclude container metadata/runtime.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np, csv, time, pathlib
from scipy.linalg import eigh
D=128; E=24; N=256
OUT=pathlib.Path(__file__).parent

def quant(a,bits,group=64):
    a=np.asarray(a,dtype=np.float32); flat=a.ravel(); n=len(flat)
    pad=(-n)%group; z=np.pad(flat,(0,pad)).reshape(-1,group)
    if bits==1:
        s=z.__abs__().mean(1).astype(np.float16).astype(np.float32)
        q=np.where(z>=0,1.,-1.)
    else:
        top=2**(bits-1)-1
        s=(np.max(np.abs(z),axis=1)/top).astype(np.float16).astype(np.float32)
        q=np.clip(np.rint(z/np.maximum(s[:,None],1e-12)),-top,top)
    return (q*s[:,None]).ravel()[:n].reshape(a.shape).astype(np.float32), (z.size*bits+7)//8+2*len(z)

def basis(c,r):
    return eigh(c,subset_by_index=[c.shape[0]-r,c.shape[0]-1])[1][:,::-1].astype(np.float32)

def tucker(W,X,r,bits=4,aware=False):
    # Two shared bases; expert-specific cores. Fit only on calibration inputs.
    V=basis(X.T@X if aware else np.einsum('eji,ejk->ik',W,W),r)
    if aware:
        Y=W@X.T; U=basis(np.einsum('ein,ejn->ij',Y,Y),r)
    else: U=basis(np.einsum('eij,ekj->ik',W,W),r)
    U,bu=quant(U,bits); V,bv=quant(V,bits)
    if aware:
        # Solve least squares with quantized bases; fit cores to activation outputs.
        C=np.linalg.pinv(U) @ (W@X.T) @ np.linalg.pinv(V.T@X.T)
    else: C=np.linalg.pinv(U)@W@np.linalg.pinv(V.T)
    C,bc=quant(C,8)
    return U@C@V.T,bu+bv+bc

def atoms(W,r,bits=4):
    M=W.reshape(E,-1); _,_,vh=np.linalg.svd(M,full_matrices=False)
    A,ba=quant(vh[:r],bits)
    C,bc=quant(M@np.linalg.pinv(A),8)
    return (C@A).reshape(W.shape),ba+bc

def add_sparse(W,Q,fraction):
    R=(W-Q).ravel(); k=max(1,int(R.size*fraction)); ids=np.argpartition(np.abs(R),-k)[-k:]
    v,b=quant(R[ids],8); out=Q.copy().ravel(); out[ids]+=v
    # flat indices require 32 bits at this scale; no entropy-coding assumed
    return out.reshape(W.shape),4*k+b

def dataset(seed,kind):
    rng=np.random.default_rng(seed); rand=lambda *s:rng.standard_normal(s,dtype=np.float32)
    u=np.linalg.qr(rand(D,8))[0]; v=np.linalg.qr(rand(D,8))[0]
    if kind=='independent': W=rand(E,D,D)/np.sqrt(D)
    elif kind=='shared_subspace': W=(u@rand(E,8,8)@v.T)*np.sqrt(D)/8 + .015*rand(E,D,D)
    elif kind=='shared_atoms': W=np.einsum('er,rij->eij',rand(E,4),rand(4,D,D))/np.sqrt(4*D)+.015*rand(E,D,D)
    elif kind=='activation_bottleneck': W=rand(E,D,D)/np.sqrt(D)
    W=W.astype(np.float32)
    def x(n,shift=False):
        if kind=='activation_bottleneck' and not shift: return (rand(n,8)@v.T)*np.sqrt(D/8)+.01*rand(n,D)
        return rand(n,D)
    return W,x(N),x(N),x(N,True)

def score(W,Q,X):
    Y=W@X.T; P=Q@X.T; err=np.linalg.norm(Y-P)/np.linalg.norm(Y)
    cos=np.sum(Y*P)/(np.linalg.norm(Y)*np.linalg.norm(P)+1e-20)
    return float(err),float(cos)

def run():
    rows=[]; start=time.time()
    for seed in (7,19,41):
      for kind in ('independent','shared_subspace','shared_atoms','activation_bottleneck'):
        W,X,T,O=dataset(seed,kind); methods=[]
        for bits in (1,2,4,8): methods.append((f'group_{bits}bit',*quant(W,bits)))
        for r in (1,2,4,8,16):
          methods.append((f'atom_{r}',*atoms(W,r)))
          for aware in (False,True):
            Q,b=tucker(W,X,r,aware=aware); name=f'{"act" if aware else "tucker"}_{r}'
            methods.append((name,Q,b))
            if r in (2,8):
              S,s=add_sparse(W,Q,.001); methods.append((name+'_sparse',S,b+s))
        for name,Q,b in methods:
          err,cos=score(W,Q,T); oe,oc=score(W,Q,O)
          rows.append(dict(seed=seed,regime=kind,method=name,bytes=b,bpp=8*b/W.size,rel_weight_error=float(np.linalg.norm(W-Q)/np.linalg.norm(W)),test_nrmse=err,test_cosine=cos,ood_nrmse=oe,ood_cosine=oc))
    with open(OUT/'results.csv','w') as f:
        dw=csv.DictWriter(f,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
    print(f'{len(rows)} trials in {time.time()-start:.2f}s')
    for kind in sorted({r['regime'] for r in rows}):
      print('\n'+kind)
      for name in ('group_1bit','group_4bit','atom_4','tucker_2','tucker_8','act_8','act_8_sparse','tucker_16'):
        a=[r for r in rows if r['regime']==kind and r['method']==name]; print(name, 'bpp',round(a[0]['bpp'],5),'test',round(np.mean([r['test_nrmse'] for r in a]),4),'ood',round(np.mean([r['ood_nrmse'] for r in a]),4))
if __name__=='__main__':run()
