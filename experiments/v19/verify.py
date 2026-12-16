"""Independent CPU E4M3FN conversion and matmul comparison; not GPU serving parity."""
import argparse,ctypes,json,platform,time
from pathlib import Path
import numpy as np
import torch

def reference(x):
    x=torch.from_numpy(x.copy()).reshape(-1,32)
    a=x.abs().amax(dim=1).double()
    e=torch.where(a==0,0,torch.ceil(torch.log2(a/448))).clamp(-127,127).int()
    z=torch.ldexp(x.double(),-e[:,None]).clamp(-448,448).float().to(torch.float8_e4m3fn).float()
    y=torch.ldexp(z.double(),e[:,None]).float()
    return e.numpy(),y.numpy().reshape(-1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--lib',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    torch.set_num_threads(1);rng=np.random.default_rng(20261215)
    lib=ctypes.CDLL(a.lib);F=ctypes.POINTER(ctypes.c_float);I=ctypes.POINTER(ctypes.c_int);U=ctypes.POINTER(ctypes.c_uint8)
    lib.quant_probe.argtypes=[F,ctypes.c_int,I,F];lib.matrix_probe.argtypes=[U,ctypes.c_int,ctypes.c_int,F,F]
    def quant(x):
        x=np.ascontiguousarray(x,dtype=np.float32).ravel();out=np.empty_like(x);e=np.empty(x.size//32,np.int32)
        assert lib.quant_probe(x.ctypes.data_as(F),x.size,e.ctypes.data_as(I),out.ctypes.data_as(F))==0
        return e,out
    rows=[]
    # Independent float8 implementation; target scale convention chosen to match public vLLM reference.
    grid=torch.arange(127,dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
    mid=(grid[1:]+grid[:-1])/2
    tests={'normal':rng.normal(size=(4096,32)).astype(np.float32),'wide_exponent':np.ldexp(rng.normal(size=(4096,32)),rng.integers(-110,111,size=(4096,1))).astype(np.float32),'zero':np.zeros((8,32),np.float32),'subnormal':np.ldexp(rng.uniform(-1,1,size=(512,32)),-143).astype(np.float32),'midpoints':np.column_stack([np.tile(mid,(1,1)).ravel()[:,None], np.tile(np.array([448.],np.float32),(len(mid),1)),np.zeros((len(mid),30),np.float32)]).astype(np.float32)}
    for name,x in tests.items():
        ef,yf=quant(x);er,yr=reference(x);bad=yf!=yr
        rows.append(dict(case=name,blocks=len(x),values=x.size,scale_mismatches=int((ef!=er).sum()),value_mismatches=int(bad.sum()),max_abs=float(np.max(np.abs(yf.astype(np.float64)-yr.astype(np.float64))))))
    # Independent PyTorch matmul on decoded FP4 weights and FP8 inputs. Safe exponent range.
    mat=[];lut=torch.tensor([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype=torch.float64)
    for r,c in [(256,256),(128,3584),(128,3072)]:
        w=rng.integers(0,256,size=(r,c//32,17),dtype=np.uint8);w[:,:,16]=rng.integers(115,129,size=(r,c//32),dtype=np.uint8)
        packed=torch.from_numpy(w[:,:,:16].copy()).long();q=torch.stack([lut[packed&15],lut[packed>>4]],dim=-1).reshape(r,c//32,32)
        dense=torch.ldexp(q,torch.from_numpy(w[:,:,16].copy()).int()[:,:,None]-127).reshape(r,c)
        for mag in [.01,1,4]:
            x=np.ascontiguousarray(rng.normal(size=c)*mag,dtype=np.float32);_,xr=reference(x);ref=(dense@torch.from_numpy(xr).double()).float().numpy();out=np.empty(r,np.float32)
            assert lib.matrix_probe(w.ctypes.data_as(U),r,c,x.ctypes.data_as(F),out.ctypes.data_as(F))==0
            mat.append(dict(rows=r,cols=c,input_scale=mag,relative_l2=float(np.linalg.norm(out.astype('d')-ref)/np.linalg.norm(ref)),float_mismatches=int((out!=ref).sum()),max_abs=float(abs(out-ref).max())))
    report=dict(torch=torch.__version__,platform=platform.platform(),quant=rows,matmul=mat,scope='synthetic fixtures, independent PyTorch float8 cast and FP64 matmul; same documented scale formula; no GPU or full Kimi parity')
    Path(a.out).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
