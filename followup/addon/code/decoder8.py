"""Closed-form contrast maps for actual masked and causal vocabulary readouts.
No encoder derivatives, optimizer, finite-difference fitting or autograd calls."""
import torch, math
import torch.nn.functional as F
import numpy as np
from scipy.linalg import solve

def norm_reverse(v,x,layer):
    """For each row vector, apply the normalization derivative to the right.
    v has size (N,r,d) or (1,r,d). x holds the state BEFORE normalization."""
    u=x-x.mean(-1,keepdim=True)
    inv=torch.rsqrt(u.square().mean(-1,keepdim=True)+layer.eps)
    z=(u*inv)[:,None]
    a=v*layer.weight.to(x)
    return (a-a.mean(-1,keepdim=True)-z*(a*z).mean(-1,keepdim=True))*inv[:,None]

def gelu_prime(t):
    return .5*(1+torch.erf(t/math.sqrt(2)))+t*torch.exp(-.5*t.square())/math.sqrt(2*math.pi)

def masked(net,ix,B,p,dtype=torch.float32):
    from bridge import modules
    assert not torch.is_grad_enabled()
    L=modules(net)[-1]
    pred=net.cls.predictions
    M=pred.transform
    x=p.to(dtype)
    u=F.layer_norm(x,(x.shape[-1],),L.weight.to(x),L.bias.to(x),L.eps)
    t=F.linear(u,M.dense.weight.to(x),M.dense.bias.to(x))
    z=F.gelu(t)
    b=torch.as_tensor(B,device=p.device,dtype=dtype)
    r=(b.T@pred.decoder.weight[ix].to(x))[None]
    a=norm_reverse(r,z,M.LayerNorm)
    d=(a*gelu_prime(t)[:,None])@M.dense.weight.to(x)
    return norm_reverse(d,x,L)

def logits64(net,ix,p):
    from bridge import modules
    L=modules(net)[-1]
    head=net.cls.predictions
    H=head.transform
    def ln(x,l):return F.layer_norm(x,(x.shape[-1],),l.weight.double(),l.bias.double(),l.eps)
    x=F.linear(ln(p.double(),L),H.dense.weight.double(),H.dense.bias.double())
    return F.linear(ln(F.gelu(x),H.LayerNorm),head.decoder.weight[ix].double(),head.bias[ix].double())

def rmsmap(x,matrix,epsilon):
    """matrix = B.T @ E @ diag(gain). No centering in RMSNorm."""
    inv=torch.rsqrt(x.square().mean(-1,keepdim=True)+epsilon)
    z=x*inv
    return (matrix[None]-(z@matrix.T)[:,:,None]*z[:,None]/x.shape[-1])*inv[:,None]

def verify_masked(net,ix,B,p,seed=31):
    from bridge import modules
    from netw import lm
    # Match the implementation under test, then take independent small perturbations.
    xx=p[::max(1,len(p)//32)][:32]
    q=logits64(net,ix,xx)
    real=lm(net,modules(net)[-1](xx),ix)
    native=float((q-real).abs().max().item())
    assert native<.001,native
    x=xx.double()
    J=masked(net,ix,B,x,torch.float64)
    b=torch.as_tensor(B,device=p.device,dtype=torch.float64)
    gen=torch.Generator(device=x.device).manual_seed(seed)
    v=F.normalize(torch.randn((8,*x.shape),dtype=x.dtype,device=x.device,generator=gen),dim=-1)
    h=1e-4
    fd=((logits64(net,ix,x+h*v)-logits64(net,ix,x-h*v))@b)/(2*h)
    error=((J[None]*v.unsqueeze(-2)).sum(-1)-fd).abs().max().item()
    assert error < 1e-7,error
    return dict(native_difference=native,directional_max=error,directional_values=fd.numel())

def ridge(A,V,penalty=.001):
    N,r,d=A.shape
    assert V.shape==(d,r) and np.isfinite(A).all() and A.dtype==np.float64
    H=A.reshape(-1,d)
    G=H.T@H/N
    lam=penalty/np.sum(V*V)
    G.flat[::d+1]+=lam
    cross=A.mean(0).T
    return solve(G,cross+lam*V,assume_a='pos')
