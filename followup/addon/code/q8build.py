"""RMSNorm derivative and a shared native up projection learned on training contexts.
Run with the same environment as v1.1.0 decoder/. Never uses a background evaluation row to fit."""
from common8 import *
from decoder8 import ridge, rmsmap
import torch
from safetensors.torch import save_file,load_file
import qwen_english5 as q, q6

def inputs(ds):
    if ds=='standard':
        suffix=q.SUFFIX
        tr,te=[q.arrays(s)for s in ['train','test']]
        base=q.QP
    else:
        assert ds in ['mosei','meld']
        q.QIDS[:]=q.ENG_IDS
        suffix=q.ENG_SUFFIX
        tr,te=[q.eng_arrays(ds,s)for s in ['train','test']]
        base=q.ENP/ds
    assert q.QIDS==q.logits.__globals__['QIDS']
    M=load(base/'coeff.npz')
    assert np.allclose(M['basis'],q.BASIS) and not np.intersect1d(tr.z['idx'],te.z['idx']).size
    assert np.array_equal(M['probe_idx'],tr.z['idx'][q.centerall('host',len(tr.x))])
    return tr,te,suffix,M

def make_contexts(ds,net,tr,suffix):
    """One ordinary last-layer input for every available pre-suffix token.
    Causal masking ensures later task tokens cannot affect them. Limit the training batch count."""
    t=q.AutoTokenizer.from_pretrained(str(q.QROOT),local_files_only=True,trust_remote_code=False)
    tail=t.encode(suffix,add_special_tokens=False)
    z=tr.t
    lengths=z['length']-len(tail)
    assert all(np.array_equal(z['tokens'][i,l:l+len(tail)],tail)for i,l in enumerate(lengths))
    gen=rng('context'+ds)
    ids=gen.permutation(np.flatnonzero(lengths>0))[:2048]
    pos=np.asarray(tr.x,dtype=float)
    # No sampled text rows are exported. Accumulate the Gram matrix directly.
    gram=pos.T@pos/len(pos)
    u0=pos.mean(0)
    hs=torch.zeros((pos.shape[1],pos.shape[1]),device='cuda',dtype=torch.float64)
    nn=0
    for j,sl in enumerate(q.qbatches(lengths[ids])):
        ii=ids[sl]
        # A separate forward on clipped plain-text prefixes avoids suffix or pad leakage.
        x,mask,_=q.batch5q(z['tokens'],lengths,ii)
        buf=[]
        hook=net.model.layers[-1].post_attention_layernorm.register_forward_hook(lambda mod,inp,out:buf.append(out[mask.bool()].detach().clone()))
        try:q6.hidden(net,x,mask)
        finally:hook.remove()
        assert len(buf)==1
        h=buf[0].double()
        hs.addmm_(h.T,h)
        nn+=len(h)
        if j%24==0:summary((ds,'ordinary',j,nn))
    assert nn==lengths[ids].sum()
    hg=hs.cpu().numpy()/nn
    # Equal mass for task positions and ordinary positions. Scale matches the old ridge convention.
    mat=gram+hg
    reg=.001*np.trace(mat)/(len(pos)+nn)
    mat.flat[::mat.shape[1]+1]+=reg
    u=q.solve(mat,u0,assume_a='pos')
    report=dict(task_train=len(pos),plain_train=len(ids),plain_tokens=nn,reg=reg,
                train_rmse=rms(pos@u-1),context_train_rms=np.sqrt(u@hg@u))
    return u,ids,report

def exact(net,tr,prog,old,M):
    q.change_type(net,'fp32last')
    sel=q.centerall('host',len(tr.x))
    states=[]
    for label in ['text','full']:
        p=q.edit(prog,old,label)
        q.write5(net,p)
        states.append(torch.cat([q.internal(net,tr.x[b],tr.r[b],p,tr.av[b],'fp32last')for b in np.array_split(sel,4)]))
    q.write5(net,old)
    q6.check(net,old,14)
    x=torch.cat(states)
    D=torch.as_tensor(M['readout'].T,dtype=torch.float64,device='cuda')
    eps=net.model.norm.variance_epsilon
    B=torch.as_tensor(q.BASIS,device='cuda',dtype=torch.float64)
    W=net.lm_head.weight[q.QIDS].double()
    scale=net.model.norm.weight.double()
    assert torch.max(torch.abs((B.T@W)*scale-D)).item()<1e-9
    gen=torch.Generator(device='cuda').manual_seed(313)
    v=torch.nn.functional.normalize(torch.randn((8,32,x.shape[-1]),generator=gen,device='cuda',dtype=torch.float64),dim=-1)
    def readout(a):
        z=a*torch.rsqrt(a.square().mean(-1,keepdim=True)+eps)
        return ((z*scale)@W.T)@B
    y=x[::32].double()
    h=1e-4
    test=(readout(y+h*v)-readout(y-h*v))/(2*h)
    check=(rmsmap(y,D,eps)[None]*v[:,:,None]).sum(-1)
    err=float((test-check).abs().max())
    assert err<1e-6,err
    torch.cuda.synchronize()
    s=time.perf_counter()
    A=rmsmap(x,D.float(),eps).cpu().numpy().astype('f8')
    stop=time.perf_counter()
    V=ridge(A,M['V'])
    end=time.perf_counter()
    adj={k:v.clone()for k,v in prog.items()}
    for j in range(12):
        adj['down'][j]=torch.as_tensor((1-2*(j%2))*V[:,(j//2)%2])
    q.change_type(net,'bf16')
    q6.check(net,old,14)
    return adj,dict(n=len(A),J_s=stop-s,solve_s=end-stop,jac_error=err,numerical_values=test.numel(),gain_initial=rms(A@M['V']-np.eye(2)),gain_exact=rms(A@V-np.eye(2))),dict(A=A,V=V,x=x.cpu().numpy())

def getnet(ds):
    profile()
    net=q.loadmodel()
    before=q6.digest(net)
    assert before==read(Path(os.environ['R6'])/'checks/inputs.json')['expected_model_digest']
    return net,before

@torch.inference_mode()
def run(ds):
    tr,te,suff,M=inputs(ds)
    src=q6.patches(ds)
    net,before=getnet(ds)
    q6.check(net,src['pretrained'],14)
    u,ix,rec=make_contexts(ds,net,tr,suff)
    p,diag,select=exact(net,tr,src['original12'],src['pretrained'],M)
    patches={'base12':src['original12'],'base14':src['subtract14'],'jac12':p}
    for label,v in list(patches.items()):
        a={k:w.clone()for k,w in v.items()}
        a['up'][:]=torch.as_tensor(u)
        assert all(torch.equal(value,a[k])for k,value in v.items()if k!='up')
        assert all(torch.count_nonzero(a[k])==0 for k in ['bias','up_bias'])
        patches['trigger'+label]=a
    assert q6.digest(net)==before
    d=ROOT/'qbuild'/ds;d.mkdir(exist_ok=False,parents=True)
    arrays(d/'build.npz',train_rows=ix,u=u,**select)
    for k,v in patches.items():
        save_file({l:r.contiguous()for l,r in v.items()},str(d/(k+'.safetensors')))
    put(d/'ledger.json',dict(model=before,computed_without_grads=not torch.is_grad_enabled(),**rec,**diag,files={p.name:digest(p) for p in sorted(d.iterdir())}))
    table('qbuild_'+ds,[dict(data=ds,**rec,**diag)])
    summary((ds,rec,diag))
if __name__=='__main__':run(sys.argv[1])
