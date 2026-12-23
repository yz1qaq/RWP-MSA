"""Pretrained site stress test using the same coefficients at every site and no refitting."""
from physical10 import *
import inputs6
from contextlib import nullcontext

def off_task(a,loc):
    lang=a.lang
    assert lang in ['en','zh']
    raw=Path(os.environ['RUN_BASE'])/'base/data'/('preserve_'+lang+'.json')
    assert digest(raw)==inputs6.INPUT[lang]
    texts=read(raw)[128:]
    assert len(texts)==640
    rows,ctx=m.n.counterexamples(a.net,a.t,texts)
    assert len(rows)==640
    arrays(loc/'ordinary.npz',state=rows)
    put(loc/'pool.json',dict(sha256=digest(raw),lang=lang,offset=128,rows=len(rows),seed=1007))
    return m.n.as32(rows,a.net)

def candidates(a,loc):
    take=m.n.centerall('host',len(a.tr['y']))
    h=m.n.as32(a.ft['pre'][take],a.net)
    I,O,L=m.n.modules(a.net)
    importance=m.n.F.gelu(I(h)).square().mean(0).sqrt()*O.weight.norm(dim=0)
    rank=importance.argsort().cpu().numpy()
    assert len(rank)==3072 and np.array_equal(rank[:12],a.M['slots'])
    arrays(loc/'train.npz',idx=a.tr['idx'][take],score=importance.cpu().numpy(),rank=rank)
    for name,start in (('low',0),('middle',len(rank)//2-6),('p90',round(.9*len(rank))-6),('top',len(rank)-12)):
        yield name,rank[start:start+12].copy()

def zero_out(p,ix):
    result=copy_patch(p)
    result['W2'][:,ix]=0.
    return result

def audit_tokens(a,h,av,ops,task):
    n=m.n
    I,O,L=n.modules(a.net)
    head=a.net.cls.predictions
    non=torch.arange(head.bias.numel(),device=h.device)
    if task:non=non[~torch.isin(non,torch.as_tensor(a.ix,device=h.device))]
    out={}
    def add(k,val):out.setdefault(k,[]).append(val.cpu().numpy())
    def word(q,s):
        with (nullcontext() if q is None else n.written(a.net,q)):
            if q is None:before=h[s]+O(n.F.gelu(I(h[s])))
            else:_,before=states(a,h[s],av[s],q)
            return head(L(before))[:,non]
    for i in range(0,len(h),96):
        sl=slice(i,i+96)
        orig=word(None,sl)
        active=word(ops['full'],sl)
        for name,q in ops.items():
            curr=word(q,sl)
            if name=='rollback':
                assert torch.equal(curr,orig)
                assert torch.equal(curr.view(torch.int32),orig.view(torch.int32))
            add(name+'_arg',non[curr.argmax(1)])
            for label,ref in (('pre',orig),('active',active)):
                diff=curr.double()-ref.double()
                add(name+'_'+label+'_max',diff.abs().amax(1))
                add(name+'_'+label+'_mse',diff.square().mean(1))
                add(name+'_'+label+'_flip',curr.argmax(1)!=ref.argmax(1))
        add('original_arg',non[orig.argmax(1)])
    return {k:np.concatenate(v)for k,v in out.items()}

def study(a,src,loc):
    p,old,pr,ref,met=setup(a,src)
    seal_meta(a,loc,src,met)
    masked=off_task(a,loc)
    pr_av=np.zeros((len(masked),pr[1].shape[1]),dtype='f4')
    audits=[]
    for label,ids in candidates(a,loc):
        z=copy_patch(p)
        z['positions']=torch.as_tensor(ids)
        old=m.pe.backup(a.net,z['positions'])
        restore=m.ad.replace(z,old,[8,9])
        quiet=zero_out(z,[8,9])
        slots=list(range(12))
        rollback=m.ad.replace(z,old,slots)
        mute=zero_out(z,slots)
        for k in old:assert torch.equal(old[k],rollback[k])
        assert not torch.any(rollback['avRows'])
        operations=dict(full=z,restore=restore,zero=quiet,rollback=rollback,mute=mute)
        folder=loc/label
        folder.mkdir()
        save_file(z,str(folder/'patch.safetensors'))
        save_file(old,str(folder/'original.safetensors'))
        scores={}
        for key,q in operations.items():
            if key in ('full','restore','zero'):
                x=full(a,pr,q)
                audits.append(dict(site=label,act=key,**check_patch(a,q,x[0],pr[1],11)))
                scores[key]=x
                if label=='low' and key!='zero':assert np.array_equal(x,ref['full' if key=='full' else 'VP'])
            else:scores[key]=m.logits(a,q)
            assert m.pe.is_back(a.net,old)
        arrays(folder/'scores.npz',**scores,arguments=arguments(a,z,pr))
        arrays(folder/'ordinary.npz',**audit_tokens(a,masked,pr_av,operations,False))
        arrays(folder/'nonlabel.npz',**audit_tokens(a,pr[0],pr[1],operations,True))
        assert m.pe.is_back(a.net,old)
        print(a.key,a.fold,label,"all scored",len(masked),len(a.ok),flush=True)
    seal_end(a,loc,audits)
