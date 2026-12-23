"""Rearrange saved BERT writes. Run only within the frozen R8 study environment."""
from matrix8 import *
from paired_units import assignment
from interpret8 import choice, attrib, states
import itertools
from pathlib import Path
import traceback
import sys

GRID=[0,10,25,50,75,100]
def variants():
    for i in GRID:
        yield 'V%03d'%i,0.,i/100.
    for i in GRID[1:]:
        yield 'B%03d'%i,i/100.,i/100.

def copy_patch(p):
    return {k:t.clone() for k,t in p.items()}

def move(p,u,v):
    """Preserve the gate and both signed sums. Only auxiliary polarity inputs and intercepts change."""
    out=copy_patch(p)
    if not (u or v):return out
    for field in ('b1','avRows'):
        vals=p[field].double()
        z=out[field]
        a,b=vals[4:6],vals[8:10]
        if field=='b1':
            # The common gate offset is the midpoint of each pair's two biases.
            off=a.mean(); offb=b.mean()
            assert torch.abs(off-offb)<3e-6
            add=v*(b-offb)-u*(a-off)
        else:add=v*b-u*a
        z[4:6]=a+add
        z[8:10]=b-add
        assert torch.allclose(z[4:6]+z[8:10],p[field][4:6]+p[field][8:10],rtol=1.e-6,atol=2e-6)
    assert torch.equal(p["W1"][4:6],p["W1"][8:10])
    assert torch.equal(p["W2"][:,4:6],p["W2"][:,8:10])
    return out

def arguments(a,p,pr):
    """Measure actual FFN arguments for the active clips before the readout."""
    h,av,bundle=pr
    pre=m.n.F.linear(h,p['W1'].to(h),p['b1'].to(h))+bundle[0]@p['avRows'].to(h).T
    return pre.cpu().numpy()

def setup(a,src):
    f=src/'fit';t=src/'test'
    known=read(f/'locked.json');check=read(t/'verified.json')
    assert check['fit']==digest(f/'locked.json') and known['state']==a.state
    for name in ('input.npz','dedicated.npz','dedicated.safetensors','rule.npz','old.safetensors'):
        assert digest(f/name)==known['files'][name]
    for name in ('test.npz','dedicated.npz'):
        assert digest(t/name)==check['files'][name]
    met=load(t/'test.npz')
    assert np.array_equal(a.te['idx'],met['idx']) and np.array_equal(a.order,met['order'])
    assert np.array_equal(a.ok,met['movable']) and np.array_equal(a.te['y'],met['y'])
    p=load_file(str(f/'dedicated.safetensors'))
    old=load_file(str(f/'old.safetensors'))
    assert m.pe.is_back(a.net,old)
    assert np.array_equal(a.M['slots'],p['positions'].numpy())
    train=load(f/'input.npz')
    assert np.array_equal(a.tr['idx'],train['train_ids'])
    assert len(np.intersect1d(met['idx'],train['train_ids']))==0
    pr=inputs(a)
    ref=load(t/'dedicated.npz')
    assert np.array_equal(full(a,pr,p),ref['full'])
    return p,old,pr,ref,met

def full(a,pr,patch):
    top=e.score(a,(pr[0],pr[1],pr[2][:25]),patch)
    center=m.logits(a,patch,av=pr[2][25].cpu().numpy())
    return np.concatenate([top,center[None]])

def seal_meta(a,loc,src,met):
    human=dict()
    for k in ('humanT','humanA','humanV'):
        if k in a.te:human[k]=a.te[k]
    arrays(loc/'meta.npz',**met,**human)
    put(loc/'source.json',dict(test=digest(src/'test/verified.json'),fit=digest(src/'fit/locked.json'),
                               original_state=a.state))

def seal_end(a,loc,audits):
    assert m.parameter_sha(a.net)==a.state
    put(loc/'verified.json',dict(state=a.state,native=audits,files={str(p.relative_to(loc)):digest(p) for p in loc.rglob('*')if p.is_file()}))

def grid(a,src,loc):
    p,old,pr,ref,met=setup(a,src)
    args=cv.fixed_train(a.tr,a.ft,a.M,a.key,a.ds,a.fold,a.tag)
    pm=SimpleNamespace(**{**vars(a),**args})
    train=load(src/'fit/input.npz')
    assert np.array_equal(pm.te['idx'],train['idx'])and np.array_equal(pm.order,train['order'])
    ptr=inputs(pm)
    idx,don=choice(a)
    seal_meta(a,loc,src,met)
    arrays(loc/'train.npz',selection=pm.te['idx'],order=pm.order,ig=a.tr['idx'][idx],donors=a.tr['idx'][don])
    prepared={}
    audits=[]
    for label,u,v in variants():
        q=move(p,u,v)
        fit=pair_search(pm,ptr,q)
        if label=='V000':
            prev=load(src/'fit/dedicated.npz')
            assert np.allclose(fit['relative'],prev['relative'],rtol=1e-7,atol=1e-8)
        sel,err=assignment(fit)
        at,check=attrib(a,q,idx,don)
        rank_score=rms(at,0)
        rank=np.argsort(-rank_score[[0,2]],axis=1,kind='stable')[:,:2]
        assert abs(check).max()<.001 and np.isfinite(at).all()
        choices=np.stack([*sel,rank])
        assert choices.shape==(3,2,2)
        assigned=loc/'selectors'/(label+'.npz')
        arrays(assigned,**fit,ig=rank_score,completeness=check,chosen=choices,errors=np.stack(err),u=u,v=v)
        save_file(q,str(assigned.with_suffix('.safetensors')))
        prepared[label]={'selection':digest(assigned),'weights':digest(assigned.with_suffix('.safetensors'))}
    put(loc/'fixed.json',prepared)
    lock=digest(loc/'fixed.json')
    for label,u,v in variants():
        path=loc/'selectors'/(label+'.npz')
        assert digest(loc/'fixed.json')==lock and digest(path)==prepared[label]['selection'] and digest(path.with_suffix('.safetensors'))==prepared[label]['weights']
        q=load_file(str(path.with_suffix('.safetensors')))
        desired=load(path)['chosen']
        scores=full(a,pr,q)
        if label=='V000':assert np.array_equal(ref['full'],scores)
        audits.append(dict(arm=label,act='full',**check_patch(a,q,scores[0],pr[1],11)))
        unique=np.unique(np.sort(desired.reshape(-1,2),axis=1),axis=0)
        post=[]
        for ij in unique:
            edited=m.ad.replace(q,old,ij.tolist())
            pred=full(a,pr,edited)
            assert m.pe.is_back(a.net,old)
            post.append(pred)
            if label=='V000':
                if tuple(ij)==(4,5):assert np.array_equal(pred,ref['AP'])
                if tuple(ij)==(8,9):assert np.array_equal(pred,ref['VP'])
            if np.array_equal(ij,np.sort(desired[1,1])):
                audits.append(dict(arm=label,act='intactVP',**check_patch(a,edited,pred[0],pr[1],11)))
        arrays(loc/(label+'.npz'),scores=scores,after=np.stack(post),pair=unique,arguments=arguments(a,q,pr))
        print(a.key,a.fold,label,'saved',len(unique),'physical selections',flush=True)
    seal_end(a,loc,audits)
