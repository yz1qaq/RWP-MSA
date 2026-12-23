"""Contrast attribution inside the same programmed FFN and effects over the vocabulary.
The pretraining model has no side inputs. Compare like-for-like candidates after writing."""
from bank8 import *
import budget4 as b
from lib4 import AX,out4
from anchor8 import NAMES
from decoder8 import masked
from numpy.polynomial.legendre import leggauss
def choice(a):
    # Deterministic within-block circular donor on training data, up to 512 eligible clips.
    group=a.tr['block']
    order=np.arange(len(group));gen=rng('attr/'+a.key)
    for k in np.unique(group):
        z=gen.permutation(np.flatnonzero(group==k))
        order[z]=np.roll(z,1)
    keep=gen.permutation(np.flatnonzero(order!=np.arange(len(order))))[:512]
    assert len(keep)==512 and np.all(group[keep]==group[order[keep]])
    return keep,order[keep]

def states(a,h,av,p):
    n=m.n;I,O,L=n.modules(a.net)
    v=I(h)
    v[:,p['positions'].tolist()]+=n.as32(av,a.net)@p['avRows'].to(h).T
    z=n.F.gelu(v)
    return z,h+O(z)
def attrib(a,p,idx,don):
    """Gauss-Legendre integration along the straight segment in post-GELU activations."""
    n=m.n
    b=n.as32(a.M['B'],a.net)
    h=n.as32(a.ft['pre'][idx],a.net)
    L=n.modules(a.net)[-1]
    av=m.pe.extra(a.tr,'tav')[idx]
    q=p['positions'].tolist()
    W=p['W2'].to(h)
    nodes,weights=leggauss(8)
    imps=[];comp=[]
    with n.written(a.net,p):
        z,x=states(a,h,av,p)
        for key in ['a','v']:
            side=np.c_[a.tr['a'][don if key=='a'else idx],a.tr['v'][don if key=='v'else idx]]
            a0,y=states(a,h,side,p)
            delta=z-a0
            assert int(torch.count_nonzero(delta))==int(torch.count_nonzero(delta[:,q]))
            exact=(n.lm(a.net,L(x),a.ix)-n.lm(a.net,L(y),a.ix))@b
            J=0.
            for t,w in zip((nodes+1)/2,weights/2):
                J+=w*(masked(a.net,a.ix,a.M['B'],y+t*(x-y))@W)
            at=J*delta[:,q][:,None,:]
            comp.append((at.sum(2)-exact).cpu().numpy())
            imps.append(at.cpu().numpy())
    return np.concatenate(imps,axis=1),np.concatenate(comp,axis=1)
def channel(a,log):
    b=a.M['B']
    c=log.astype(float)
    return np.concatenate([(c[0]-c[1:13])@b,(c[0]-c[13:25])@b],axis=-1)[:,a.ok]
def anchor(a,patch,center):
    return m.logits(a,patch,av=center)[a.ok].astype('f8')@a.M['B']
def compare(a,p,pr,ct,op,pre,base,j,goal):
    curr=e.score(a,pr,p)
    after=channel(a,curr)
    diff=after-pre
    diff[:,:,j]=after[:,:,j]
    resp=100*rms(diff,(0,1))/rms(pre,(0,1))
    text=100*rms(anchor(a,p,ct)-base,0)/rms(base,0)
    return dict(E4=resp.max(),target=resp[j],collateral=np.delete(resp,j).max(),anchor=max(text),E6=max(resp.max(),text.max()),mismatch=int((curr[0].argmax(1)!=goal).sum())),curr[0]
def restore(a):
    idx,don=choice(a)
    ct=np.broadcast_to(m.pe.extra(a.tr,'tav').astype(float).mean(0).astype('f4'),m.pe.extra(a.te,'tav').shape).copy()
    d=ROOT/'attrib'/a.key
    arrays(d/'fixed.npz',idx=idx,donor=don,ordered=a.tr['idx'][idx],donor_ids=a.tr['idx'][don])
    arr=e.make_data(a)
    rows=[]
    for name in NAMES:
        s=d/(name+'.npz')
        p=b.getpatch(a.key,name)
        old=m.pe.backup(a.net,p['positions'])
        base=out4/'budget'/a.key/name
        r=load(base/'decisions.npz');t=load(base/'sums.npz')
        sel=t['restore'].astype(bool)
        at,err=attrib(a,p,idx,don)
        assert np.max(abs(err))<.001,abs(err).max()
        weights=rms(at,0)
        pre=channel(a,e.score(a,arr,p))
        anc=anchor(a,p,ct)
        assert (rms(pre,(0,1))>0).all()
        raw={}
        for j,key in enumerate(AX):
            rank=np.argsort(-weights[j],kind='stable')[:2]
            mask=np.isin(np.arange(sel.shape[1]),rank)
            sid=np.flatnonzero((sel==mask).all(1)).item()
            assigned=set(rank)=={4+2*j,5+2*j} if name=='dedicated_ridge'else None
            for mode in ['restore','zero']:
                if mode=='restore':q=m.ad.replace(p,old,rank.tolist())
                else:
                    q=m.shallow(p)
                    q['W2'][:,rank.tolist()]=0
                rec,val=compare(a,q,arr,ct,mode,pre,anc,j,r['ideal'][:,j])
                if mode=='restore':
                    assert abs(rec['E4']-r['candidate_E'][sid,j])<.005,(name,rec['E4'],r['candidate_E'][sid,j])
                    assert np.array_equal(val.argmax(1),r['actual'][:,sid])
                raw[mode+key]=val
                rows.append(dict(data=a.key,layout=name,axis=key,stage=mode,id=sid,top1=int(rank[0]+1),top2=int(rank[1]+1),written_pair=assigned,completeness=float(abs(err[:,j]).max()),IG_max=weights[j,rank[0]],IG_second=weights[j,rank[1]],**rec))
        arrays(s,attr=at,errs=err,weights=weights,positions=t['slots'],**raw)
        assert m.pe.is_back(a.net,old)
        summary((name,max(r['E6']for r in rows[-8:]),float(abs(err).max())))
    assert m.parameter_sha(a.net)==a.state
    table('attribution_'+a.key,rows)

def vocab(a):
    """Raw logit units. Separate common shifts and distributional changes over all non-label tokens."""
    n=m.n
    h,av,_=e.make_data(a)
    p=b.getpatch(a.key,'dedicated_ridge')
    old=m.pe.backup(a.net,p['positions'])
    L=n.modules(a.net)[-1]
    head=a.net.cls.predictions
    non=torch.arange(head.bias.numel(),device=h.device)
    non=non[~torch.isin(non,torch.tensor(a.ix,device=h.device))]
    def forward(q,s):
        with n.written(a.net,q):
            z,x=states(a,h[s],av[s],q)
            u=L(x)
            return head(u)
    partial={}
    for s in range(0,len(h),96):
        subset=slice(s,s+96)
        x=forward(p,subset)
        ext=x[:,non]
        for j,label in enumerate(AX):
            q=m.ad.replace(p,old,[4+j*2,5+j*2])
            y=forward(q,subset)
            b1=y[:,non]
            d=(b1-ext).double()
            raw=(y[:,a.ix]-x[:,a.ix]).double()
            center=d.mean(1,keepdim=True)
            vals=dict(labels=raw.square().mean(1).sqrt(),signed=((raw@torch.as_tensor(a.M['B'],device=h.device))[:,j%2]).abs(),off=d.square().mean(1).sqrt(),off_centered=(d-center).square().mean(1).sqrt(),off_max=d.abs().amax(1),shift=center[:,0],top_change=(b1.argmax(1)!=ext.argmax(1)),kl=(ext.softmax(1)*(ext.log_softmax(1)-b1.log_softmax(1))).sum(1))
            for k,v in vals.items():partial.setdefault(label+'_'+k,[]).append(v.cpu().numpy())
    values={k:np.concatenate(v)for k,v in partial.items()}
    rows=[]
    for label in AX:
        row=dict(data=a.key,axis=label,n=len(h),vocab=len(non),top_changed=values[label+'_top_change'].sum())
        for k,v in values.items():
            if k.startswith(label+'_') and not k.endswith('_change'):
                row.update({k[3:]+'_'+s:fn(v)for s,fn in [('mean',np.mean),('rms',rms),('p50',np.median),('p95',lambda x:np.quantile(x,.95)),('max',np.max)]})
        rows.append(row)
    assert m.pe.is_back(a.net,old) and m.parameter_sha(a.net)==a.state
    arrays(ROOT/'vocab'/(a.key+'.npz'),idx=a.te['idx'],sources=a.te['group'],**values)
    table('vocab_'+a.key,rows)
@torch.inference_mode()
def run(key,part='both'):
    a=dataset(key)
    if part in ('both','attr'):restore(a)
    if part in ('both','vocab'):vocab(a)
if __name__=='__main__':run(*sys.argv[1:])
