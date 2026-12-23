"""An extra pair per text-by-vision contrast, with factorial interventions.
These are recomputed side features, not interactions learned by the encoder."""
from bank8 import *
def pca(x,y):
    s=x.astype('f8')
    center=s.mean(0);s=s-center
    _,q=np.linalg.eigh(s.T@s)
    p=q[:,-8:][:,::-1]
    p*=np.sign(p[np.argmax(abs(p),axis=0),np.arange(8)])
    return s@p,(y-center)@p,dict(center=center,axes=p)
def outer(t,v):
    return (t[:,:,None]*v[:,None,:]).reshape(len(v),-1).astype('f4')

def config(a):
    t,te,T=pca(a.ft['pre'],a.fe['pre'])
    v,ve,V=pca(a.tr['v'],a.te['v'])
    more=outer(t,v)
    pred=m.n.ev(a.ft['pre'],a.M['t'])+sum(.5*m.n.ev(a.tr[j],a.M[j])for j in 'av')
    resid=np.eye(3)[a.tr['y']]-pred
    coef=m.n.matfit(more,resid,1.,True)
    coef[-1]-=resid.mean(0)
    B=m.ad.routed_mat(a.M,a.net,a.tr,a.ft,3,'tavx')
    assert np.array_equal(B['slots'][:12],a.M['slots'])
    M,J=calibrate(a,dict(B,tv=coef),other=more)
    return M,te,ve,dict(J=J,tmu=T['center'],Vmu=V['center'],tx=T['axes'],vx=V['axes'])

def bundle(a,te,ve,M):
    idx=np.arange(len(te))
    maps=[(idx,idx)]
    for k,qt in enumerate(a.order):
        qv=a.order[(k+1)%len(a.order)]
        maps.extend([(qt,idx),(idx,qv),(qt,qv)])
    xs=[];av=[];ex=[];term=[]
    for it,iv in maps:
        f=a.fe['pre'][it]
        v=a.te['v'][iv]
        z=outer(te[it],ve[iv])
        lin=m.n.ev(f,M['t'])+.5*(m.n.ev(v,M['v'])+m.n.ev(a.te['a'],M['a']))
        xs.append(f);av.append(np.c_[a.te['a'],v,z])
        ex.append(lin);term.append(m.n.ev(z,M['tv']))
    return np.stack(xs),np.stack(av).astype('f4'),np.stack(ex),np.stack(term)
def factor(full):
    """Difference-in-differences, in the fixed two-dimensional contrast basis."""
    return full[0]-full[1::3]-full[2::3]+full[3::3]
def compare(x,keep):
    return rms(x[:,keep],(0,1))
def paired_group(y,g,p,w,tag):
    _,z=np.unique(g,return_inverse=True)
    n=z.max()+1
    if n<2:raise ValueError
    rec=rng('interaction/'+tag).multinomial(n,np.ones(n)/n,size=5000)
    def draw(pr):
        cm=np.bincount(z*9+3*y+pr.argmax(1),minlength=n*9).reshape(n,9)
        total=(rec@cm).reshape(len(rec),3,3)
        tp=np.diagonal(total,axis1=1,axis2=2)
        return np.column_stack((200*(tp/np.maximum(total.sum(1)+total.sum(2),1)).mean(1),100*tp.sum(1)/total.sum((1,2))))
    return [*ci((draw(p)-draw(w))[:,0]),*ci((draw(p)-draw(w))[:,1])]
@torch.inference_mode()
def run(key):
    a=dataset(key)
    u=load(m.ofile(a.key,'meta'))
    assert np.array_equal(u['idx'],a.te['idx'])
    conflict=(u['humanT']*u['humanV']<0)&(abs(u['humanV'])<=1.0001)
    assert conflict.sum()==123,conflict.sum()
    M,te,ve,details=config(a)
    basic,_=calibrate(a,a.M)
    p=bank(M,TV=True)
    old=m.pe.backup(a.net,p['positions'])
    x,bund,lin,tv=bundle(a,te,ve,M)
    B=M['B'];ok=a.ok;y=a.te['y']
    actions={'additive':(bank(basic),[0,1]),'full':(p,[]),'P':(m.ad.replace(p,old,[12,13]),[0]),'N':(m.ad.replace(p,old,[14,15]),[1]),'both':(m.ad.replace(p,old,[12,13,14,15]),[0,1]),'off_slots':(m.ad.replace(p,old,[4,5,6,7]),[])}
    metrics=[];checks=[];rows=[]
    d=ROOT/'interaction'/key
    raw={};ref={}
    for name,(patch,sel) in actions.items():
        av=bund if name!='additive'else bund[:,:,:-64]
        q=np.stack([m.logits(a,patch,h=xx,av=ff)for xx,ff in zip(x,av)])
        record=check_patch(a,patch,q[0],av[0],17)
        checks.append(dict(name=name,**record))
        val=q.astype('f8')/4
        term=tv@B
        term[:,:,sel]=0
        ext=lin+term@B.T
        if name=='off_slots':ext=ext-.5*m.n.ev(a.te['a'],M['a'])[None]
        gold_tv=(tv@B)[0]
        removal=gold_tv.copy()
        removal[:,[j for j in [0,1]if j not in sel]]=0
        raw[name]=q
        ref[name]=ext
        ide=val[0] if name=='additive'else raw['full'][0].astype('f8')/4-removal@B.T
        if name=='off_slots':ide-=.5*m.n.ev(a.te['a'],M['a'])
        for subset,mask in [('all',np.ones(len(y),bool)),('conflict',conflict)]:
            s=val[0][mask];z=y[mask]
            f1,acc=score(z,s);ef,ea=score(z,ext[0,mask])
            gain=paired_group(z,a.te['group'][mask],s,raw['additive'][0,mask],subset)
            metrics.append(dict(arm=name,subset=subset,n=len(z),groups=len(np.unique(a.te['group'][mask])),F1=f1,acc=acc,external_F1=ef,external_acc=ea,match=100*np.mean(s.argmax(1)==ext[0,mask].argmax(1)),ideal_diff=int(np.sum(s.argmax(1)!=ide[mask].argmax(1))),delta_F1_lo=gain[0],delta_F1_hi=gain[1],delta_acc_lo=gain[2],delta_acc_hi=gain[3]))
        summary((name,f1,acc))
        assert m.pe.is_back(a.net,old)
        assert m.parameter_sha(a.net)==a.state
    original=factor(raw['full'].astype('f8')/4@B)
    denom=compare(original,ok)
    for name,(patch,sel) in actions.items():
        curr=raw[name].astype('f8')/4@B
        diff=factor(curr)
        resid=compare(diff,ok)
        delta=compare(diff-original,ok)
        want=factor(ref[name]@B)
        base=raw['full'].astype('f8')/4@B
        ideal=base+(ref[name]-ref['full'])@B
        test=curr-ideal
        for j in range(2):
            denom1=rms((ideal[0]-ideal[1::3])[:,ok,j])
            denom2=rms((ideal[0]-ideal[2::3])[:,ok,j])
            rows.append(dict(arm=name,axis='PN'[j],removed=int(j in sel),ref_rms=denom[j],rms=resid[j],unwanted_pct=100*resid[j]/denom[j],shift_pct=100*delta[j]/denom[j],objective=100*(resid[j] if j in sel else delta[j])/denom[j],interaction_reference_rms=compare(want,ok)[j],ref_error=compare(diff-want,ok)[j],main_text_error=100*rms((test[0]-test[1::3])[:,ok,j])/denom1,main_visual_error=100*rms((test[0]-test[2::3])[:,ok,j])/denom2))

    archive(a,d,M,p,dict(raw,y=y,conflict=conflict,idx=a.te['idx'],group=a.te['group'],order=a.order,B=B,eligible=ok,lin=lin,tv=tv),checks)
    for name,(patch,_) in actions.items():save_file({k:v.contiguous()for k,v in patch.items()},str(d/(name+'.safetensors')))
    arrays(d/'extra.npz',**details)
    table('interaction_effects',rows)
    table('interaction_scores',metrics)
    table('interaction_native',checks)
if __name__=='__main__':run(sys.argv[1])
