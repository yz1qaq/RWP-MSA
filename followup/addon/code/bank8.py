"""Dedicated frozen FFN writes, calibration and physical restoration. General label dimension."""
from common8 import *
import matched3 as m, enum3 as e, torch
from decoder8 import masked, ridge
from types import SimpleNamespace
from safetensors.torch import save_file,load_file

def dataset(key):
    profile()
    if key=='mosei':
        import program5
        a=program5.data(key)
    else:a=m.inputs(key)
    assert len(a.M["slots"])==12 and len(a.order)==12
    return a

def bank(M,scale=4.,weight=.5,TV=False):
    """Use existing physical patch compiler and separate slots for different inputs."""
    r=M["B"].shape[1]
    if TV:
        rows={}
        for k in ['t','a','v','tv']:
            rows[k]=M[k]*(1. if k in ('t','tv') else weight)
        assert len(M['slots'])==8*r
    else:
        rows=m.pe.pick(M,"tav","tav",weight,weight)
        assert len(M['slots'])==6*r
    pieces=[]
    for i,k in enumerate(rows):
        signals={u:w if k==u else 0*w for u,w in rows.items()}
        if TV:
            v=signals['v'];t=signals.pop('tv')
            signals['v']=np.vstack([v[:-1],t[:-1],v[-1]+t[-1]])
        ids=M["slots"][2*r*i:2*r*(i+1)].tolist()
        pieces.append(m.n.write(ids,M["V"],M["old"],signals,M["B"],M["G"],scale=scale,compensate=k=='t'))
    return {k:torch.cat([p[k]for p in pieces],dim=int(k=="W2"))for k in pieces[0]}

def calibrated_states(a,M,n=512,scale=4.,weight=.5,other=None):
    idx=m.n.centerall("host",len(a.tr["y"]))[:n]
    p=bank(M,scale,weight,other is not None)
    old=m.pe.backup(a.net,p["positions"])
    txt=m.ad.replace(p,old,list(range(M["B"].shape[1]*2,len(p["positions"]))))
    av=m.pe.extra(m.part(a.tr,idx),"tav")
    if other is not None:av=np.c_[av,other[idx]].astype('f4')
    x=torch.cat([m.fc.installed_states(a.net,a.ft['pre'][idx],av,q)for q in (txt,p)])
    assert m.pe.is_back(a.net,old)
    return x

def jacob(a,x,M,method):
    if method=='fd':return m.fc.probes(a.net,a.ix,M,x)
    assert method in ['exact','exact64']
    dtype=torch.float32 if method=='exact'else torch.float64
    return masked(a.net,a.ix,M["B"],x,dtype).cpu().numpy().astype('f8')

def calibrate(a,M,n=512,scale=4.,weight=.5,penalty=.001,method='exact',other=None):
    x=calibrated_states(a,M,n,scale,weight,other)
    A=jacob(a,x,M,method)
    V=ridge(A,M['V'],penalty)
    return dict(M,V=V),A

def head_targets(a,M,weight=.5):
    t=m.n.ev(a.fe['pre'],M['t'])
    av=np.stack([m.n.ev(a.te[k],M[k])*weight for k in ['a','v']])
    return t,av

def evaluate(a,M,scale=4.,weight=.5,do_native=False,opt=None):
    B=M['B'];k=B.shape[1]
    p=bank(M,scale,weight)if opt is None else opt
    old=m.pe.backup(a.net,p['positions'])
    arr=e.make_data(a)
    mean=m.pe.extra(a.tr,'tav').astype(float).mean(0).astype('f4')
    center=np.broadcast_to(mean,arr[1].shape).copy()
    pred={};scores={};anchors={};errs=[];native=[]
    def get(name,q):
        v=e.score(a,arr,q)
        if do_native:
            native.append(dict(restore=name,**check_patch(a,q,v[0],arr[1],17)))
        scores[name]=v
        pred[name]=v[0].astype('f8')/scale
        anchors[name]=m.logits(a,q,av=center).astype('f8')@B
        assert m.pe.is_back(a.net,old)
        return np.concatenate([(v[0].astype(float)-v[1:13])@B,(v[0].astype(float)-v[13:25])@B],axis=-1)[:,a.ok]
    T,av=head_targets(a,M,weight)
    ref=T+av[0]+av[1]
    y=a.te['y']
    before=get('full',p);root=rms(before,(0,1))
    f1,acc=score(y,pred['full']); ef,ea=score(y,ref)
    same=pred['full'].argmax(1)==ref.argmax(1)
    cen=rms(anchors['full'][a.ok],0)
    proj=av@B
    for j in range(k*2):
        what=('A','V')[j//k]+('PN'[j%k] if k==2 else str(1+j%k))
        q=m.ad.replace(p,old,[2*(j+k),2*(j+k)+1])
        after=get(what,q)
        delta=after-before
        delta[:,:,j]=after[:,:,j]
        er=rms(delta,(0,1))
        ideal=pred['full']-proj[j//k,:,j%k,None]*B[None,:,j%k]
        wrong=int(np.sum(ideal.argmax(1)!=pred[what].argmax(1)))
        anchor_delta=rms(anchors[what][a.ok]-anchors['full'][a.ok],0)
        values=[ratio(num,den)for num,den in zip(er,root)]
        protected=[ratio(num,den)for num,den in zip(anchor_delta,cen)]
        collateral=max(values)if None not in values else None
        text=max(protected)if None not in protected else None
        errs.append(dict(action=what,reference=root[j],E=collateral,baseline=text,guard=max(collateral,text)if None not in (collateral,text)else None,removed=values[j],disagreements=wrong,
                        **{'response_'+str(i):e for i,e in enumerate(values)}))
    def worst(key):
        vals=[q[key]for q in errs]
        return max(vals)if None not in vals else None
    rec=dict(n=len(y),movable=int(a.ok.sum()),labels=B.shape[0],units=len(p['positions']),macro=f1,accuracy=acc,external_f1=ef,external_acc=ea,match=100*same.mean(),different=int((~same).sum()),min_response=float(root.min()),emax=worst('E'),text_max=worst('baseline'),eplus=worst('guard'),ideal_misses=sum(q['disagreements']for q in errs),ideal_checks=len(y)*len(errs),rule_rms=rms((pred['full']-ref)@B),native_checked=sum(t['native_n']for t in native),native_changes=sum(t['native_changes']for t in native),native_max=max([t['native_max_abs'] for t in native],default=None))
    return rec,errs,dict(**scores,**{'zero_'+s:t for s,t in anchors.items()},external=ref,external_av=av,idx=a.te['idx'],group=a.te['group'],y=y,B=B,order=a.order,eligible=a.ok),p,native

def archive(a,folder,mats,p,raw,native):
    folder.mkdir(parents=True,exist_ok=True)
    save_file({k:v.detach().cpu().contiguous() for k,v in p.items()},str(folder/'patch.safetensors'))
    old=m.pe.backup(a.net,p['positions'])
    save_file(old,str(folder/'original.safetensors'))
    assert all(torch.equal(x,load_file(str(folder/'patch.safetensors'))[k])for k,x in p.items())
    arrays(folder/'coeff.npz',**mats)
    arrays(folder/'out.npz',**raw)
    put(folder/'ledger.json',dict(state=a.state,native=native,files={q.name:digest(q)for q in sorted(folder.iterdir())if q.is_file()}))
