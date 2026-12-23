"""Exhaustive dedicated diagnostic on analytic patches. Retain all candidate logits locally."""
from matrix8 import *
import shutil
AXES=list(AX)
def group(g,x):
    vals=x.reshape(len(g),-1)
    out=np.zeros((g.max()+1,vals.shape[1]),dtype=float)
    np.add.at(out,g,vals)
    return out
def calculation(key):
    a=dataset(key)
    base=ROOT/'matrix'/key/'0'
    dir=ROOT/'search'/key
    dir.mkdir(parents=True,exist_ok=True)
    z=load(base/'test/test.npz')
    p=load_file(str(base/'fit/dedicated.safetensors'))
    old=m.pe.backup(a.net,p['positions'])
    assert np.array_equal(z['idx'],a.te['idx'])
    arr=e.make_data(a)
    donor=a.order.astype('i8')
    inverse=donor.argsort(1)
    assert np.array_equal(np.sort(donor,1),np.broadcast_to(np.arange(len(a.ok)),donor.shape))
    assert np.all(a.te['block'][donor]==a.te['block'])
    if key=='crema':assert np.all(a.te['text'][donor]==a.te['text'][None])
    avg=m.pe.extra(a.tr,'tav').astype(float).mean(0).astype('f4')
    center=np.broadcast_to(avg,arr[1].shape).copy()
    rev=arr[0],arr[1],m.n.as32(arr[1][inverse],a.net)
    def scores(patch):
        return np.concatenate((e.score(a,arr,patch),m.logits(a,patch,av=center)[None],e.score(a,rev,patch)[np.arange(len(donor))[:,None],donor]),axis=0)
    def signals(v):
        ref=np.broadcast_to(v[25].astype(float)@BASIS,(12,len(a.ok),2))
        other=(v[0].astype(float)-v[26:])@BASIS
        return np.concatenate((dresp(v[:25]),ref,other),-1)[:,a.ok]
    full=scores(p)
    prev=load(base/'test/dedicated.npz')
    assert np.array_equal(full[:26],prev['full'])
    ideal=(full[0].astype(float)[None]/4-z['ideal_delta']).argmax(2).T
    gen=load(base.parent/'paired/bootstrap.npz')
    g=gen['g'][a.ok]
    w=gen['w']
    by,ix=np.unique(g,return_inverse=True)
    assert len(by)==len(np.unique(a.te['group'][a.ok]))
    F=signals(full)
    den=group(ix,(F**2).mean(0))
    totals=[c for n in (2,1,3,4)for c in combinations(range(12),n)]
    mask=np.zeros((len(totals),12),dtype=bool)
    for i,v in enumerate(totals):mask[i,list(v)]=True
    assert len(totals)==793
    losses=np.empty((len(mask),len(by),12))
    labels=np.empty((len(ideal),len(mask)),dtype='i1')
    assert shutil.disk_usage(WORK).free>9*1024**3
    f=dir/'candidate.npy'
    assert not f.exists()
    y=np.lib.format.open_memmap(f.with_suffix('.part.npy'),mode='w+',dtype='f4',shape=(len(mask),)+full.shape)
    for k,ids in enumerate(totals):
        patch=m.ad.replace(p,old,list(ids))
        v=scores(patch);y[k]=v
        labels[:,k]=v[0].argmax(1)
        s=signals(v)
        losses[k]=group(ix,np.c_[(s[:,:,:4]**2).mean(0),((s-F)**2).mean(0)])
        for j,u in enumerate(AXES):
            if list(ids)==[4+j*2,5+j*2]:assert np.array_equal(prev[u],v[:26])
        assert m.pe.is_back(a.net,old)
        if k%100==0:summary((a.key,'enumerated',k))
    assert np.isfinite(losses).all() and m.parameter_sha(a.net)==a.state
    y.flush();del y
    f.with_suffix('.part.npy').rename(f)
    arrays(dir/'sums.npz',losses=losses,full=full,by=by,den=den,labels=labels,ideal=ideal,mask=mask,positions=p['positions'].cpu().numpy(),g=gen['g'],eligible=a.ok,idx=z['idx'],order=donor)
    put(dir/'verified.json',dict(scores_sha256=digest(f),aggregates=digest(dir/'sums.npz'),patch=digest(base/'fit/dedicated.safetensors'),n=len(mask),state=a.state))
    summary((key,'scores complete'))
def aggregate(key):
    folder=ROOT/'search'/key
    assert digest(folder/'sums.npz')==read(folder/'verified.json')['aggregates']
    z=load(folder/'sums.npz')
    b=load(ROOT/'matrix'/key/'paired/bootstrap.npz')
    mask=z['mask'];L=len(mask)
    src=z['by']
    w=b['w'][:,src].astype(float)
    assert len(w)==5001 and (w[0]==1).all()
    design=z['losses'].transpose(1,0,2).reshape(len(src),-1).copy()
    active=['four','anchor']+(['swap']if key!='crema'else[])
    ref=z['den']
    selected=[np.flatnonzero((mask[:,[j*2+4,j*2+5]].sum(1)==2)&(mask.sum(1)==2)).item()for j in range(4)]
    schemes={'1':mask.sum(1)==1,'exact2':mask.sum(1)==2,'2':mask.sum(1)<=2,'4':mask.sum(1)<=4}
    record={(k,s):np.empty((len(w),4,3))for k in active for s in schemes}
    rr=np.empty((len(w),4,2))
    for i in range(0,len(w),64):
        u=w[i:i+64];n=len(u)
        den=u@ref
        assert den[:,:6].min()>0
        if key!='crema':assert den[:,6:].min()>1e-8
        y=(u@design).reshape(n,L,12)
        rem=100*np.sqrt(np.maximum(0,y[:,:,:4])/den[:,None,:4])
        col=100*np.sqrt(np.maximum(0,y[:,:,4:])/np.maximum(1e-30,den)[:,None])
        old=np.stack([np.where(np.arange(4)==j,rem,col[:,:,:4]).max(-1)for j in range(4)],-1)
        err=dict(four=old,anchor=np.maximum(old,col[:,:,4:6].max(-1,keepdims=True)),swap=np.maximum(old,col[:,:,6:8].max(-1,keepdims=True)))
        if i==0:
            run={k:v[0] for k,v in err.items()};txt=col[0,:,4:].copy()
        for k in active:
            vals=err[k]
            for s,allow in schemes.items():
                score=np.where(allow[None,:,None],vals,np.inf)
                choices=score.argmin(1)
                top=np.partition(score,1,1)[:,:2]
                record[k,s][i:i+n]=np.stack([choices,top[:,0],top[:,1]-top[:,0]],-1)
        for j,id in enumerate(selected):
            for h in (0,1):rr[i:i+n,j,h]=err[active[h]][:,id,j]
    rows=[];contrast=[];sets=[]
    for j,k in enumerate(AXES):
        count=(z['labels']!=z['ideal'][:,j,None]).sum(0)
        for o,inc in [('assigned',[]),('plusTP',[0,1]),('plusTN',[2,3])]:
            v=mask[selected[j]].copy();v[inc]=True
            ix=np.flatnonzero((mask==v).all(1)).item()
            contrast.append(dict(data=key,axis=k,extra=o,E4=run['four'][ix,j],E6=run['anchor'][ix,j],TP=txt[ix,0],TN=txt[ix,1],swap=run['swap'][ix,j]if key!='crema'else None,mismatch=count[ix],examples=len(z['idx'])))
        for n in active:
            for s in schemes:
                val=record[n,s][:,j];cand=val[:,0].astype(int)
                best=cand[0];named=selected[j]
                lo,hi=ci(val[1:,1])
                rows.append(dict(data=key,axis=k,criterion=n,size=s,chosen=best,assigned=named,n_units=mask[best].sum(),error=val[0,1],lower=lo,upper=hi,separation=val[0,2],wins=(cand[1:]==named).sum(),strict_wins=((cand[1:]==named)&(val[1:,2]>0)).sum(),ties=(val[1:,2]==0).sum(),text_selected=mask[cand[1:],:4].any(1).sum(),mismatch=count[best],n=len(z['idx'])))
    arrays(folder/'reselected.npz',**{k+'_'+s:v for (k,s),v in record.items()},assigned=rr)
    table('search_results_'+key,rows);table('search_contrast_'+key,contrast)
    summary((key,[(r['axis'],r['wins'],r['ties'])for r in rows if r['size']=='4'and r['criterion']=='anchor']))
@torch.inference_mode()
def main(key):
    if not (ROOT/'search'/key/'verified.json').exists():calculation(key)
    aggregate(key)
if __name__=='__main__':main(sys.argv[1])
