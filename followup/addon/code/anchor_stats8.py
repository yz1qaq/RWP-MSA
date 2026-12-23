"""Bootstrap the minimum anew. All 793 candidates are retained for each twelve-unit layout."""
from common8 import *
from budget_stats4 import blocks,scores
from lib4 import AX,out4
from anchor8 import NAMES

def mapping(key):
    base=out4/'budget'/key
    src=load(base/'sources.npz')
    w=src['draws'].astype('f8')
    assert len(w)==5000 and (w.sum(1)==len(src['source'])).all()
    w=np.vstack([np.ones(w.shape[1]),w])
    allout=[];traps=[];checks=[];mixtures={}; candidates=[]
    kinds=['four','anchor']+(['swap'] if key!='crema' else [])
    if key=='crema':
        # All actors read the same text in each fixed block. A hidden-state rounding
        # difference must not be treated as variation in content.
        z=load(Path(os.environ['R'])/'cache/crema.npz')
        ix=z['split']=='test'
        assert all(len(np.unique(z['text'][ix][z['block'][ix]==k]))==1 for k in np.unique(z['block'][ix]))
    for name in NAMES:
        tic=time.monotonic()
        folder=base/name
        raw=ROOT/'anchors'/key/(name+'.npz')
        stamp=read(raw.with_suffix('.json'))
        assert stamp['sha']==digest(raw)and stamp['source_sha']==digest(folder/'sums.npz')
        data=load(raw)
        z=load(folder/'sums.npz');lab=load(folder/'decisions.npz')
        old=load(folder/'bootstrap.npz')
        mask=z['restore'];sizes=mask.sum(1)
        G=np.searchsorted(src['source'],z['groups'])
        assert (src['source'][G]==z['groups']).all()
        assert np.array_equal(data['groups'],z['groups']) and np.array_equal(data['restore'],mask)
        assert not stamp['changes']
        ns=len(mask)
        v=np.ascontiguousarray(z['sums'].transpose(1,0,2,3).reshape(len(G),-1))
        u=np.ascontiguousarray(data['sums'].transpose(1,0,2).reshape(len(G),-1))
        err=lab['decision_by_source'].reshape(w.shape[1],-1)
        cols=[(lim,ids) for lim,ids in blocks(mask) if lim in ('1','2','4','exact2')]
        stats={k+'_'+lim:np.empty((len(w),4,4))for k in kinds for lim,ii in cols}
        if name=='dedicated_ridge':
            fixed=[np.flatnonzero((mask[:,[4+2*j,5+2*j]].sum(1)==2)&(sizes==2)).item()for j in range(4)]
            runner={k:np.empty((len(w),4))for k in kinds}
        for i in range(0,len(w),80):
            b=w[i:i+80];q=b[:,G];L=len(b)
            prior=scores((q@v).reshape(L,ns,4,2),q@z['den'])
            nrm=q@data['den']
            assert np.all(nrm[:,:2]>0)
            if key!='crema':assert np.all(nrm[:,2:]>1e-8)
            add=100*np.sqrt(np.maximum(0,(q@u).reshape(L,ns,4))/np.maximum(nrm[:,None],1e-20))
            mat=dict(four=prior,anchor=np.maximum(prior,add[:,:,:2].max(2,keepdims=True)))
            if key!='crema':mat['swap']=np.maximum(prior,add[:,:,2:].max(2,keepdims=True))
            disagreement=(b@err).reshape(L,ns,4)*100/(b@lab["source_counts"])[:,None,None]
            ix=np.arange(L)[:,None];ax=np.arange(4)
            for k,s in mat.items():
                for lim,keep in cols:
                    ids=keep[np.argmin(s[:,keep],axis=1)]
                    sub=stats[k+'_'+lim][i:i+L]
                    sub[:]=np.stack([s[ix,ids,ax],disagreement[ix,ids,ax],sizes[ids],ids],-1)
                    if k=='four':assert abs(old[lim][i:i+L]-sub).max()<1e-8
                if name=='dedicated_ridge':
                    for j,idx in enumerate(fixed):
                        competitor=np.min(s[:,np.arange(ns)!=idx,j],1)
                        runner[k][i:i+L,j]=competitor-s[:,idx,j]
            if i==0:
                first={k:s[0].copy()for k,s in mat.items()}
                tx=add[0].copy()
                assert np.allclose(first['four'],lab['candidate_E'],atol=1e-8,rtol=0)
                assert np.allclose(disagreement[0],lab['candidate_mismatch'],atol=1e-8,rtol=0)
        def desc(c,j):
            return dict(index=c,units=int(sizes[c]),slot_ids='+'.join(str(n+1)for n in z['slots'][mask[c]]),
                E4=first['four'][c,j],E6=first['anchor'][c,j],P_anchor=tx[c,0],N_anchor=tx[c,1],
                P_swap=tx[c,2] if key!='crema' else None,N_swap=tx[c,3]if key!='crema' else None,
                E_swap=first['swap'][c,j]if key!='crema'else None,
                different=int((lab['actual'][:,c]!=lab['ideal'][:,j]).sum()),decision=lab['candidate_mismatch'][c,j])
        for j,action in enumerate(AX):
            if name=='dedicated_ridge':
                for extra,ids in [('named',[]),('plus_TP',[0,1]),('plus_TN',[2,3])]:
                    mark=mask[fixed[j]].copy()
                    mark[ids]=True
                    index=np.flatnonzero(np.all(mask==mark,1)).item()
                    traps.append(dict(data=key,action=action,operation=extra,**desc(index,j),**{k+'_wins':int(np.sum(stats[k+'_4'][1:,j,3]==index))for k in kinds}))
                for k in kinds:
                    r=runner[k][:,j];lo,hi=ci(r[1:]);q=stats[k+'_4'][1:,j,3].astype(int)
                    checks.append(dict(data=key,operation=action,criterion=k,assigned=fixed[j],wins=int(np.sum(q==fixed[j])),strict_wins=int(np.sum(r[1:]>0)),ties=int(np.sum(r[1:]==0)),text_selected=int(np.sum(mask[q,:4].any(1))),gap=r[0],low=lo,high=hi))
        def addrow(layout,method,limit,v):
            for j,action in enumerate(AX):
                y=v[:,j]
                lo,hi=ci(y[1:,0]);dl,dh=ci(y[1:,1]);u=int(y[0,3])
                rec={} if layout=='median' else dict(selected=int((y[1:,3]==u).sum()),**{k:value for k,value in desc(u,j).items() if k not in ('decision','units')})
                allout.append(dict(data=key,layout=layout,criterion=method,limit=limit,action=action,error=y[0,0],low=lo,high=hi,decision=y[0,1],d_low=dl,d_high=dh,units=y[0,2],**rec))
        for k in kinds:
            for lim,ids in cols:
                x=stats[k+'_'+lim];addrow(name,k,lim,x)
                if name.startswith('own'):mixtures.setdefault((k,lim),[]).append(x.copy())
        filename=ROOT/'anchor_boot'/key/(name+'.npz')
        keep=stats.copy()
        if name=='dedicated_ridge':keep.update({'gap_'+k:v for k,v in runner.items()})
        keep.update({'point_'+k:v for k,v in first.items()})
        keep['text_errors']=tx if key!='crema'else tx[:,:2]
        if filename.exists():
            q=load(filename)
            assert set(q)==set(keep)and all(np.array_equal(q[k],x)for k,x in keep.items())
        else: arrays(filename,**keep)
        summary((key,name,'checked',ns,round(time.monotonic()-tic,2)))
    for (k,lim),z in mixtures.items():
        assert len(z)==10
        addrow('median',k,lim,np.median(np.stack(z),0))
    for tag,rs in [('opt',allout),('traps',traps),('wins',checks)]:table('anchor_'+tag+'_'+key,rs)
    print('PASS',key)
if __name__=='__main__':mapping(sys.argv[1])
