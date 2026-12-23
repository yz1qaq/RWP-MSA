"""Post hoc verification of paired signs, label controls and fold pooling using R10 archives."""
from report10 import *
from collections import defaultdict
def csvrows(f):
    with f.open()as h:return list(csv.DictReader(h))
def export(f,L):
    assert L
    with f.open('x',newline='')as h:
        w=csv.DictWriter(h,fieldnames=list(L[0]),lineterminator='\n')
        w.writeheader();w.writerows(L)

def extension(work,target,dest):
    dest.mkdir(exist_ok=False,parents=True)
    old={(r['key'],r['arm'],r['method']):r for r in csvrows(target/'transfer.csv')}
    cue={(r['key'],r['arm'],r['method']):r for r in csvrows(target/'cue.csv')}
    pooled=[];byfold=[];sign=[];rank=[]
    for key in KEYS:
        sub=work/'grid'/key
        dirs=[sub/str(i) for i in range(5 if key.endswith('5') else 1)]
        z=[load(d/'meta.npz') for d in dirs]
        old_sign={}
        if 'humanA'in z[0]:
            truth=cat([np.column_stack([m['humanA'],m['humanV']])for m in z])
            conflict=(np.abs(truth)<=1.0001).all(1)&(truth[:,0]*truth[:,1]<0)
            truth=np.sign(truth[conflict])
            external=cat([m['ideal_delta'][[0,2]]@B[:,0]for m in z],1).T
            external=np.sign(external[conflict])
            gid=cat([m['groups'] for m in z])[conflict]
        for label in ARMS:
            raw=[load(d/(label+'.npz'))for d in dirs]
            sel=[load(d/'selectors'/(label+'.npz'))for d in dirs]
            u,v=float(sel[0]['u']),float(sel[0]['v'])
            idict=dict(key=key,arm=label)
            energy=[];parts=[];seen=[]
            for fold,(x,s,m) in enumerate(zip(raw,sel,z)):
                A,V=s['chosen'][1]
                w=pair(A)=='9+10'
                ai,vi=(1-u,1-v)if w else (u,v)
                parts.append([ai,vi])
                base=response(x['scores'],m['movable'])
                en=np.sum(base[:,:,[0,2]]**2,axis=(0,1))
                energy.append(en)
                r,t=(response(pick(x,g),m['movable'])for g in (A,V))
                e1=evaluate(base,r,0)[-1];e2=evaluate(base,t,2)[-1]
                actual=max(e1,e2)
                byfold.append(dict(**idict,fold=fold,n=int(m['movable'].sum()),swapped=int(w),energy_AP=en[0],energy_VP=en[1],
                    AP_lost=ai,VP_lost=vi,ideal_selected=100*max(ai,vi),actual=actual,AP_error=e1,VP_error=e2))
                seen.append(actual)
                pos=s['chosen'][2][1]
                vals=s['ig'][2]
                order=np.argsort(-vals,kind='stable')
                assert np.array_equal(pos,order[:2])
                r0=response(pick(x,pos),m['movable'])
                ev=evaluate(base,r0,2)
                rank.append(dict(**idict,fold=fold,rank1=pos[0]+1,rank2=pos[1]+1,same_sign=int(pos[0]%2==pos[1]%2),
                    first=vals[pos[0]],second=vals[pos[1]],third=vals[order[2]],fourth=vals[order[3]],
                    ranked_E4=ev[-2],ranked_E6=ev[-1],text_max=max(ev[4:6])))
            e=np.asarray(energy);h=np.asarray(parts)
            approx=100*np.sqrt((e*h**2).sum(0)/e.sum(0))
            row=old[key,label,'intact']
            actual=float(row['worst'])
            pooled.append(dict(**idict,folds=len(dirs),reversed=sum(pair(s['chosen'][1,0])=='9+10'for s in sel),
                simple=float(row['ideal_intact']),AP=approx[0],VP=approx[1],expected=max(approx),observed=actual,
                absolute_gap=abs(max(approx)-actual),fold_min=min(seen),fold_max=max(seen)))
            if 'humanA'not in z[0]:continue
            for i,method in enumerate(('disjoint','intact','IG')):
                effects=[]
                for x,s in zip(raw,sel):
                    effect=np.column_stack([(x['scores'][0].astype('f8')-pick(x,g)[0])@B[:,0]for g in s['chosen'][i]])
                    effects.append(effect)
                d=cat(effects)[conflict];sgn=np.sign(d)
                hits=((sgn*truth)>0).all(1)
                both=(sgn==external).all(1)
                if label=='V000':old_sign[method]=(sgn,hits)
                base,basehit=old_sign[method]
                ref=cue[key,label,method]
                assert int(hits.sum())==int(ref['double_match'])
                assert int(both.sum())==int(ref['both_external'])
                sign.append(dict(**idict,method=method,conflicts=len(gid),sources=len(set(gid)),same_as_start=int((sgn==base).all(1).sum()),
                       unchanged_joint_hits=int((basehit&hits).sum()),lost_hits=int((basehit&~hits).sum()),gained_hits=int((~basehit&hits).sum()),
                       opposite=int((sgn.prod(1)<0).sum()),joint=int(hits.sum()),both_external=int(both.sum()),
                       any_zero=int((sgn==0).any(1).sum()),min_abs_effect=float(abs(d).min()),
                       median_abs_effect=float(np.median(np.min(abs(d),1)))))
    for f,L in [('pooling',pooled),('signs',sign),('folds',byfold),('rank',rank)]:export(dest/(f+'.csv'),L)

def baselines(work,dest):
    allrows=[];jits=[];byaxis=[]
    for key in ('sims2','mosei','meld'):
        folder=work/'other'/key/'0'
        r=csvrows(folder/'six.csv')
        a=read(folder/'source.json')
        assert len(r)==len(a['results'])==60
        for x,y in zip(r,a['results']):
            assert x.keys()==y.keys() and all(str(y[k])==v for k,v in x.items())
        assert all(s['different']==0 for s in a['match'].values())
        for name,item in a['match'].items():
            jits.append(dict(key=key,model=name,**item))
        for name in ('external','parallel','dedicated','analytic','compact','dedicated_score','lora','late','mag'):
            rr=[]
            for action in ('AP','AN','VP','VN'):
                rows=[x for x in r if x['model']==name and x['action']==action]
                assert len(rows)==(3 if name in ('lora','late','mag')else 1)
                for t in rows:
                    assert abs(max(float(t[k])for k in ['E4','textP','textN'])-float(t['E6']))<1e-9
                rec={k:float(np.mean([float(t[k])for t in rows]))for k in ['E4','textP','textN','E6']}
                rr.append(rec)
                byaxis.append(dict(key=key,model=name,action=action,**rec))
            allrows.append(dict(key=key,model=name,**{k:max(t[k]for t in rr)for k in rr[0]}))
    export(dest/'six_summary.csv',allrows)
    export(dest/'six_by_target.csv',byaxis)
    export(dest/'seed_matches.csv',jits)
if __name__=='__main__':
    import sys
    if not __debug__:raise SystemExit('Use Python without -O')
    work,old,dest=map(Path,sys.argv[1:])
    extension(work,old,dest)
    baselines(work,dest)
    print('OK',dest)
