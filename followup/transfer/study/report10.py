"""Recompute every R10 aggregate from the saved raw outputs. No model or test text needed."""
from pathlib import Path
import argparse, hashlib, csv, json
import numpy as np

KEYS=['sims2','meld','mosei','crema','sims2_group5','sims2_new5','meld_group5']
PHASES=['grid','slots']
SITES=['low','middle','p90','top']
ARMS=['V000','V010','V025','V050','V075','V100','B010','B025','B050','B075','B100']
B=np.array([[-1.,0.,1.],[-1.,2.,-1.]]).T/np.sqrt([2.,6.])
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def load(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def cat(seq,d=0):return np.concatenate(list(seq),d)
def combine(group,d=0):
    assert all(z.keys()==group[0].keys() for z in group)
    return {k:cat((z[k]for z in group),d)for k in group[0]}
def rms(y,axis=None):return np.sqrt((np.asarray(y,float)**2).mean(axis))
def metric(y,z):
    label=z.argmax(-1)
    M=np.bincount(y*3+label,minlength=9).reshape(3,3)
    return 100*np.mean(2*np.diagonal(M)/np.maximum(1,M.sum(1)+M.sum(0))),100*np.mean(y==label)
def response(z,mask):
    assert z.shape==(26,len(mask),3)
    h=(z[:,mask].astype(float)/4)@B
    return cat([h[0]-h[1:13],h[0]-h[13:25],np.broadcast_to(h[25],h[1:13].shape)],-1)
def evaluate(f,x,k):
    den=rms(f,(0,1))
    assert (den>0).all()
    err=x-f
    err[:,:,k]=x[:,:,k]
    e=100*rms(err,(0,1))/den
    return np.r_[e,e[:4].max(),e.max()]
def gate(z):
    assert z.shape[1]==12
    out={}
    for k,ids in [('all',range(12)),('AP',[4,5]),('VP',[8,9]),('P',[4,5,8,9])]:
        x=z[:,ids].min(1)
        out.update({k+'_n':len(x),k+'_nonpos':int((x<=0).sum()),k+'_lt3':int((x<3).sum()),k+'_min':float(x.min()),k+'_p1':float(np.quantile(x,.01))})
    return out
def base_summary(z,meta,ref):
    y=meta['y'];f,a=metric(y,z)
    return dict(n=len(y),eligible=int(meta['movable'].sum()),F1=f,acc=a,changed=int(np.sum(z.argmax(1)!=ref.argmax(1))),max_delta=float(np.max(abs(z-ref))),match_external=int(np.sum(z.argmax(1)==meta['target'].argmax(1))))
def comparison(meta,full,x,k):
    ideal=full.astype(float)/4-meta['ideal_delta'][k]
    return int((ideal.argmax(1)!=x.argmax(1)).sum())
def signs(meta,full,ap,vp):
    if 'humanA' not in meta:return {}
    truth=np.column_stack([meta['humanA'],meta['humanV']]).astype(float)
    keep=(np.abs(truth)<=1.0001).all(1)&(truth[:,0]*truth[:,1]<0)
    d=np.sign(np.stack([(full[keep].astype(float)-q[keep])@B[:,0]for q in (ap,vp)],1))
    ideal=np.sign(meta['ideal_delta'][[0,2]][:,keep,:]@B[:,0]).T
    t=np.sign(truth[keep])
    ok=d*t
    return dict(conflicts=int(keep.sum()),double_match=int(((ok>0).all(1)).sum()),double_swap=int(((ok<0).all(1)).sum()),
                same_sign=int((d.prod(1)>0).sum()),ties=int((d.prod(1)==0).sum()),
                both_external=int((d==ideal).all(1).sum()),AP_external=int((d[:,0]==ideal[:,0]).sum()),VP_external=int((d[:,1]==ideal[:,1]).sum()))
def pick(g,indices):
    return g['after'][np.flatnonzero((g['pair']==np.sort(indices)).all(1)).item()]
def pair(x):return '+'.join(str(int(i)+1)for i in np.sort(x))
def grid(key,folders,meta,rows):
    mask=meta['movable']
    for label in ARMS:
        raw=[load(d/(label+'.npz')) for d in folders]
        sel=[load(d/'selectors'/(label+'.npz'))for d in folders]
        u,v=float(sel[0]['u']),float(sel[0]['v'])
        assert all(u==float(s['u']) and v==float(s['v']) for s in sel)
        pred=100*min(max(u,v),max(1-u,1-v))
        full=cat([r['scores']for r in raw],1)
        if label=='V000':ref=full[0]
        setup=dict(key=key,arm=label,u=u,v=v)
        z=base_summary(full[0],meta,ref)
        rows['active'].append({**setup,**z,**gate(cat([r['arguments']for r in raw]))})
        f=response(full,mask)
        for i,kind in enumerate(('disjoint','intact','IG')):
            post=[]
            for r,s,folder in zip(raw,sel,folders):
                a,b=s['chosen'][i]
                if i<2:assert not set(a)&set(b)
                if i==1:assert {pair(a),pair(b)}=={'5+6','9+10'}
                cross=all(set(t)&{4,5} and set(t)&{8,9} and t[0]%2!=t[1]%2 for t in (a,b))
                rows['choices'].append({**setup,'fold':folder.name,'method':kind,'AP':pair(a),'VP':pair(b),'cross':int(cross),
                    'nonoverlap':int(not set(a)&set(b)),'ig_residual':float(np.abs(s['completeness']).max()),
                    'ig_AP1':float(np.sort(s['ig'][0])[-1]),'ig_VP1':float(np.sort(s['ig'][2])[-1])})
                post.append([pick(r,a),pick(r,b)])
            a=cat([x[0]for x in post],1);b=cat([x[1]for x in post],1)
            x=response(a,mask);y=response(b,mask)
            delta=rms(x-y,(0,1))/rms(f,(0,1))
            lower=50*max(0,1-min(delta[0],delta[2]))
            first=evaluate(f,x,0);second=evaluate(f,y,2)
            assert (first[-2]+second[-2])*.5+1.e-7>=lower
            hi=max(first[-1],second[-1])
            rows['transfer'].append({**setup,'method':kind,'n':z['n'],'eligible':z['eligible'],'full_changed':z['changed'],'ideal_intact':pred,
                'AP':first[-1],'VP':second[-1],'worst':hi,'bound':lower,'deltaA':delta[0],'deltaV':delta[2],
                'AP_residual':first[0],'VP_residual':second[2],'AP_leakVP':first[2],'VP_leakAP':second[0],
                'AP_text':max(first[4:6]),'VP_text':max(second[4:6]),'AP_misses':comparison(meta,full[0],a[0],0),'VP_misses':comparison(meta,full[0],b[0],2)})
            h=signs(meta,full[0],a[0],b[0])
            if h:rows['cue'].append({**setup,'method':kind,**h})
def slots(key,folders,meta,rows):
    rank=[load(d/'train.npz')for d in folders]
    for site in SITES:
        ok=meta['movable']
        archives=[load(d/site/'scores.npz')for d in folders]
        places=cat([r['rank'][{'low':0,'middle':1530,'p90':2759,'top':3060}[site]:][:12] for r in rank])
        impact=cat([r['score'][slots] for r,slots in zip(rank,places.reshape(-1,12))])
        full=cat([a['full']for a in archives],1)
        if site=='low':ref=full[0]
        val=base_summary(full[0],meta,ref)
        rows['location'].append(dict(key=key,site=site,**val,**gate(cat([a['arguments']for a in archives])),
                            min_score=impact.min(),mean_score=impact.mean(),max_score=impact.max()))
        f=response(full,ok)
        data={}
        for kind in ['ordinary','nonlabel']:
            group=[load(d/site/(kind+'.npz'))for d in folders]
            data[kind]=combine(group)
            if kind=='ordinary':assert all(len(z['original_arg'])==640 for z in group)
            for act in ('full','restore','zero','rollback','mute'):
                for refname in ('active','pre'):
                    k=act+'_'+refname
                    values=data[kind]
                    ids=values['original_arg'if refname=='pre' else 'full_arg']
                    assert np.array_equal((ids!=values[act+'_arg']),values[k+'_flip'])
                    if refname=='pre' and act=='rollback':
                        assert values[k+'_max'].max()==0 and not values[k+'_flip'].any()
                    rows['tokens'].append(dict(key=key,site=site,kind=kind,reference=refname,act=act,
                        n=len(ids),flips=int(values[k+'_flip'].sum()),agreement=100*(1-values[k+'_flip'].mean()),
                        rms=float(np.sqrt(values[k+'_mse'].mean())),max_abs=float(values[k+'_max'].max())))
        for act in ('restore','zero'):
            x=cat([a[act]for a in archives],1)
            e=evaluate(f,response(x,ok),2)
            non=data['nonlabel'];g=data['ordinary']
            rows['restoration'].append(dict(key=key,site=site,act=act,n=len(ok),eligible=int(ok.sum()),
                E4=e[-2],text=max(e[4:6]),E6=e[-1],resVP=e[2],AP=e[0],AN=e[1],VN=e[3],
                misses=comparison(meta,full[0],x[0],2),nonlabel_flips=int(non[act+'_active_flip'].sum()),
                ordinary_n=len(g['original_arg']),ordinary_flips=int(g[act+'_pre_flip'].sum()),
                ordinary_rms=float(np.sqrt(g[act+'_pre_mse'].mean())),nonlabel_rms=float(np.sqrt(non[act+'_active_mse'].mean())),
                nonlabel_between=int((non['restore_arg']!=non['zero_arg']).sum()),ordinary_between=int((g['restore_arg']!=g['zero_arg']).sum())))
def report(work,out,phases):
    out.mkdir(exist_ok=False,parents=True)
    rows={k:[]for k in ['active','choices','transfer','cue','location','tokens','restoration','verification']}
    for phase in phases:
        for key in KEYS:
            sub=work/phase/key
            folders=[sub/str(i) for i in range(5 if key.endswith('5')else 1)]
            for folder in folders:
                r=read(folder/'verified.json')
                assert r['state']==read(folder/'source.json')['original_state']
                for k,h in r['files'].items():assert sha(folder/k)==h
                rows['verification'].append(dict(phase=phase,key=key,fold=folder.name,checked_files=len(r['files']),
                    native=sum(y['native_n']for y in r['native']),native_changes=sum(y['native_changes'] for y in r['native']),
                    max_native_abs=max(y['native_max_abs']for y in r['native'])))
            all_meta=[load(d/'meta.npz')for d in folders]
            for record in all_meta:record.pop('order')
            targets=cat([r.pop('ideal_delta') for r in all_meta],1)
            meta=combine(all_meta);meta['ideal_delta']=targets
            assert len(np.unique(meta['idx']))==len(meta['idx'])
            assert sum(len(np.unique(x['groups'])) for x in all_meta)==len(np.unique(meta['groups']))
            (grid if phase=='grid'else slots)(key,folders,meta,rows)
            print(phase,key,'verified',len(meta['y']),flush=True)
    for name,lines in rows.items():
        if not lines:continue
        with (out/(name+'.csv')).open('x',encoding='utf-8',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(lines[0]),lineterminator='\n')
            w.writeheader();w.writerows(lines)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('source',type=Path);ap.add_argument('dest',type=Path)
    ap.add_argument('--phase',choices=PHASES)
    args=ap.parse_args()
    if not __debug__:raise SystemExit('Use Python without -O')
    report(args.source,args.dest,[args.phase] if args.phase else PHASES)
