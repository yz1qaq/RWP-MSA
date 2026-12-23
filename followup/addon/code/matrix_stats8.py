"""Aggregate each intervention without source overlap across folds. Inputs remain private."""
from common8 import *
AX=['AP','AN','VP','VN']
LAYOUTS=['dedicated','compact']+['mix'+str(i)for i in range(10)]
B=np.array([[-1,0,1],[-1/np.sqrt(3),2/np.sqrt(3),-1/np.sqrt(3)]]).T/np.sqrt(2.)
def unpack(path,layout):
    z=load(path/'test.npz')
    vals=load(path/(layout+'.npz'))
    def signal(k):
        x=vals[k].astype(float)/4
        d=[(x[0]-x[i:i+12])@B for i in (1,13)]
        return np.concatenate([*d,np.broadcast_to(x[25]@B,(12,len(z['y']),2))],axis=-1)
    pred=vals['full'][0].astype(float)/4
    base=signal('full')
    ok=z['movable']
    diff=[];ideal=[];obs=[]
    for j,k in enumerate(AX):
        after=signal(k)
        v=after-base
        v[:,:,j]=after[:,:,j]
        diff.append(np.mean(v**2,axis=0)*ok[:,None])
        ideal.append((pred-z['ideal_delta'][j]).argmax(1))
        obs.append(vals[k][0].argmax(1))
    return dict(groups=z['groups'],y=z['y'],idx=z['idx'],ok=ok,model=pred.argmax(1),text=vals['text'].argmax(1),target=z['target'].argmax(1),external_text=z['text'].argmax(1),ideal=np.stack(ideal,1),post=np.stack(obs,1),den=np.mean(base**2,axis=0)*ok[:,None],num=np.stack(diff,axis=1))
def grouped(g,x):
    a=np.zeros((g.max()+1,x.shape[1]),dtype=float)
    np.add.at(a,g,x)
    return a
def values(z,w,g):
    def sum_(x):
        return w@grouped(g,x.reshape(len(g),-1))
    def stats(x):
        cm=sum_(np.eye(9)[z['y']*3+x]).reshape(len(w),3,3)
        tp=np.diagonal(cm,axis1=1,axis2=2)
        return 200*(tp/np.maximum(cm.sum(1)+cm.sum(2),1)).mean(1),100*tp.sum(1)/cm.sum((1,2))
    den=sum_(z['den'])
    num=sum_(z['num']).reshape(len(w),4,6)
    assert (den>0).all()
    rel=100*np.sqrt(num/den[:,None])
    E4=rel[:,:,:4].max(-1);E6=rel.max(-1)
    n=sum_(np.ones(len(g)))
    bad=100*sum_(z['ideal']!=z['post'])/n
    match=100*sum_(z['model']==z['target'])[:,0]/n[:,0]
    f,ac=stats(z['model'])
    t,ta=stats(z['text'])
    ext,ea=stats(z['target'])
    et,eta=stats(z['external_text'])
    out=dict(F1=f,acc=ac,text_F1=t,text_acc=ta,delta_F1=f-t,delta_acc=ac-ta,external_F1=ext,external_acc=ea,external_text_F1=et,external_text_acc=eta,match=match,gap=bad.mean(1),E4=E4.max(1),E6=E6.max(1),text_worst=rel[:,:,4:].max((1,2)))
    for j,k in enumerate(AX):
        out[k+'_E4']=E4[:,j];out[k+'_E6']=E6[:,j]
        out[k+'_gap']=bad[:,j]
        out[k+'_residual']=rel[:,j,j]
    return out,rel[0]
def analyze(key):
    root=ROOT/'matrix'/key
    nf=5 if key.endswith('5')else 1
    rows=[];axes=[];choices=[];safety=[]
    samples={}
    for f in range(nf):
        d=root/str(f)
        y=read(d/'test/verified.json')
        assert y['fit']==digest(d/'fit/locked.json')
        assert all(digest(d/'test'/k)==v for k,v in y['files'].items())
        safety.extend([dict(data=key,fold=f,**r)for r in y['checks']])
    for layout in LAYOUTS:
        group=[];uid=set()
        for f in range(nf):
            d=root/str(f)
            z=unpack(d/'test',layout)
            assert not set(z['groups'])&uid
            uid.update(z['groups'])
            group.append(z)
            s=load(d/'fit'/(layout+'.npz'))
            for j,k in enumerate(AX):
                idx=np.flatnonzero((s['pairs']==s['chosen'][j]).all(1)).item()
                choices.append(dict(data=key,fold=f,layout=layout,axis=k,best4=','.join(map(str,s['best4'][j]+1)),best6=','.join(map(str,s['best'][j]+1)),evaluated=','.join(map(str,s['chosen'][j]+1)),training_min=s['minimum'][j],training_evaluated=s['relative'][idx,j].max()))
        z={k:np.concatenate([x[k] for x in group])for k in group[0]}
        if layout=='dedicated':
            reference=z
            assert len(np.unique(z['idx']))==len(z['idx'])
            g=np.unique(z['groups'],return_inverse=True)[1].reshape(-1)
            count=g.max()+1
            assert count==len(uid)
            r=rng('paired/'+key)
            w=np.vstack([np.ones(count),r.multinomial(count,np.ones(count)/count,size=5000)])
            fixed=dict(data=key,folds=nf,n=len(g),groups=count,eligible=int(z['ok'].sum()))
            d=root/'paired'
            arrays(d/'bootstrap.npz',idx=z['idx'],g=g,w=w.astype('i4'))
        for k in ['idx','groups','ok','y','target']:
            assert np.array_equal(reference[k],z[k])
        out,rel=values(z,w,g)
        rows.append(dict(**fixed,layout=layout,full_differences=int((z['model']!=reference['model']).sum()),ideal_differences=int((z['ideal']!=reference['ideal']).sum()),deletion_misses=(z['post']!=z['ideal']).sum(),**{k:v[0]for k,v in out.items()}))
        samples[layout]=out
        arrays(root/'paired'/(layout+'.npz'),**out)
        for j,k in enumerate(AX):
            axes.append(dict(**fixed,layout=layout,axis=k,misses=(z['post'][:,j]!=z['ideal'][:,j]).sum(),**dict(zip(AX+['TP','TN'],rel[j]))))
    dedicated=samples['dedicated']
    med={k:np.median([samples['mix'+str(i)][k]for i in range(10)],axis=0)for k in dedicated}
    delta={k:v-dedicated[k]for k,v in med.items()}
    samples.update(median10=med,paired_difference=delta)
    cirows=[]
    for layout,tab in samples.items():
        for k,v in tab.items():
            lo,hi=ci(v[1:])
            cirows.append(dict(**fixed,layout=layout,measure=k,point=v[0],lower=lo,upper=hi,draws=len(v)-1))
    for stem,tab in [('summary',rows),('intervals',cirows),('axes',axes),('selection',choices),('native',safety)]:
        table('matrix_'+stem+'_'+key,tab)
    summary((key,[(k,round(dedicated[k][0],4))for k in ('F1','acc','delta_F1','delta_acc','match','E6','VP_E6','gap')],round(med['VP_E6'][0],4),[r['full_differences']for r in rows[2:]]))
if __name__=='__main__':analyze(sys.argv[1])
