"""Independent checks of stored scores, near ties, true denominators, and rating direction.
Do not re-estimate a single coefficient on test data."""
from common8 import *
BASE=Path(os.environ['RUN_BASE'])
R4=BASE/'withdrawal'
B=np.array([[-1,0,1],[-1,2,-1]],dtype=float).T/np.sqrt([2,6])
AX=['AP','AN','VP','VN']
def rows(file):return list(csv.DictReader((TAB/(file+'.csv')).open()))
def matrix():
    comparison=[];ratings=[];cases=[];swaps=[]
    for key in ('sims2','mosei','meld','crema','sims2_group5','sims2_new5','meld_group5'):
        ref=ROOT/'matrix'/key
        cv=key.endswith('5')
        old=[];new=[];audits=[]
        names=['text','full',*AX]
        equal=True
        for f in range(5 if cv else 1):
            test=ref/str(f)/'test'
            z=load(test/'test.npz');x=load(test/'dedicated.npz')
            if cv:
                orig=R4/'outputs/cv'/key/str(f)
                y=load(orig/'meta.npz');p=load(orig/'dedicated.npz')
                assert np.array_equal(y['idx'],z['idx'])
            else:
                p=load(ROOT/'calibration'/key/'fd/out.npz')
                y=load(ROOT/'calibration'/key/'exact/out.npz')
                assert all(np.array_equal(y[k],x[k][:25])for k in ['full',*AX])
                if key in ('crema','sims2'):
                    base=Path(os.environ['CREMA_RUN'])if key=='crema'else BASE
                    y=load(base/'matched/outputs'/key/'meta.npz')
                    assert np.array_equal(y['idx'],z['idx'])
            d=read(test/'verified.json')
            audits.extend(d['checks'])
            aa=lambda m:{k:m[k] if k=='text' else m[k][0] for k in names if k in m}
            new.append(dict(aa(x),g=z['groups'],y=z['y']))
            old.append(aa(p))
            if key in ('crema','sims2') or (cv and key.startswith('sims2')):
                for cue in ['A','V']:
                    human=y['human'+cue]
                    ok=(abs(human)<=1.0001)&(human!=0)
                    if key!='crema':ok&=(human*y['humanT']<0)
                    observed=(x['full'][0].astype(float)-x[cue+'P'][0])@B[:,0]
                    target=z['ideal_delta'][2*int(cue=='V')]@B[:,0]
                    match=lambda w:int((np.sign(w[ok])==np.sign(human[ok])).sum())
                    ratings.append(dict(key=key,fold=f,cue=cue,n=ok.sum(),groups=len(np.unique(z['groups'][ok])),positive=(human[ok]>0).sum(),program=match(observed),score=match(target),sign_diff=(np.sign(observed[ok])!=np.sign(target[ok])).sum(),ties=(observed[ok]==0).sum()))
        y=np.concatenate([s['y']for s in new])
        for k in old[0]:
            src,dst=[np.concatenate([s[k]for s in t])for t in (old,new)]
            r=(src.argmax(1)!=dst.argmax(1))
            a,b=score(y,src);c,d=score(y,dst)
            marg=-np.diff(-np.sort(src,1)[:,-2:],axis=1)[:,0]
            comparison.append(dict(data=key,op=k,n=len(y),changed=r.sum(),max_abs=abs(src-dst).max(),max_changed_margin=marg[r].max()if r.any()else None,F1_fd=a,F1_exact=c,acc_fd=b,acc_exact=d))
        truth=rows('matrix_summary_'+key)[0]
        for k in ('text','full'):
            s=np.concatenate([v[k]for v in new])
            f,a=score(y,s)
            string='text_'if k=='text'else''
            assert abs(float(truth[string+'F1'])-f)<1e-10 and abs(float(truth[string+'acc'])-a)<1e-10
        if cv:continue
        loc=ROOT/'search'/key
        assert digest(loc/'candidate.npy')==read(loc/'verified.json')['scores_sha256']
        raw=np.load(loc/'candidate.npy',mmap_mode='r')
        q=load(loc/'sums.npz')
        assert np.array_equal(raw[:,0].argmax(2),q['labels'].T)
        ok=q['eligible']
        def sig(v):return np.concatenate([*[(v[0].astype(float)-v[i:i+12])@B for i in [1,13]],np.broadcast_to(v[25].astype(float)@B,(12,len(ok),2))],-1)[:,ok]
        full=sig(q['full'])
        den=rms(full,(0,1))
        vals=[]
        for i,v in enumerate(raw):
            diff=sig(v)
            d=diff-full
            rel=rms(d,(0,1))/den*100
            rem=rms(diff,(0,1))/den*100
            vals.append(np.array([np.where(np.arange(6)==j,rem,rel).max()for j in range(4)]))
        value=np.array(vals)
        fit=rows('search_results_'+key)
        for j,axis in enumerate(AX):
            idx=int(value[:,j].argmin())
            r=next(t for t in fit if t['axis']==axis and t['criterion']=='anchor'and t['size']=='4')
            assert int(r['chosen'])==idx and abs(value[idx,j]-float(r['error']))<1e-8
            assert abs(value[idx,j]-float(truth[axis+'_E6']))<1e-8
            n=int((q['labels'][:,idx]!=q['ideal'][:,j]).sum())
            assert n==int(r['mismatch'])
            cases.append(dict(data=key,op=axis,n=len(y),den_TP=den[4],den_TN=den[5],full_options=len(vals),minimum=value[idx,j],disagreement=n,assigned=idx==int(r['assigned']),slots='+'.join(map(str,1+q['positions'][q['mask'][idx]]))))
        summary((key,'matrix audited'))
    table('cross_calibration',comparison)
    table('cross_sign',ratings)
    table('cross_search',cases)
def denom():
    rows=[]
    for key in ('crema','meld'):
        for arm in ['uncalibrated','analytic']:
            z=load(ROOT/'nominal'/key/arm/'out.npz')
            ref=z['zero_full'][z['eligible']]
            y=z['y'];B=z['B']
            for i in range(B.shape[1]):
                vals={k[5:]:rms(x[z['eligible'],i]-ref[:,i])for k,x in z.items()if k.startswith('zero_') and k!='zero_full'}
                mx=max(vals,key=vals.get)
                rows.append(dict(data=key,arm=arm,axis=i+1,scale=rms(ref[:,i])/4,delta=vals[mx]/4,error=100*vals[mx]/rms(ref[:,i]),worst=mx))
    table('nominal_anchor_audit',rows)
def prompt():
    out=[]
    for r in rows('prompt_metrics'):
        arm,name=r['arm'],r['prompt']
        y=load(ROOT/'prompts'/name/arm/'out.npz')
        p=y['full']
        r0=np.concatenate([((p[0].astype(float)-p[j:j+12])@B)for j in [1,13]],axis=2)
        sc=rms(r0[:,y['eligible']],(0,1))
        assert abs(sc.min()-float(r['min_response']))<1e-12
        out.append(dict(arm=arm,prompt=name,**dict(zip(AX,sc)),zero_changes=int(np.sum(np.all(p[0]==p[1:],axis=(0,2)))),zero_vision=int(np.sum(np.all(p[0]==p[13:],axis=(0,2))))))
    table('prompt_magnitude',out)
if __name__=='__main__':
    denom();prompt();matrix()
