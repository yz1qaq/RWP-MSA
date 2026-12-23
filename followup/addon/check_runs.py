"""Recompute outcomes from saved row-level scores. No training, no model and no network calls."""
from pathlib import Path
from collections import Counter
import argparse, json, csv, math
import numpy as np
AXES=('AP','AN','VP','VN')
B=np.array([[-1,0,1],[-1,2,-1]],float).T/np.sqrt([2.,6.])
D=['sims2','mosei','meld','crema']
C=['sims2_group5','sims2_new5','meld_group5']
counts=Counter()
def data(path):
    with np.load(path,allow_pickle=False)as f:return {k:f[k]for k in f.files}
def rows(name):
    with (T/(name+'.csv')).open(encoding='utf-8')as h:return list(csv.DictReader(h))
def check(row,key,result,tol=1e-7):
    counts['checked_fields']+=1
    if not math.isclose(float(row[key]),float(result),abs_tol=tol,rel_tol=0):
        raise ValueError((row.get('data'),row.get('arm')or row.get('layout'),key,row[key],result))
def score(y,p,c):
    tp=[(y==k)&(p==k)for k in range(c)]
    per=[200*t.sum()/max(1,(y==k).sum()+(p==k).sum())for k,t in enumerate(tp)]
    return np.mean(per),100*np.mean(y==p)
def decisions(row,z):
    y=z['y']
    predicted=z['full'][0].argmax(1)
    c=z['full'].shape[-1]
    f,a=score(y,predicted,c)
    check(row,'macro',f);check(row,'accuracy',a)
    check(row,'match',np.mean(predicted==z['external'].argmax(1))*100)
    ext=z['external'].argmax(1)
    f,a=score(y,ext,c)
    check(row,'external_f1',f);check(row,'external_acc',a)
    counts['other_programs']+=1
def panel(key):
    root=R/'matrix'/key
    parts=5 if key in C else 1
    folds=[root/str(i) for i in range(parts)]
    labels=[];groups=[];ids=[];aux=[];allows=[];trains=[]
    for d in folds:
        z=data(d/'test/test.npz');probe=data(d/'fit/input.npz')
        train=set(probe['train_ids']);test=set(z['idx'])
        assert len(z['y'])==len(test) and not train&test
        assert set(probe['idx'])<=train
        if key in C:assert not set(probe['group'])&set(z['groups'])
        ids.append(z['idx']);groups.append(set(z['groups']));trains.append(train)
        labels.append(z['y']);aux.append(z['ideal_delta']);allows.append(z['movable'])
    total=np.concatenate(ids)
    assert len(total)==len(set(total))
    y=np.concatenate(labels);ok=np.concatenate(allows);delta=np.concatenate(aux,axis=1)
    if key in C:
        assert sum(map(len,groups))==len(set.union(*groups))
        for i in range(parts):
            assert trains[i]==set(total)-set(ids[i])
    counts['model_fits']+=parts
    original=None
    for row in rows('matrix_summary_'+key):
        layout=row['layout']
        patches=[]
        for d in folds:
            x=data(d/'fit'/(layout+'.npz'))
            selected=np.arange(4,12).reshape(4,2) if layout=='dedicated' else x['pairs'][x['relative'].max(-1).argmin(0)]
            assert np.array_equal(x['chosen'],selected)
            patches.append(data(d/'test'/(layout+'.npz')))
            counts['pair_choices']+=4
        def responses(op):
            v=np.concatenate([z[op]for z in patches],axis=1).astype(float)
            s=v[0].copy()
            v=v[:,ok,:]@B
            av=np.concatenate([v[0]-v[1:13],v[0]-v[13:25]],axis=-1)
            return s,av,v[25]
        scores,ref,anchor=responses('full')
        pred=scores.argmax(1);f,a=score(y,pred,3)
        ptxt=np.concatenate([k['text']for k in patches]).argmax(1)
        tf,ta=score(y,ptxt,3)
        if layout=='dedicated': original=pred.copy()
        check(row,'full_differences',np.sum(pred!=original))
        if layout.startswith('mix') and key in D:assert np.array_equal(original,pred)
        for k,v in [('F1',f),('acc',a),('text_F1',tf),('text_acc',ta),('delta_F1',f-tf),('delta_acc',a-ta)]:check(row,k,v)
        diff=0;maxes=[]
        for j,axis in enumerate(AXES):
            s,r,h=responses(axis)
            residual=r-ref
            residual[:,:,j]=r[:,:,j]
            av=100*np.sqrt((residual**2).sum((0,1))/(ref**2).sum((0,1)))
            levels=100*np.sqrt(((h-anchor)**2).sum(0)/(anchor**2).sum(0))
            e6=max(av.max(),levels.max())
            maxes.append(e6)
            ideal=(scores/4.-delta[j]).argmax(1)
            changes=int(np.sum(ideal!=s.argmax(1)))
            check(row,axis+'_E6',e6);check(row,axis+'_E4',av.max())
            check(row,axis+'_gap',100*changes/len(y))
            diff+=changes
        check(row,'E6',max(maxes));check(row,'deletion_misses',diff)
        counts['layout_panels']+=1
        if layout=='dedicated'and key in D:
            counts['standard_items']+=len(y);counts['standard_gaps']+=diff
            counts['standard_checks']+=len(y)*4
    samples={k:data(root/'paired'/(k+'.npz'))for k in ['dedicated','compact']+['mix'+str(i)for i in range(10)]}
    for row in rows('matrix_intervals_'+key):
        m=row['measure'];t=row['layout']
        if t in ('median10','paired_difference'):
            a=np.sort(np.stack([samples['mix'+str(i)][m]for i in range(10)]),axis=0)
            series=(a[4]+a[5])/2
            if t=='paired_difference':series=series-samples['dedicated'][m]
        else:series=samples[t][m]
        lo,hi=np.percentile(series[1:],[2.5,97.5])
        check(row,'point',series[0]);check(row,'lower',lo);check(row,'upper',hi)
        counts['intervals']+=1
    if key in D:
        w=data(root/'paired/bootstrap.npz')
        q=data(R/'search'/key/'reselected.npz')
        assert np.array_equal(w['idx'],total)
        assert w['w'].shape==(5001,len(groups[0]))
        for r in rows('search_results_'+key):
            if r['size']!='4': continue
            raw=q[r['criterion']+'_4']
            axis=AXES.index(r['axis'])
            winners=(raw[1:,axis,0]==int(r['assigned']))&(raw[1:,axis,2]>0)
            check(r,'strict_wins',winners.sum());check(r,'error',raw[0,axis,1])
            if r['criterion']=='anchor':counts['unique_wins']+=int(winners.sum())
        counts['candidate_records']+=len(data(R/'search'/key/'sums.npz')['mask'])
    print('Checked',key,flush=True)


def remaining():
    for name in ['calibration','sensitivity']:
        for key in D:
            for row in rows(name+'_'+key):
                z=data(R/name/key/row['variant']/'out.npz')
                decisions(row,z)
                true=z['full'][0].astype(float)/float(row['scale'])
                expected=z['external_av'] @ B
                count=0
                for j,ax in enumerate(AXES):
                    ideal=true-expected[j//2,:,j%2,None]*B[:,j%2]
                    count+=np.sum(ideal.argmax(1)!=z[ax][0].argmax(1))
                check(row,'ideal_misses',count)
    for row in rows('prompt_metrics'):
        z=data(R/'prompts'/row['prompt']/row['arm']/'out.npz')
        decisions(row,z);check(row,'positive',(z['gate']>0).sum())
    for key in ('crema','meld'):
        for row in rows('nominal_scores_'+key):
            z=data(R/'nominal'/key/row['arm']/'out.npz')
            decisions(row,z)
            basis=z['B']
            k=basis.shape[-1]
            assert np.allclose(basis.T @ basis,np.eye(k))
            assert np.allclose(basis.sum(axis=0),0)
            table=rows('nominal_confusion_'+key)
            words=[x['word'] for x in rows('nominal_labels_'+key)]
            for role,v in [('embedded',z['full'][0]),('external',z['external'])]:
                pr=v.argmax(1)
                sub=[r for r in table if r['arm']==row['arm']and r['role']==role]
                for i,l in enumerate(words):
                    t=next(r for r in sub if r['word']==l)
                    for j,w in enumerate(words):check(t,w,np.sum((z['y']==i)&(pr==j)))
    z=data(R/'interaction/sims2/out.npz')
    for r in rows('interaction_scores'):
        mask=z['conflict'] if r['subset']=='conflict' else np.ones(len(z['y']),bool)
        y=z['y'][mask];scores=z[r['arm']][0,mask]
        f,a=score(y,scores.argmax(1),3)
        check(r,'F1',f);check(r,'acc',a);check(r,'n',len(y))
    for k in ['standard','mosei','meld']:
        for r in rows('qtask_'+k):
            z=data(R/'qeval'/k/'task'/(r['prec']+'_'+r['arm']+'.npz'))
            f,a=score(z['targets'],z['full'][0].argmax(1),3)
            check(r,'F1',f);check(r,'acc',a)
        v=None
        for r in [r for r in rows('qfull') if r['data']==k]:
            x=data(R/'qfull'/k/(r['arm']+'.npz'))
            z=data(R/'qeval'/k/'task'/('bf16_'+r['arm']+'.npz'))
            assert np.array_equal(x['idx'],z['idx'])and np.array_equal(x['y'],z['targets'])
            f,a=score(x['y'],x['native'].argmax(1),3)
            check(r,'F1',f);check(r,'acc',a)
            check(r,'native_label_diffs',np.sum(x['native'].argmax(1)!=z['full'][0].argmax(1)))
            if v is None:v=x['restored'].copy()
            assert np.array_equal(v,x['restored'])
            check(r,'rollback_logit_diffs',0)
            counts['qwen_inputs_both_arms']+=len(x['y'])
if __name__=='__main__':
    if not __debug__:raise RuntimeError("Do not use -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workdir',type=Path)
    args=p.parse_args()
    T=args.workdir/'tables';R=args.workdir/'runs'
    for key in D+C:panel(key)
    remaining()
    print(json.dumps(dict(counts),sort_keys=True))
