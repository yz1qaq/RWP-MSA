#!/usr/bin/env python3
"""Recompute physical restoration checks from archived arrays. No labels leave the server."""
import argparse, csv, io, json, hashlib, os, sys, platform
from pathlib import Path
from statistics import median
import numpy as np

PROTOCOLS = ('sims2','mosei','meld','crema','sims2_group5','sims2_new5','meld_group5')
HUMAN = ('sims2_group5','sims2_new5','sims2','crema')
MIX = tuple('mix'+str(i) for i in range(10))
POLAR = ('AP','VP')
loaded = {}
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def checked(p):
    name=next(k+'/'+str(p.relative_to(v)) for k,v in sorted(roots.items(),key=lambda x:-len(x[1].parts)) if v in p.parents)
    if name not in loaded:
        value=digest(p)
        if name in expected:assert value==expected[name], name
        loaded[name]=value
    return p
def csv_rows(p):
    with checked(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (output/(name+'.csv')).open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def arrays(p):
    return np.load(checked(p),allow_pickle=False)
def polarity(x):
    return (x[...,2]-x[...,0])/np.sqrt(2.0)
def responses(x,eligible):
    # Project the positive-minus-negative and neutrality axes in the same order as R8.
    b=np.array([[-1.,0.,1.],[-1.,2.,-1.]]).T/np.sqrt([2.,6.])
    assert x.shape==(26,len(eligible),3)
    h=(x[:,eligible].astype('f8')/4.0)@b
    return np.concatenate((h[0]-h[1:13],h[0]-h[13:25],np.broadcast_to(h[25],h[1:13].shape)),axis=-1)
def rms(x):
    return np.sqrt(np.mean(np.square(x),axis=(0,1)))
def one(seq,**f):
    z=[r for r in seq if all(r[k]==str(v) for k,v in f.items())]
    assert len(z)==1,(len(z),f)
    return z[0]
def vector_check(key,name,variant,f,s,t,ref):
    den=rms(f)
    assert (np.isfinite(den)&(den>0)).all()
    out=dict(key=key,layout=name,variant=variant,eligible=f.shape[1])
    relation=rms(s-t)/den
    out.update(delta_AP=relation[0],delta_VP=relation[2],
               lower=50*max(0.,1-min(relation[0],relation[2])))
    half=[]
    for axis,target,post in [('AP',0,s),('VP',2,t)]:
        diff=post-f
        diff[:,:,target]=post[:,:,target]
        err=100*rms(diff)/den
        out[axis+'4']=max(err[:4])
        out[axis+'6']=max(err)
        for measure,j in [('AP',0),('VP',2)]:
            v=100*rms(post[:,:,j]-.5*f[:,:,j])/den[j]
            half.append(v)
            out['after_'+axis+'_half_'+measure]=v
    out['worst4']=max(out['AP4'],out['VP4'])
    out['worst6']=max(out['AP6'],out['VP6'])
    out['half_max']=max(half)
    # Reverse triangle inequality applies separately to the four polarity terms.
    for x,field in enumerate(('AP','VP')):
        for y in ('AP','VP'):
            assert out[field+'4']+1e-8>=50-out['after_'+field+'_half_'+y]
    for k in ('eligible','delta_AP','delta_VP','lower','AP4','AP6','VP4','VP6','worst4','worst6'):
        assert abs(float(ref[k])-out[k])<1.e-7,(key,name,variant,k,out[k],ref[k])
    assert out['AP4']+out['VP4']+1e-8>=2*out['lower']
    assert out['worst6']>=out['worst4'] and out['worst4']+1e-8>=out['lower']
    return out

def runner(key,choices,known):
    root=roots['work']/'runs/matrix'/key
    lim=roots['bound']/key
    masks=[]
    nfold=5 if key.endswith('5') else 1
    for fold in range(nfold):
        with arrays(root/str(fold)/'test/test.npz') as z:masks.append(z['movable'])
    out=[];evidence=[]
    for layout in ('dedicated','compact')+MIX:
        full=[]
        post={'original':[]}
        if layout in MIX:post.update(disjoint=[],intact=[])
        for fold,ok in enumerate(masks):
            r=root/str(fold)
            with arrays(r/'test'/(layout+'.npz')) as x:
                full.append(responses(x['full'],ok))
                post['original'].append(np.stack([responses(x[a],ok) for a in POLAR]))
            with arrays(r/'fit'/(layout+'.npz')) as x:
                ids={'original':x['chosen'][[0,2]]}
            if layout in MIX:
                with arrays(lim/str(fold)/(layout+'.npz')) as x:
                    for variant,loc,v in zip(('disjoint','intact'),x['choices'],x['scores']):
                        ids[variant]=loc
                        post[variant].append(np.stack([responses(t,ok) for t in v]))
            for variant,loc in ids.items():
                rec=one(choices,key=key,layout=layout,variant=variant,fold=fold)
                for label,c in zip(POLAR,loc):
                    assert rec[label]=='+'.join(str(int(i)+1) for i in c)
                if variant in ('disjoint','intact'):assert not set(loc[0])&set(loc[1])
                if variant=='disjoint':
                    # Storage order in native.write is + then - for each contrast.
                    crossed=all(len(set(pair)&{4,5})==1 and len(set(pair)&{8,9})==1
                                and int(pair[0])%2!=int(pair[1])%2 for pair in loc)
                    evidence.append(dict(key=key,fold=fold,layout=layout,AP=rec['AP'],VP=rec['VP'],
                                         opposite_cross=int(crossed)))
        f=np.concatenate(full,axis=1)
        for v,p in post.items():
            s,t=np.concatenate(p,axis=2)
            out.append(vector_check(key,layout,v,f,s,t,one(known,key=key,layout=layout,variant=v)))
    return out,evidence

def human(key,refs):
    with arrays(roots['joined']/(key+'.npz')) as z:
        t=z['ratings'];mask=(np.abs(t)<=1.0001).all(1)&(t[:,0]*t[:,1]<0)
        assert np.array_equal(mask,z['conflict']) and np.array_equal(mask,z['mask'])
        n=int(mask.sum()); group=len(np.unique(z['group'][mask]))
        h=np.sign(t[mask])
        idx=[z['layouts'].tolist().index(g) for g in ('dedicated','external')]
        d,e=(np.sign(z['effects'][mask,i]) for i in idx)
        assert np.all(h.prod(1)==-1) and np.isfinite([d,e]).all()
        count=(d!=e).sum(1)
        out=dict(key=key,n=n,sources=group,both_same=int((count==0).sum()),
                 audio_only_diff=int(((d[:,0]!=e[:,0])&(d[:,1]==e[:,1])).sum()),
                 vision_only_diff=int(((d[:,0]==e[:,0])&(d[:,1]!=e[:,1])).sum()),
                 both_diff=int((count==2).sum()))
        for side,layout,effect in (('D','dedicated',d),('external','external',e)):
            ref=one(refs,key=key,layout=layout)
            assert (n,group)==(int(ref['n']),int(ref['sources']))
            v=effect*h
            for k,mask2 in dict(joint=(v>0).all(1),swapped=(v<0).all(1),zero=(v==0).any(1),
                               audio=v[:,0]>0,vision=v[:,1]>0,opposed=effect.prod(1)<0).items():
                out[side+'_'+k]=int(mask2.sum())
                assert int(ref[k])==int(mask2.sum())
            out[side+'_same_sign']=int((effect.prod(1)>0).sum())
    return out

def standard():
    initial=roots['base']/'matched/outputs/sims2'
    current=roots['work']/'runs/matrix/sims2/0/test'
    with arrays(initial/'meta.npz') as old,arrays(current/'test.npz') as now:
        assert all(np.array_equal(old[x],now[y]) for x,y in (('idx','idx'),('group','groups'),('y','y')))
        truth=old['humanV'];valid=(np.abs(truth)<=1.0001)&(truth*old['humanT']<0)
        target=np.sign(truth[valid])
        ext=np.sign(polarity(now['ideal_delta'][2,valid].astype('f8')))
        n=int(valid.sum()); group=len(np.unique(old['group'][valid]))
    p={}
    for name in ('initial','ridge'):
        with arrays(initial/('dedicated_'+name+'.npz')) as z:
            w={q:z[q].astype('f8')/4 for q in ('A','V','text','full','VP')}
        p['shap_'+name]=np.sign(polarity(.5*((w['full'][0]-w['A'])+(w['V']-w['text'])))[valid])
        p['direct_'+name]=np.sign(polarity(w['full'][0]-w['VP'][0])[valid])
    with arrays(current/'dedicated.npz') as x:
        p['direct_analytic']=np.sign(polarity(x['full'][0].astype('f8')-x['VP'][0])[valid])
    p['external']=ext
    records=[]
    for name,v in p.items():
        records.append(dict(effect=name,n=n,sources=group,hits=int((v==target).sum()),ties=int((v==0).sum()),
            differs_external=int((v!=ext).sum()),differs_initial_whole=int((v!=p['shap_initial']).sum()),
            differs_analytic_pair=int((v!=p['direct_analytic']).sum()),
            whole_only_hits=int(((p['shap_initial']==target)&(v!=target)).sum()),
            other_only_hits=int(((p['shap_initial']!=target)&(v==target)).sum())))
    return records


def collect_inputs(paths):
    seen={}
    for path in paths:
        for s in path.read_text().splitlines():
            h,name=s.split(maxsplit=1)
            p=(path.parent/name.strip()).resolve()
            for tag,root in roots.items():
                if root in p.parents:
                    seen[tag+'/'+str(p.relative_to(root))]=h
    return seen

def main():
    if not __debug__:raise SystemExit('Use Python without -O.')
    global roots,expected,output
    a=argparse.ArgumentParser(description=__doc__)
    for tag in ('work','joined','bound','base','output'):
        a.add_argument('--'+tag,required=True,type=Path)
    a.add_argument('--manifest',action='append',type=Path,default=[])
    args=a.parse_args()
    os.umask(0o077)
    roots={t:getattr(args,t).resolve() for t in ('work','joined','bound','base')}
    output=args.output.resolve()
    assert not any(output==r or r in output.parents for r in roots.values())
    manifests=[p.resolve() for p in args.manifest]
    expected=collect_inputs(manifests)
    output.mkdir(exist_ok=False,parents=True)
    std=standard()
    save('standard_effect',std)
    print('standard',[(v['effect'],v['hits'],v['ties'],v['differs_initial_whole'],v['differs_analytic_pair']) for v in std],flush=True)
    h=csv_rows(roots['joined']/'conflict_counts.csv')
    labels=[human(k,h) for k in HUMAN]
    save('joint_sign',labels)
    print('signs',[(x['key'],x['n'],x['both_same']) for x in labels],flush=True)
    rows=[];pairs=[];summary=[]
    choices=csv_rows(roots['bound']/'bound_pairs.csv')
    prior=csv_rows(roots['bound']/'bound_results.csv')
    for key in PROTOCOLS:
        data,ev=runner(key,choices,prior)
        rows.extend(data);pairs.extend(ev)
        for variant in ('dedicated','compact','original','disjoint','intact'):
            batch=[q for q in data if q['layout']==variant or q['variant']==variant and q['layout'] in MIX]
            assert len(batch)==(1 if variant in ('dedicated','compact') else 10)
            stats=dict(key=key,variant=variant,layouts=len(batch),eligible=batch[0]['eligible'])
            for k in ('lower','worst6','half_max','delta_AP','delta_VP'):
                a=[z[k] for z in batch]
                for op in (min,median,max):stats[k+'_'+op.__name__]=op(a)
            summary.append(stats)
            if variant=='disjoint':
                print(key,'cross',sum(x['opposite_cross'] for x in ev),'/',len(ev),
                    'half med/max',round(stats['half_max_median'],6),round(stats['half_max_max'],6),flush=True)
    assert len(rows)==len(prior)==224 and len(pairs)==190 and len(summary)==35
    save('physical',rows);save('selections',pairs);save('overview',summary)
    if manifests:
        missing=[name for name in loaded if not name.startswith('base/')and name not in expected]
        assert not missing,missing[:3]
    receipt=dict(python=platform.python_version(),numpy=np.__version__,script=digest(Path(__file__)),
           manifest_checks=[digest(t) for t in manifests],n_inputs=len(loaded),n_hashed_against_manifests=sum(t in expected for t in loaded),
           input_sha256=loaded,output_sha256={p.name:digest(p) for p in sorted(output.glob('*.csv'))})
    (output/'receipt.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print('verified',len(rows),'pooled entries from',len(loaded),'files',flush=True)

if __name__=='__main__':main()
