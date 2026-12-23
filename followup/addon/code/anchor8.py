"""Physical subset responses to a neutral auxiliary input and within-source text changes."""
from common8 import *
import torch,matched3 as m,enum3 as e, budget4 as b
from budget_stats4 import blocks,scores
from lib4 import grouptotal,AX,BASIS,out4
from itertools import combinations

NAMES=["dedicated_ridge","compact_ridge"]+["own"+str(i)for i in range(10)]
@torch.inference_mode()
def extract(key):
    profile()
    a=m.inputs(key)
    h,av,_=e.make_data(a)
    train_av=m.pe.extra(a.tr,'tav')
    center=train_av.astype('f8').mean(0).astype('f4')
    baseline=np.broadcast_to(center,av.shape).copy()
    donor=a.order.astype('i8')
    assert np.all(np.sort(donor,axis=1)==np.arange(len(av)))
    assert np.all(a.te['group'][donor]==a.te['group'])
    assert np.all(a.te['block'][donor]==a.te['block'])
    inv=donor.argsort(1)
    # Evaluating (text[k],av[inv[k]]) then gathering row donor[i] keeps av[i] unchanged.
    X=m.n.as32(np.concatenate([av[None],baseline[None],av[inv]]),a.net)
    args=(h,av,X)
    base=out4/'budget'/key
    path=ROOT/'anchors'/key
    by=np.unique(a.te['group'][a.ok],return_inverse=True)[1].reshape(-1)
    n=len(a.te['idx'])
    assert len(donor)==12
    def signals(p):
        s=e.score(a,args,p)
        q=s[2:][np.arange(len(donor))[:,None],donor]
        return s[0],s[1],q
    tests=[]
    for name in NAMES:
        tic=time.monotonic()
        folder=base/name
        dest=path/(name+'.npz')
        if dest.exists() and dest.with_suffix('.json').exists():
            assert read(dest.with_suffix('.json'))['sha']==digest(dest)
            continue
        p=b.getpatch(key,name)
        old=m.pe.backup(a.net,p["positions"])
        ref=load(folder/"sums.npz")
        dec=load(folder/"decisions.npz")
        assert digest(folder/"sums.npz")==read(folder/"verified.json")["sums_sha256"]
        assert np.array_equal(ref['idx'],a.te['idx'])and np.array_equal(ref['slots'],p['positions'].numpy())
        assert np.array_equal(ref["groups"],np.unique(a.te['group'][a.ok]))
        mask=ref['restore']
        actual=np.empty((n,len(mask)),dtype='i1')
        raw,zero,rep=signals(p)
        assert np.isfinite(rep).all()
        full_d=(raw[None].astype(float)-rep)@BASIS
        full_z=zero.astype(float)@BASIS
        tv=rms(full_d[:,a.ok],(0,1))
        max_gap=float(abs(raw-ref["full"][0]).max())
        assert max_gap<.0001 and np.array_equal(raw.argmax(1),dec['model_pred'])
        verify=check_patch(a,p,zero,baseline)
        h0=a.fe["pre"]
        for r in [0,11]:
            g=m.logits(a,p,h=h0[donor[r]],av=av)
            assert abs(g-rep[r]).max()<.001
        den=grouptotal(by,np.column_stack([full_z**2,np.mean(full_d**2,0)])[a.ok])
        sums=np.empty((len(mask),len(den),4))
        anchor=np.empty((len(mask),n,2),dtype='f4')
        tests=[]
        for i,item in enumerate(mask):
            q=m.ad.replace(p,old,list(np.flatnonzero(item)))
            raw1,z1,r1=signals(q)
            assert m.pe.is_back(a.net,old)
            actual[:,i]=raw1.argmax(1)
            a1=z1.astype(float)@BASIS
            d1=(raw1[None].astype(float)-r1)@BASIS
            anchor[i]=a1
            v=np.column_stack([(a1-full_z)**2,np.mean((d1-full_d)**2,0)])
            sums[i]=grouptotal(by,v[a.ok])
            if i in (0,len(mask)-1)or (name=='dedicated_ridge' and item.sum()==2 and any(np.all(item[k:k+2])for k in range(0,12,2))):
                tests.append(dict(i=i,**check_patch(a,q,z1,baseline,7)))
        mismatch=(actual!=dec["actual"]).sum()
        assert not mismatch,mismatch
        assert m.parameter_sha(a.net)==a.state
        arrays(dest,anchor=anchor,base=full_z,den=den,sums=sums,slot=ref['slots'],groups=ref['groups'],restore=mask,mean= center,full_text_differences=full_d,swaps=donor,idx=ref['idx'])
        meta=dict(key=key,layout=name,sha=digest(dest),source_sha=digest(folder/'sums.npz'),candidate_decisions=n*len(mask),changes=int(mismatch),full_max_diff=max_gap,checks=tests,base_check=verify,donor_rms=tv,seconds=time.monotonic()-tic)
        put(dest.with_suffix('.json'),meta)
        summary((key,name,len(mask),tv,round(meta['seconds'],2)))
    print(key,"complete")

if __name__=="__main__":extract(sys.argv[1])
