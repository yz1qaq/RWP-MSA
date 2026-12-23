"""Separate the training-template detector from changes to the score and offset fits."""
from bank8 import *
from templates8 import fit,known,hold,prompts
def feature(a,name,split,d):
    m.n.PROMPTS['zh'][0]=prompts[name]
    data=a.tr if split=='ft' else a.te
    if name=='P0':return getattr(a,split)
    if name in known:
        state=load(Path(os.environ['F'])/'cache/prompts'/name/(split+'.npz'))
        assert np.array_equal(state.pop('idx'),data['idx'])
        return state
    out=d/'cache'/name/(split+'.npz')
    if out.exists():return load(out)
    g=m.n.feats(a.net,a.t,'zh',data['text'],temp=0,features=True)
    z=dict(pre=g['pre'],logits=g['logits'])
    arrays(out,**z)
    return z

def fitbank(a,d):
    s=m.n.centerall('host',len(a.tr['y']))
    neg,plain=m.n.counterexamples(a.net,a.t,a.tr['text'][s])
    X=[];Y=[]
    for name in fit:
        z=feature(a,name,'ft',d)
        X.append(z['pre']);Y.append(z['logits'])
    def detector(positive):
        x=np.vstack([p[s]for p in positive])
        nt=np.tile(np.vstack([neg,plain]),(len(positive),1))
        y=np.r_[np.ones(len(x)),-np.ones(len(nt))]
        # Replicates of the negative set maintain the relative weights.
        w,b=m.n.affine(np.vstack([x,nt]),y,.25*len(positive))
        return np.r_[w,b].astype('f4')
    assert np.allclose(detector(X[:1]),a.M['G'],atol=4e-6)
    newg=detector(X)
    old,_=calibrate(a,a.M,method='fd')
    single=bank(old)
    archived=load_file(str(m.P3/'sims2'/'dedicated_ridge/full.safetensors'))
    assert all(torch.equal(v,archived[k])for k,v in single.items())
    gate=dict(old,G=newg)
    test=bank(gate)
    assert all(torch.equal(test[k],v) for k,v in single.items() if k not in ['W1','b1'])
    x=np.vstack(X)
    l=np.vstack(Y)
    gold=np.tile(np.eye(3)[a.tr['y']],(len(X),1))
    # Each clip has the same overall weight. No duplicate response target is counted as a new example.
    M=dict(a.M,G=newg,t=m.n.matfit(x,gold,len(X)),old=m.n.matfit(x,l@a.M['B'],.05*len(X)))
    a0=SimpleNamespace(**{**vars(a),'ft':dict(pre=x,logits=l),'tr':{k:np.concatenate([a.tr[k]]*len(X),axis=0)for k in ('a','v','y')}})
    pooled,A=calibrate(a0,M,method='exact')
    arrays(d/'shared_fit.npz',jac=A,sampled_training=s,gate=newg)
    return dict(single=old,detector=gate,shared=pooled)

@torch.inference_mode()
def run(key):
    assert key=='sims2'
    a=dataset(key)
    assert m.n.PROMPTS['zh'][0]==fit['P0']
    d=ROOT/'prompts'
    for name,x in prompts.items():assert a.t.encode(x,add_special_tokens=False).count(a.t.mask_token_id)==1
    variants=fitbank(a,d)
    m.n.PROMPTS['zh'][0]=fit['P0']
    controls=m.n.counterexamples(a.net,a.t,a.te['text'])
    results=[];axes=[];det=[]
    for arm,M in variants.items():
        for i,h in enumerate(controls):
            z=h@M['G'][:-1]+M['G'][-1]
            det.append(dict(arm=arm,control=['mask','context'][i],n=len(z),pos=int((z>0).sum()),above_half=int((z>.5).sum()),mean=z.mean()))
            arrays(d/'control'/(arm+str(i)+'.npz'),gate=z)
    for name,text in prompts.items():
        g=feature(a,name,'fe',d)
        v=SimpleNamespace(**{**vars(a),'fe':g})
        for arm,M in variants.items():
            rec,details,raw,p,nat=evaluate(v,M,do_native=True)
            if arm=='single' and name in ('P0','Grade','P2'):
                prev=load(Path(os.environ['F'])/'outputs/prompts'/name/('original' if name=='P0'else'fixed')/'scores.npz')
                exact=m.all_scores(v,{'full':p},'dedicated')['full'].astype('f8')/4
                assert np.array_equal(exact,prev['full']),(name,abs(exact-prev['full']).max())
                # The rest of R8 uses the vectorized 4-bundle replay. Test its separate numerical tolerance.
                gap=abs(raw['full'].astype('f8')/4-exact).max()
                assert gap<0.0001 and np.array_equal(raw['full'][0].argmax(1),exact[0].argmax(1)),(name,gap)
                rec['bundle_gap']=gap
            gate=g['pre']@M['G'][:-1]+M['G'][-1]
            tag='fit' if name in fit else ('known'if name in known else'hold')
            results.append(dict(prompt=name,split=tag,arm=arm,positive=int((gate>0).sum()),over_half=int((gate>.5).sum()),mean=gate.mean(),median=np.median(gate),**rec))
            axes.extend([dict(prompt=name,split=tag,arm=arm,**q)for q in details])
            archive(v,d/name/arm,M,p,dict(raw,gate=gate),nat)
            summary((name,arm,round(rec['macro'],3),round(rec['accuracy'],3),int((gate>0).sum()),rec['emax']))
            assert m.parameter_sha(a.net)==a.state
    table('detector_controls',det)
    table('prompt_metrics',results)
    table('prompt_details',axes)
if __name__=='__main__':run(sys.argv[1])
