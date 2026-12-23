"""Nominal emotion classes on exactly the same examples. No appeal to sentiment ordering."""
from bank8 import *
from scipy.linalg import helmert
import csv
def labels(a):
    names=['anger','disgust','fear','joy','neutral','sadness']
    ids={}
    if a.key=='crema':
        src=load(m.K3/'crema.npz')
        mapping=dict(zip(('ANG','DIS','FEA','HAP','NEU','SAD'),names))
        for item in src['ids']:
            lab=item.split('_')[2]
            assert lab in mapping;ids[item]=mapping[lab]
    else:
        assert a.key=='meld'
        names+=['surprise']
        src=m.pe.readcache('meld')
        for split in ('train','test'):
            with (Path(os.environ['B'])/'classic'/'inputs/csv'/(split+'_sent_emo.csv')).open(encoding='utf-8-sig') as f:
                for row in csv.DictReader(f):
                    k=split+'/dia'+str(int(row['Dialogue_ID']))+'_utt'+str(int(row['Utterance_ID']))
                    assert k not in ids
                    ids[k]=row['Emotion']
    targets={}
    for name,g in [('train',a.tr),('test',a.te)]:
        v=g['idx']
        assert (src['split'][v]==name).all() and np.array_equal(src['text'][v],g['text'])
        assert np.array_equal(np.sign(src['reg'][v]).astype(int)+1,g['y'])
        y=np.asarray([names.index(ids[t])for t in src['ids'][v]],dtype=np.int64)
        assert set(y)==set(range(len(names)))
        targets[name]=dict(g,y=y)
    toks=[a.t.encode(s,add_special_tokens=False)for s in names]
    assert all(len(t)==1 and t[0]!=a.t.unk_token_id for t in toks),toks
    ix=[t[0]for t in toks]
    assert len(set(ix))==len(ix)
    return names,SimpleNamespace(**{**vars(a),'tr':targets['train'],'te':targets['test'],'ix':ix})

def prepare(a):
    n=m.n;net=a.net
    k=len(a.ix)
    Y=np.eye(k)[a.tr['y']]
    B=helmert(k).T.copy()
    assert np.allclose(B.T@B,np.eye(k-1))and np.allclose(B.sum(0),0)
    s=n.centerall('host',len(Y))
    x=a.ft['pre']
    X=n.as32(x,net)
    I,O,L=n.modules(net)
    pp=net.cls.predictions
    z=pp.transform
    mat=(pp.decoder.weight[a.ix]*z.LayerNorm.weight)@z.dense.weight
    U=(mat*L.weight).T@n.as32(B,net)
    U=torch.linalg.qr(U-U.mean(0),mode='reduced').Q
    P=torch.cat([n.residual(net,t)for t in X.split(512)])
    logits=n.lm(net,L(P),a.ix)
    b=n.as32(B,net)
    K=torch.stack([((n.lm(net,L(P[s]+u),a.ix)-logits[s])@b).mean(0)for u in U.T]).cpu().numpy().astype(float)
    V=np.linalg.solve(K,U.T.cpu().numpy()).T
    M=dict(slots=np.asarray([],dtype=int),B=B,V=V,G=a.M['G'],old=n.matfit(x,logits.cpu().numpy()@B,.05))
    for c in 'tav':
        w=n.matfit(x if c=='t'else a.tr[c],Y,1.,c!='t')
        if c!='t':w[-1]-=Y.mean(0)
        M[c]=w
    M=m.ad.routed_mat(M,net,a.tr,a.ft,k,'tav')
    assert len(M['slots'])==6*(k-1) and np.array_equal(M['slots'][:12],a.M['slots'])
    return M,np.linalg.cond(K),K
def tic():
    torch.cuda.synchronize()
    return time.perf_counter()
@torch.inference_mode()
def run(key):
    a=dataset(key)
    names,c=labels(a)
    timings=[]
    for i in range(4):
        start=tic();old,cond,K=prepare(c);mid=tic()
        M,J=calibrate(c,old);cal=tic()
        p=bank(M)
        prior=m.pe.backup(a.net,p['positions'])
        with m.n.written(a.net,p):
            assert not m.pe.is_back(a.net,prior)
        assert m.pe.is_back(a.net,prior)
        end=tic()
        timings.append(dict(data=key,rep=i,warmup=i==0,fit=mid-start,cal=cal-mid,write=end-cal,seconds=end-start))
    d=ROOT/'nominal'/key
    rows=[];axes=[];labeltab=[];per=[];cmrows=[]
    for arm,mat in [('uncalibrated',old),('analytic',M)]:
        rec,byaxis,raw,patch,nat=evaluate(c,mat,do_native=True)
        rows.append(dict(data=key,arm=arm,condition=cond,seconds=np.median([x['seconds']for x in timings[1:]]),**rec))
        axes.extend([dict(data=key,arm=arm,**q)for q in byaxis])
        arc=d/arm
        archive(c,arc,mat,patch,raw,nat)
        for role,pr in [('embedded',raw['full'][0]),('external',raw['external'])]:
            k=len(names)
            y=c.te['y']
            cm=np.bincount(y*k+pr.argmax(1),minlength=k*k).reshape((k,k))
            for i,name in enumerate(names):
                info=dict(data=key,arm=arm,role=role,word=name)
                f=200*cm[i,i]/max(1,cm[i].sum()+cm[:,i].sum())
                per.append(dict(**info,actual=cm[i].sum(),predicted=cm[:,i].sum(),correct=cm[i,i],F1=f))
                cmrows.append(dict(**info,**dict(zip(names,cm[i]))))
        assert m.parameter_sha(c.net)==a.state
        summary((arm,rows[-1]))
    B=M['B']
    for i,name in enumerate(names):
        labeltab.append(dict(data=key,word=name,word_id=c.ix[i],train=int((c.tr['y']==i).sum()),test=int((c.te['y']==i).sum()),**{'axis_'+str(j+1):v for j,v in enumerate(B[i])}))
    arrays(d/'fit.npz',jac=J,probe=K,train_ids=c.tr['idx'],ytrain=c.tr['y'])
    for name,tab in [('scores',rows),('times',timings),('units',axes),('classes',per),('labels',labeltab),('confusion',cmrows)]:
        table('nominal_'+name+'_'+key,tab)
if __name__=='__main__':run(sys.argv[1])
