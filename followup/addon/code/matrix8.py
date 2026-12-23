"""Train-only pair selection with analytic calibration and two anchor levels on all core panels."""
from bank8 import *
import source4 as cv
from itertools import combinations
from lib4 import AX,BASIS,dresp

def references(key):
    if key not in cv.TASKS:
        a=dataset(key)
        a.fold=0;a.ds=key
        a.seed='split/'+(a.tag if key!='crema'else 'crema3_actor_script')
        return [a]
    ds,pol=cv.TASKS[key]
    tag=m.pe.ident(ds,3,pol,'confirm')
    z,h=m.pe.data_for(ds,3,'confirm',pol)
    net,t,lang,ix=m.pe.prepare(ds)
    state=m.parameter_sha(net)
    work=[];held=set();groups=set()
    for f,i,j in m.pe.split_indices(ds,z,pol,'confirm'):
        loc=cv.patches/'cv'/key/str(f)
        prior=read(loc/'locked.json')
        assert state==prior['encoder']
        assert digest(loc/'rule.npz')==prior['hashes']['rule.npz']
        tr,te=m.part(z,i),m.part(z,j)
        ft,fe=m.part(h,i),m.part(h,j)
        assert not set(tr['group'])&set(te['group']) and not set(te['group'])&groups
        groups.update(te['group']);held.update(te['idx'])
        original=load(loc/'train_idx.npz')
        assert np.array_equal(tr['idx'],original['idx'])
        old=load(loc/'rule.npz')
        fresh,_=m.pe.fit_components(net,t,lang,3,tr,ft,'tav')
        fresh=m.ad.routed_mat(fresh,net,tr,ft,3,'tav')
        gap=max(abs(old[k]-fresh[k]).max()for k in fresh)
        assert gap<5e-5,gap
        J,ok=m.rr.rearrange(ds,te,tag,f)
        work.append(SimpleNamespace(key=key,ds=ds,fold=f,tag=tag,tr=tr,te=te,ft=ft,fe=fe,net=net,t=t,lang=lang,ix=ix,state=state,order=J[499:511],ok=ok,M=old,seed='cv4/'+tag+'/'+str(f)))
    assert len(work)==5 and len(held)==len(z['idx'])
    return work

def pair_fit(a,layout):
    net=a.net
    M=a.M
    more={}
    if layout in ('dedicated','compact'):
        ops=m.actions(M,layout,net)
        p,txt=ops['full'],ops['text']
    else:
        p,part=m.fc.mixed(M,'tav',a.tr,a.seed+'/'+(layout if a.key in cv.TASKS else layout[3:]))
        more.update({'partition_'+k:v for k,v in part.items()})
        txt=m.ad.replace(p,m.pe.backup(net,p['positions']),list(range(4,12)))
    s=m.n.centerall('host',len(a.tr['y']))
    av=m.pe.extra(m.part(a.tr,s),'tav')
    x=torch.cat([m.fc.installed_states(net,a.ft['pre'][s],av,v)for v in (txt,p)])
    A=jacob(a,x,M,'exact')
    V=ridge(A,M['V'])
    coeff=dict(M,V=V)
    if layout in ('compact','dedicated'):
        ops=m.actions(coeff,layout,net)
        p,txt=ops['full'],ops['text']
    else:
        p['W2']=m.ad.bank(coeff,'tav')['W2']
        txt=m.ad.replace(p,m.pe.backup(net,p['positions']),list(range(4,12)))
    return p,txt,dict(probe=a.tr['idx'][s],V=V,cross=A.mean(0),**more)

def inputs(a):
    arr=e.make_data(a)
    avg=m.pe.extra(a.tr,'tav').astype(float).mean(0).astype('f4')
    h,av,bundle=arr
    return h,av,torch.cat([bundle,m.n.as32(np.broadcast_to(avg,av.shape).copy(),a.net)[None]])
def responses(a,val):
    return np.concatenate([dresp(val[:25]),np.broadcast_to(val[25].astype(float)@BASIS,(12,len(a.ok),2))],-1)[:,a.ok]
def pair_search(a,pr,p):
    full=e.score(a,pr,p)
    old=m.pe.backup(a.net,p['positions'])
    base=responses(a,full)
    den=rms(base,(0,1))
    assert (den>0).all()
    pairs=list(combinations(range(len(p['positions'])),2))
    vals=[]
    for ij in pairs:
        q=m.ad.replace(p,old,list(ij))
        x=e.score(a,pr,q)
        st=responses(a,x)
        vals.append([100*rms(st,(0,1))/den,100*rms(st-base,(0,1))/den])
    stat=np.array(vals)
    allerr=np.stack([np.where(np.arange(6)==i,stat[:,0],stat[:,1])for i in range(4)],axis=1)
    e4=allerr[:,:,:4].max(2);e6=allerr.max(2)
    return dict(pairs=np.array(pairs),den=den,relative=allerr,minimum=e6.min(0),best=np.array(pairs)[e6.argmin(0)],best4=np.array(pairs)[e4.argmin(0)])
def fit(a,d):
    args=cv.fixed_train(a.tr,a.ft,a.M,a.key,a.ds,a.fold,a.tag)
    pm=SimpleNamespace(**{**vars(a),**args})
    va=inputs(pm)
    assert np.isin(pm.te['idx'],a.tr['idx']).all()
    ref=None
    if a.key in cv.TASKS:
        ref=cv.patches/'cv'/a.key/str(a.fold)
        z=load(ref/'selection_input.npz')
        assert np.array_equal(z['idx'],pm.te['idx'])and np.array_equal(z['order'],pm.order)
    arrays(d/'input.npz',idx=pm.te['idx'],order=pm.order,group=pm.te['group'],block=pm.te['block'],train_ids=a.tr['idx'])
    arrays(d/'rule.npz',**a.M)
    save_file(m.pe.backup(a.net,a.M['slots']),str(d/'old.safetensors'))
    for layout in cv.LAYOUTS:
        p,txt,params=pair_fit(a,layout)
        if ref:
            old=load_file(str(ref/layout/'full.safetensors'))
            assert all(torch.equal(x,old[k])for k,x in p.items() if k!='W2')
        scores=pair_search(pm,va,p)
        assigned=np.arange(4,12).reshape(4,2)
        chosen=assigned if layout=='dedicated'else scores['best']
        arrays(d/(layout+'.npz'),**scores,chosen=chosen,**params)
        save_file(p,str(d/(layout+'.safetensors')))
        save_file(txt,str(d/(layout+'_text.safetensors')))
    assert m.parameter_sha(a.net)==a.state
    put(d/'locked.json',dict(state=a.state,files={p.name:digest(p)for p in d.iterdir()}))
    summary((a.key,a.fold,'fit done'))
def test(a,d,loc):
    ledger=read(d/'locked.json')
    assert ledger['state']==a.state and all(digest(d/k)==v for k,v in ledger['files'].items())
    assert not np.intersect1d(load(d/'input.npz')['train_ids'],a.te['idx']).size
    pr=inputs(a)
    x,av=head_targets(a,a.M)
    raw=x+av.sum(0)
    target=av@BASIS
    ideal_delta=np.stack([target[j//2,:,j%2,None]*BASIS[None,:,j%2]for j in range(4)])
    arrays(loc/'test.npz',y=a.te['y'],idx=a.te['idx'],groups=a.te['group'],movable=a.ok,order=a.order,target=raw,ideal_delta=ideal_delta,text=x)
    audit=[]
    for layout in cv.LAYOUTS:
        p=load_file(str(d/(layout+'.safetensors')))
        txt=load_file(str(d/(layout+'_text.safetensors')))
        chosen=load(d/(layout+'.npz'))['chosen']
        old=m.pe.backup(a.net,p['positions'])
        data={'text':m.logits(a,txt)}
        for j,key in enumerate(AX+['full']):
            q=p if j==4 else m.ad.replace(p,old,chosen[j].tolist())
            # Keep the historical 25-bundle GEMM shapes. Evaluate the mean anchor separately.
            result=np.concatenate((e.score(a,(pr[0],pr[1],pr[2][:25]),q),m.logits(a,q,av=pr[2][25].cpu().numpy())[None]),axis=0)
            if layout=='dedicated' and a.key not in cv.TASKS:
                joined=e.score(a,pr,q)
                gap=float(abs(joined-result).max())
                assert gap<.0001 and np.array_equal(joined[0],result[0]),gap
            data[key]=result
            if key in ('full','VP'):
                audit.append(dict(layout=layout,operation=key,**check_patch(a,q,result[0],pr[1],11)))
        if layout=='dedicated' and a.key not in cv.TASKS:
            ref=load(ROOT/'calibration'/a.key/'exact'/'out.npz')
            assert all(np.array_equal(data[k][:25],ref[k])for k in AX+['full'])
        if layout=='dedicated' and a.key in cv.TASKS:
            ref=load(cv.out4/'cv'/a.key/str(a.fold)/'meta.npz')
            assert np.array_equal(a.order,ref['order'])and np.array_equal(a.ok,ref['movable'])
        arrays(loc/(layout+'.npz'),**data)
        assert m.pe.is_back(a.net,old)
    assert m.parameter_sha(a.net)==a.state
    put(loc/'verified.json',dict(state=a.state,fit=digest(d/'locked.json'),checks=audit,files={p.name:digest(p)for p in loc.iterdir()}))
    summary((a.key,a.fold,'test done'))
@torch.inference_mode()
def run(key):
    profile()
    work=references(key)
    base=ROOT/'matrix'/key
    for a in work:
        d=base/str(a.fold)/'fit'
        if not (d/'locked.json').exists():fit(a,d)
    for a in work:
        d=base/str(a.fold)
        if not (d/'test/verified.json').exists():test(a,d/'fit',d/'test')
if __name__=='__main__':run(sys.argv[1])
