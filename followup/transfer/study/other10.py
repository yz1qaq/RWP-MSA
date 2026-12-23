"""Add both text reference errors to Table XI's historical four-response protocol."""
from physical10 import *
import neural5 as NN
import program5 as P5
from report10 import response,evaluate
import gc,os,csv
from pathlib import Path

def pack(d,cent):
    assert d.shape[0]==25 and d.shape[1:]==cent.shape
    return np.concatenate([d.astype(float),cent[None].astype(float)])

def compute(a,prev,loc):
    ok=a.ok
    tab=P5.F5/'tables'/a.key
    records=list(csv.DictReader((tab/'withdrawal.csv').open()))
    xroot=P5.F5/'outputs'
    meta=load(prev/'test/test.npz')
    assert np.array_equal(meta['idx'],a.te['idx']) and np.array_equal(meta['movable'],ok)
    paths={}; rows=[];headers={}
    def data(path):
        name=str(path.relative_to(P5.F5))
        paths[name]=digest(path)
        return load(path)
    def add(name,seed,values,cent):
        out=loc/name/str(seed)
        g=response(pack(values['full'],cent['full']),ok)
        for j,target in enumerate(AX):
            r=response(pack(values[target],cent[target]),ok)
            val=evaluate(g,r,j)
            rows.append(dict(dataset=a.key,model=name,seed=seed,action=target,eligible=int(ok.sum()),
                 E4=val[-2],textP=val[4],textN=val[5],E6=val[-1]))
        arrays(out/'anchors.npz',**cent)
    loc.mkdir(parents=True)
    key=a.key
    tr=m.pe.extra(a.tr,'tav')
    center=tr.astype(float).mean(0).astype('f4')
    av=np.broadcast_to(center,(len(ok),len(center))).copy()
    means={k:np.broadcast_to(a.tr[k].astype('f8').mean(0),a.te[k].shape).copy() for k in ('a','v')}
    stored={}
    for mode in ('external','parallel','dedicated','compact'):
        orig=data(xroot/'program'/key/(mode+'.npz'))
        if mode=='external':
            anchor=SimpleNamespace(**{**vars(a),'te':dict(a.te,**means)})
            ideal=m.external(anchor)
            cent={k:ideal[k][0]for k in ['full']+AX}
        else:
            source=P5.P3/key/(mode+'_ridge') if key!='mosei' else P5.PATCH/'program'/key/mode
            cent={}
            for k in ['full']+AX:
                path=source/(k+'.safetensors')
                paths['program/'+mode+'/'+path.name]=digest(path)
                p=load_file(str(path))
                regular=m.logits(a,p,mode)
                # Original saved rows are raw scores divided by four. Check both contrast directions.
                gap=abs((regular.astype('f8')/4-orig[k][0])@BASIS).max()
                assert gap<1e-4,(k,mode,gap)
                cent[k]=m.logits(a,p,mode,av=av).astype('f8')/4
                if mode=='dedicated' and k=='full':
                    stored.update(full=p,actual=orig[k],anchor=cent[k])
        add(mode,0,orig,cent)
    eraser=data(P5.PATCH/'erasure'/key/'maps.npz')
    maps=data(xroot/'erasure'/key/'score.npz')
    centered={'full':stored['anchor']}
    for j,k in enumerate(AX):
        c='a'if j<2 else 'v'
        p={field:eraser['score_'+k+'_'+field]for field in ['mu','sd','read','write']}
        v=P5.transform(means[c],p)
        assert np.abs(v-means[c]).max()<1e-6
        z=m.pe.extra(dict(a.te,**{**means,c:v}),'tav')
        centered[k]=m.logits(a,stored['full'],av=z).astype('f8')/4
    add('dedicated_score',0,dict(maps,full=stored['actual']),centered)
    archive=load(prev/'test/dedicated.npz')
    add('analytic',0,{k:archive[k][:25] for k in ['full']+AX},{k:archive[k][25]for k in ['full']+AX})
    cases=NN.data5(key,'test')
    assert np.array_equal(cases['idx'],meta['idx'])and np.array_equal(cases['movable'],ok)
    zeros=dict(cases,a=np.zeros_like(cases['a']),v=np.zeros_like(cases['v']))
    base=Path(os.environ.get('TRAINED_PATCH_ROOT',str(P5.PATCH/'neural')))
    for mode in ('lora','late','mag'):
        for seed in (17,31,47):
            NN.setup(seed)
            path=base/key/mode/str(seed)/'model.safetensors'
            loc5=NN.path5(key,mode,seed)
            hold=read(loc5/'locked.json')
            assert digest(path)==hold['checkpoint']
            assert hold['train_input']==digest(P5.CACHE/key/'train.npz')
            paths[f'trained/{mode}/{seed}']=hold['checkpoint']
            net=NN.Model(key,mode,cases['a'].shape[1],cases['v'].shape[1])
            status=net.load_state_dict(load_file(str(path)),strict=False)
            assert not status.unexpected_keys and not set(status.missing_keys)&{k for k,p in net.named_parameters()if p.requires_grad}
            net.cuda().eval().requires_grad_(False)
            origpath=NN.OUT/'neural'/key/mode/str(seed)
            assert digest(origpath/'scores.npz')==read(origpath/'complete.json')['output']
            obs=data(origpath/'scores.npz')
            regular=NN.predict(net,NN.packed(cases))
            delta=float(np.abs(regular-obs['raw']).max())
            headers[mode+str(seed)]=dict(max_abs=delta,different=int(np.sum(regular.argmax(1)!=obs['raw'].argmax(1))))
            assert delta<.0001 and headers[mode+str(seed)]['different']==0
            new=NN.packed(zeros)
            start=NN.predict(net,new)
            if mode=='mag':
                after=[NN.predict(net,new,skip=j) for j in [0,1]]
                cent={'full':start,**{k:after[j//2]for j,k in enumerate(AX)}}
                actual={'full':obs['full'],**{k:obs['without_'+k[0]]for k in AX}}
            else:
                assert net.a.bias is None and net.v.bias is None
                parts=NN.predict(net,new,parts=True)
                assert (parts[:,1:]==0).all()
                cent={'full':start,**{k:start.copy()for k in AX}}
                assert np.array_equal(NN.predict(net,new,skip=2),start)
                actual=obs
            add(mode,seed,actual,cent)
            print(key,mode,seed,headers[mode+str(seed)],flush=True)
            del net
            gc.collect();torch.cuda.empty_cache()
    assert m.parameter_sha(a.net)==a.state
    for r in records:
        batch=[b for b in rows if b['model']==r['model']and b['action']==r['action']]
        if not batch:continue
        e=float(np.mean([b['E4']for b in batch]))
        assert abs(e-float(r['E']))<1e-6,(r['model'],r['action'],e,r['E'])
    assert len(rows)==60
    put(loc/'source.json',dict(network=a.state,match=headers,inputs=paths,results=rows))
    with (loc/'six.csv').open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def study(a,src,loc):
    compute(a,src,loc)
