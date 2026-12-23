"""Task scores, paired off-task forward passes, and restoration checks on native Qwen3."""
from q8build import *
import offtask6 as off

def prepared(ds):
    src=q6.patches(ds)
    home=ROOT/'qbuild'/ds
    ledger=read(home/'ledger.json')
    patches={}
    for f,h in ledger['files'].items():
        assert digest(home/f)==h
        if f.endswith('.safetensors'):
            p=load_file(str(home/f))
            assert not any(torch.count_nonzero(p[x]).item() for x in ("bias","up_bias"))
            patches[f.split('.')[0]]=p
    assert len(patches)==6
    return src,patches,ledger

def scoring(ds,net,tr,te,M,src,patches,root):
    all_scores=[]
    byaxis=[]
    ext=q.external(te,M)
    y=te.z['y']
    eligible=te.z['movable']
    mean0=np.broadcast_to(tr.av.astype(float).mean(0).astype('f4'),te.av.shape).copy()
    av=np.concatenate([q.versions(te,'full'),mean0[None]],axis=0)
    old=src['pretrained']
    for prec in ['bf16','fp32last']:
        q.change_type(net,prec)
        for label,p in patches.items():
            simple=label in ['base12','base14']
            if simple:prior=load(Path(os.environ['F'])/'outputs/centering'/ds/('original12' if label=='base12'else'subtract14')/(prec+'.npz'))
            raw={}
            for act in ['full',*q.AX,'text','rollback']:
                part=q.edit(p,old,act)
                one=act in ['text','rollback']
                val=q.calc(net,te,te.av[None]if one else av,part,prec)
                if one:raw[act]=val[0]
                else:raw[act],raw['ref_'+act]=val[:-1],val[-1]
                if simple:assert np.array_equal(raw[act],prior[act]),(ds,act,prec,label,abs(raw[act]-prior[act]).max())
            q6.check(net,old,14)
            rows,spec,whole,diff=q.nativecheck(net,te,p,prec,q.qbatches(te.t['length'])[::max(1,len(te.x)//48)][:3])
            q.write5(net,old)
            q6.check(net,old,14)
            assert len(rows)>0
            hi=abs(raw['full'][0,rows]-spec)
            native=int((raw['full'][0,rows].argmax(1)!=whole.argmax(1)).sum())
            scores={k:v.astype(float)/4 for k,v in raw.items()}
            ref=scores['full'][0]
            wanted={k:ref-(ext['full']-ext[k])for k in q.AX}
            ef=q.diagnostic(scores,y,eligible,scores['full'],wanted)
            f1,acc=score(y,ref)
            tf1,tacc=score(y,scores['text'])
            def A(act):return scores['ref_'+act][eligible]@M['basis']
            norm=rms(A('full'),0)
            for k in q.AX:
                z=100*rms(A(k)-A('full'),0)/norm
                ef[k].update(text_P=z[0],text_N=z[1],E6=max(ef[k]['E'],z.max()))
                byaxis.append(dict(data=ds,prec=prec,arm=label,**ef[k]))
            amp=te.x@p['up'][0].numpy()
            row=dict(data=ds,prec=prec,arm=label,n=len(y),movable=int(eligible.sum()),slots=len(p['slots']),task_mean=amp.mean(),task_rmse=rms(amp-1),task_gt_half=100*(amp>.5).mean(),F1=f1,acc=acc,text_F1=tf1,text_acc=tacc,match=100*np.mean(ref.argmax(1)==ext['full'].argmax(1)),E=max(t['E']for t in ef.values()),E6=max(t['E6']for t in ef.values()),gaps=sum(t['disagreements']for t in ef.values()),checks=4*len(y),tie=100*float(np.mean(np.sum(ref==ref.max(1,keepdims=True),1)>1)),native_n=len(rows),native_different=native,all_label_max=hi.max(),direct_label_max=abs(spec-whole).max(),prefix_max=diff,reference_verified=simple)
            all_scores.append(row)
            arrays(root/(prec+'_'+label+'.npz'),**raw,native_spec=spec,native_all=whole,idx=te.z['idx'],rows=rows,targets=y,group=te.z['group'],order=te.z['order'],eligible=eligible,external=ext['full'],u=amp)
            summary((ds,prec,label,*[round(row[k],5)for k in ['F1','match','E','E6']],native,len(rows)))
        q.change_type(net,'bf16')
        q6.check(net,old,14)
    return all_scores,byaxis

def offread(ds,net,src,patches,root):
    lang='zh' if ds=='standard'else'en'
    z=off.read_z(lang)
    order=q6.batches(z['lengths']-1)
    n=len(z['gold'])
    seen=np.zeros(n,dtype=bool)
    W=net.lm_head.weight
    pool={}
    for j,ids in enumerate(order):
        x,m,where,loc,truth=off.for_batch(z,ids)
        assert not seen[loc].any() and len(np.unique(loc))==len(loc)
        seen[loc]=True
        before=off.batch_forward(net,x,m,where)
        for label,key in [('base12','original12'),('base14','subtract14')]:
            arm='trigger'+label
            mod=dict(src)
            mod[key]=patches[arm]
            captured=[]
            with q6.installed(net,'bf16',mod,key):
                hook=q6.layer(net).up_proj.register_forward_hook(lambda f,i,o:captured.append(q.convert(o[where][:,mod[key]['slots'][0].item()])))
                try:after=off.batch_forward(net,x,m,where)
                finally:hook.remove()
            restored=off.batch_forward(net,x,m,where)
            row=off.compare_states(before,after,truth,W)
            row.update(off.rollback(before,restored,W))
            assert all(np.all(row[key]==0)for key in row if key.startswith('restored_'))
            assert len(captured)==1
            row.update(gate=captured[0])
            off.put(pool,arm,loc,n,row)
        if j%5==0:summary((ds,'off',j,len(order)))
    assert seen.all()
    rec=[]
    for k,name in [('triggerbase12','original12'),('triggerbase14','subtract14')]:
        row=pool[k]
        prior=load(Path(os.environ['R6'])/'arrays/offtask'/(ds+'_'+name+'_bf16.npz'))
        for field in ['base','nll_base','ties_base']:
            assert np.array_equal(prior[field],row[field]),(ds,k,field)
        for which,flag in [('all',np.ones(len(z['lengths']),dtype=bool)),('unique',z['fresh'])]:
            idx=np.flatnonzero(flag)
            npos=z['lengths'][idx]-1
            b=rng('bootstrap/'+lang+which).multinomial(len(idx),np.ones(len(idx))/len(idx),5000)
            nboot=b@npos
            def mean(val):
                obs=np.add.reduceat(val.astype(float),z['offsets'][:-1])[idx]
                return obs.sum()/npos.sum(), b@obs/nboot
            orig,_=mean(row['nll_base'])
            prev,p_rep=mean(prior['base']==prior['edit'])
            trig,t_rep=mean(row['base']==row['edit'])
            old,old_b=mean(prior['nll_edit'])
            new,new_b=mean(row['nll_edit'])
            d1,d2=ci((t_rep-p_rep)*100)
            l1,l2=ci(np.exp(new_b)-np.exp(old_b))
            r=dict(data=ds,arm=k,split=which,rows=len(idx),tokens=npos.sum(),top_before=100*prev,top_after=100*trig,d_top=100*(trig-prev),d_low=d1,d_high=d2,ppl_base=np.exp(orig),ppl_before=np.exp(old),ppl_after=np.exp(new),ppl_change=np.exp(new)-np.exp(old),ppl_lo=l1,ppl_hi=l2,kl_before=mean(prior['kl'])[0],kl_after=mean(row['kl'])[0],gate_rms=np.sqrt(mean(row['gate']**2)[0]),abs_half=100*mean(np.abs(row['gate'])>.5)[0],rollback_logit_mismatches=row['restored_logits'].sum())
            rec.append(r)
            if which=='all':summary(r)
        arrays(root/('off_'+k+'.npz'),**row,lengths=z['lengths'],fresh=z['fresh'])
    return rec

@torch.inference_mode()
def run(ds,mode='both'):
    src,patches,ledger=prepared(ds)
    tr,te,suffix,M=inputs(ds)
    net,before=getnet(ds)
    assert before==ledger['model']
    q6.check(net,src['pretrained'],14)
    d=ROOT/'qeval'/ds
    if mode in ['both','task']:
        tpath=d/'task'
        records,details=scoring(ds,net,tr,te,M,src,patches,tpath)
        assert q6.digest(net)==before
        table('qtask_'+ds,records);table('qax_'+ds,details)
        put(tpath/'ledger.json',dict(sha=before,files={p.name:digest(p)for p in tpath.iterdir()}))
    if mode in ['both','off']:
        opath=d/'off'
        rec=offread(ds,net,src,patches,opath)
        assert q6.digest(net)==before
        table('qoff_'+ds,rec)
        put(opath/'ledger.json',dict(sha=before,files={p.name:digest(p)for p in opath.iterdir()}))
    summary((ds,'restored',before))
if __name__=='__main__':run(*sys.argv[1:])
