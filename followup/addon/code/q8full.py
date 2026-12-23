"""All examples through the actual Qwen3 model, with side inputs only at each final position.
Read all vocabulary rows with native shapes and check rollback against shape-matched originals."""
from q8eval import *
import task6
@torch.inference_mode()
def main():
    net,before=getnet('standard')
    results=[]
    for ds in ('standard','meld','mosei'):
        src,patches,ledger=prepared(ds)
        assert ledger['model']==before
        tr,te,s,M=inputs(ds)
        z,ids=task6.baseline_cache(ds)
        assert ids==q.QIDS and np.array_equal(te.z['idx'],z['idx'])
        d=ROOT/'qfull'/ds
        for label in ('base14','triggerbase14'):
            prior=load(ROOT/'qeval'/ds/'task'/('bf16_'+label+'.npz'))
            p=patches[label]
            names=p['slots'].tolist()
            raw=np.empty_like(z['logits'])
            narrow=np.empty_like(z['logits'])
            used=np.zeros(len(raw),dtype=int)
            mod=dict(src,subtract14=p)
            with q6.installed(net,'bf16',mod,'subtract14'):
                for i in q6.batches(z['length']):
                    x,mask,pos=q.batch5q(z['tokens'],z['length'],i)
                    side=torch.nn.functional.linear(q.dev(te.av[i]),q.dev(p['side']),q.dev(p['bias']))
                    def gate(module,args,output):
                        v=output[pos]
                        v[:,names]+=side.to(v)
                        output[pos]=v
                    assert torch.count_nonzero(p['up_bias'])==0
                    hook=q6.layer(net).gate_proj.register_forward_hook(gate)
                    try:h=q6.hidden(net,x,mask)[pos]
                    finally:hook.remove()
                    raw[i]=q6.cpu(net.lm_head(h)[:,ids].float())
                    narrow[i]=q6.cpu(torch.nn.functional.linear(h,net.lm_head.weight[ids]).float())
                    used[i]+=1
            assert (used==1).all()
            restored=task6.native(net,z,ids)
            removed=task6.difference(restored,z['logits'])
            assert all(v==0 for v in removed.values()),removed
            ab=task6.difference(raw,prior['full'][0])
            orth=task6.difference(narrow,prior['full'][0])
            dm=task6.difference(narrow,raw)
            y=te.z['y'];f,a=score(y,raw)
            row=dict(data=ds,arm=label,n=len(y),acc=a,F1=f,match=100*(prior['external'].argmax(1)==raw.argmax(1)).mean(),**{name+'_'+k:v for name,r in [('native',ab),('narrow',orth),('head',dm),('rollback',removed)]for k,v in r.items()})
            arrays(d/(label+'.npz'),native=raw,narrow=narrow,restored=restored,idx=te.z['idx'],y=y)
            results.append(row)
            summary(row)
        assert q6.digest(net)==before
        put(d/'verified.json',dict(model=before,outputs={f.name:digest(f)for f in d.iterdir()}))
    table('qfull',results)
if __name__=='__main__':main()
