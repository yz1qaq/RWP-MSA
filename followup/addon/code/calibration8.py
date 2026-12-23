"""Paired timing, independent derivative validation, and controlled sensitivity analyses."""
from bank8 import *
from decoder8 import verify_masked
import build3 as build
import engineering as eng

def clock():
    torch.cuda.synchronize()
    return time.perf_counter()
def eta_coeff(a,eta):
    M=dict(a.M)
    Y=np.eye(3)[a.tr["y"]]
    for k in 'tav':
        w=m.n.matfit(a.ft['pre'] if k=='t'else a.tr[k],Y,eta,k!='t')
        if k!='t':w[-1]-=Y.mean(0)
        M[k]=w
    return M

def benchmark(a,nreps=7):
    design=rng('timing/'+a.key)
    rows=[];fits={}
    for rep in range(nreps+1):
        for step,method in enumerate(design.permutation(['fd','exact'])):
            torch.cuda.reset_peak_memory_stats()
            start=clock()
            fitted,_=m.pe.fit_components(a.net,a.t,a.lang,3,a.tr,a.ft,'tav')
            M=m.ad.routed_mat(fitted,a.net,a.tr,a.ft,3,'tav')
            mid=clock()
            x=calibrated_states(a,M)
            st=clock();J=jacob(a,x,M,method);end=clock()
            V=ridge(J,M['V'])
            new=dict(M,V=V)
            solved=clock()
            p=bank(new);prior,backup=build.packed(a,p,'dedicated')
            with m.n.written(a.net,p):
                bs=eng.pack(prior);bo=eng.pack(backup)
            close=clock()
            gpupeak=torch.cuda.max_memory_allocated()/2**20
            gaps={key:np.max(abs(M[key]-a.M[key]))for key in ['B','t','a','v','slots','old','V','G']}
            for key,gap in gaps.items():assert gap<5e-5,(key,gap)
            if rep==0:fits[method]=(V,J)
            else:
                assert np.allclose(fits[method][0],V,rtol=1e-10,atol=1e-10)
            rows.append(dict(data=a.key,rep=rep,warmup=(rep==0),order=step,method=method,fit=mid-start,states=st-mid,jacobian=end-st,solve=solved-end,pack=close-solved,calibration=solved-mid,total=close-start,host_peak=gpupeak,save=bs,backup=bo,max_coeff_diff=max(gaps.values()),threads=torch.get_num_threads()))
        summary((a.key,'timed pair',rep))
    table('timing_'+a.key,rows)
    return rows

@torch.inference_mode()
def run(key,mode):
    a=dataset(key)
    if mode=='timer':
        benchmark(a)
        return
    stem='calibration' if mode=='compare'else 'sensitivity'
    path=ROOT/stem/key
    info=[];tests=[];allerrs=[];probes=[]
    options=[('fd',{}),('exact',{}),('exact64',{})] if mode=='compare' else [('default',{})]+[(k+'_'+str(v),{k:v})for k,values in [('scale',[1.,2.,8.]),('eta',[.1,10.]),('weight',[.25,1.]),('num',[64,128,256]),('penalty',[.0001,.01])]for v in values]
    if mode=='compare':
        x=calibrated_states(a,a.M)
        verified=verify_masked(a.net,a.ix,a.M['B'],x)
        reference=jacob(a,x,a.M,'exact64')
        base=reference.reshape(-1)
        print(verified,flush=True)
    for name,config in options:
        params=dict(scale=4.,eta=1.,weight=.5,num=512,penalty=.001)
        params.update(config)
        alpha=params['scale'];w=params['weight']
        M=a.M if params['eta']==1. else eta_coeff(a,params['eta'])
        method=name if mode=='compare' else 'exact'
        adjusted,A=calibrate(a,M,params['num'],alpha,w,params['penalty'],method)
        result,errs,raw,p,native=evaluate(a,adjusted,alpha,w,True)
        if mode=='compare':
            if name=='fd':
                if key!='mosei':
                    known=load_file(str(m.P3/key/'dedicated_ridge/full.safetensors'))
                else:
                    known=load_file(str(Path(os.environ['F'])/'patches/program/mosei/dedicated/full.safetensors'))
                assert all(torch.equal(v,known[k])for k,v in p.items()),'finite-difference reference'
                before=raw
            result.update(fd_label_changes=int((raw['full'][0].argmax(1)!=before['full'][0].argmax(1)).sum()),
                          fd_max_abs=float(abs(raw['full']-before['full']).max()),relative_J=rms(A-reference)/rms(base),J_max=float(abs(A-reference).max()),
                          reference_rms_gain=rms(reference@adjusted['V']-np.eye(2)),**verified)
        info.append(dict(data=key,variant=name,**params,**result))
        allerrs.extend([dict(data=key,variant=name,**r)for r in errs])
        archive(a,path/name,adjusted,p,raw,native)
        arrays(path/name/'jac.npz',J=A)
        assert m.parameter_sha(a.net)==a.state
        summary((key,name,*[round(result[k],5)for k in ('macro','accuracy','emax','eplus','match')],result['ideal_misses']))
    table(stem+'_'+key,info)
    table(stem+'_axes_'+key,allerrs)
if __name__=='__main__':
    run(*sys.argv[1:])
