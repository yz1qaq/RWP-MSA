"""Recompute joint cue agreement for two train-only disjoint reassignment controls."""
from pathlib import Path
import csv, json, sys, hashlib
import numpy as np
from conflicts import DSETS,MIX,savecsv,sha,values

def one(w,joined,out,key):
    src=out/key
    lineage=json.loads((joined/"lineage.json").read_text())
    assert lineage[key]["joined"]==sha(joined/(key+".npz"))
    locked=src/"locked_assignment.json";assign=json.loads(locked.read_text())
    with np.load(joined/(key+".npz"),allow_pickle=False)as z:
        originals={k:z[k] for k in ("idx","fold","group","group_keys","group_draws","signs",
                                     "effects","mask","joint","swapped","net","opposed","same_units","zero")}
    keep=originals["mask"]
    n=int(keep.sum())
    sections=[];choices=[]
    for f,d in assign.items():
        assert d["inputs"]==lineage[key][f]["fit"]==sha(w/"runs/matrix"/key/f/"fit/locked.json")
        assert lineage[key][f]["test"]==sha(w/"runs/matrix"/key/f/"test/verified.json")
        arr=src/(f+".npz")
        record=json.loads((src/(f+".json")).read_text())
        assert sha(arr)==record["sha"] and sha(locked)==record["assignment"]
        a=values(arr,["idx","group","selected","full","after","previous"])
        ix=originals["fold"]==int(f)
        assert np.array_equal(a["idx"],originals["idx"][ix])
        assert np.array_equal(a["group"],originals["group"][ix])
        earlier=a["full"][:,None].astype("f8")-a["previous"].astype("f8")
        assert np.array_equal((earlier[...,2]-earlier[...,0]).transpose(2,0,1),originals["effects"][ix,1:11,:])
        diff=a["full"][:,None,None].astype("f8")-a["after"].astype("f8")
        v=(diff[...,2]-diff[...,0]).transpose(3,1,0,2)
        assert v.shape==(ix.sum(),2,10,2)
        sections.append(v)
        for i,x in enumerate(d["selection"]):
            assert x["layout"]==MIX[i]and np.array_equal(x["choice"],a["selected"][i])
            for variant,pair,err in zip(("disjoint","intact"),x["choice"],x["error"]):
                assert not set(pair[0])&set(pair[1])
                label=lambda p:"+".join(str(z+1)for z in p)
                choices.append(dict(key=key,fold=f,layout=x["layout"],variant=variant,
                                    AP=label(pair[0]),VP=label(pair[1]),train_AP=err[0],train_VP=err[1]))
    signed=np.concatenate(sections)[keep]*originals["signs"][:,None,None,:]
    assert np.isfinite(signed).all()
    joint=(signed>0).all(-1);reverse=(signed<0).all(-1)
    flags=dict(joint=joint,swapped=reverse,net=joint.astype(int)-reverse.astype(int),
               opposed=joint|reverse,zero=(signed==0).any(-1))
    groups,ix=np.unique(originals["group"][keep],return_inverse=True)
    ix=ix.ravel()
    assert np.array_equal(groups,originals["group_keys"])
    draws=originals["group_draws"];c=len(groups)
    assert draws.shape==(5000,c)
    wts=np.zeros_like(draws)
    np.add.at(wts,(np.arange(5000)[:,None],draws),1)
    denom=(wts@np.bincount(ix))[:,None]
    rates=[];counts=[]
    def metric_rows(kind,variant,raw):
        hits=np.zeros((c,11),dtype="i8")
        np.add.at(hits,ix,np.column_stack((originals[kind][:,0],raw)).astype("i8"))
        pt=100*hits.sum(0)/n
        boot=100*(wts@hits)/denom
        def record(label,point,s):
            lo,hi=np.quantile(s,[.025,.975])
            rates.append(dict(key=key,n=n,sources=c,variant=variant,kind=kind,
                              layout=label,point=point,lower=lo,upper=hi,draws=5000))
        for m,k in enumerate(("dedicated",)+MIX):record(k,pt[m],boot[:,m])
        pm=np.median(pt[1:]);bm=np.median(boot[:,1:],axis=1)
        record("median10",pm,bm)
        record("dedicated_minus_median",pt[0]-pm,boot[:,0]-bm)
    for j,variant in enumerate(("disjoint","intact")):
        for i,layout in enumerate(MIX):
            counts.append(dict(key=key,n=n,sources=c,variant=variant,layout=layout,
                         **{k:int(v[:,j,i].sum())for k,v in flags.items()}))
        for stat,v in flags.items():
            metric_rows(stat,variant,v[:,j])
    print(key,[(p["variant"],p["kind"],p["layout"],*[round(p[t],2)for t in ("point","lower","upper")])
               for p in rates if p["kind"]in ("joint","net") and p["layout"] in
               ("median10","dedicated_minus_median")],flush=True)
    with (src/"attribution.npz").open("xb")as f:
        np.savez_compressed(f,signed=signed,**flags)
    return choices,counts,rates
def main(w,j,o):
    if not __debug__:raise RuntimeError("Do not use -O")
    allrows=[[],[],[]]
    for key in DSETS:
        for dest,rows in zip(allrows,one(w,j,o,key)):dest.extend(rows)
    for name,rows in zip(("choices","counts","rates"),allrows):
        savecsv(o/("assignment_"+name+".csv"),rows)
    d=Path(__file__).resolve().parent
    manifest={p.name:sha(p)for p in o.glob("*.csv")}
    manifest.update({p:sha(d/p)for p in ["paired_units.py","assignment_stats.py","assignment_plan.md","run_extra.py"]})
    manifest["joined_receipt"]=sha(j/"lineage.json")
    (o/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main(*(Path(x)for x in sys.argv[1:]))
