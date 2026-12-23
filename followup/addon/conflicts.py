"""Joint agreement on opposing human ratings. Uses stored scores and no refitting.
Run only on the private server. Published references contain aggregates only.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import csv,hashlib,os,json
import numpy as np

NBOOT=5000
DSETS=("sims2_group5","sims2","sims2_new5","crema")
MIX=tuple("mix"+str(i) for i in range(10))
LAY=("dedicated",)+MIX+("compact","external")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def savecsv(path,rows):
    with path.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def values(file,keys):
    with np.load(file,allow_pickle=False)as z:return {k:z[k] for k in keys}
def source(meta,test,cv):
    keys=["idx","group","y","humanA","humanV"]
    z=values(meta,keys)
    a=values(test,["idx","groups","y","ideal_delta"])
    for key in ("idx","y","group"):
        assert np.array_equal(z[key],a[key if key!="group" else "groups"])
    r=np.column_stack([z["humanA"],z["humanV"]]).astype("f8")
    mask=(np.abs(r)<=1.0001).all(1)&(r[:,0]*r[:,1]<0)
    ideal=np.take(a["ideal_delta"],[0,2],axis=0).astype("f8")
    effects=(ideal[:,:,2]-ideal[:,:,0]).T
    return a["idx"],a["groups"],r,mask,effects

def analyze(w,base,crema,key,out):
    cv=key.endswith("5")
    folds=range(5 if cv else 1)
    stored=[];sources=set();ids=set();hashes={}
    root=w/"runs/matrix"/key
    for f in folds:
        d=root/str(f);test=d/"test";fit=d/"fit"
        ledger=json.loads((test/"verified.json").read_text())
        assert ledger["fit"]==sha(fit/"locked.json")
        path=base/"withdrawal/outputs/cv"/key/str(f)/"meta.npz" if cv else (
            (crema if key=="crema" else base)/"matched/outputs"/key/"meta.npz")
        hashes[str(f)]={"ratings":sha(path),"test":sha(test/"verified.json"),"fit":ledger["fit"]}
        assert ledger["files"]["test.npz"]==sha(test/"test.npz")
        ix,g,ratings,mask,external=source(path,test/"test.npz",cv)
        assert not set(g)&sources and not set(ix)&ids and len(set(ix))==len(ix)
        sources.update(g);ids.update(ix)
        training=values(fit/"input.npz",["train_ids"])
        assert not np.intersect1d(ix,training["train_ids"]).size
        n=len(g)
        effect=np.empty((n,len(LAY),2),dtype="f8")
        choices=np.full((len(LAY),2,2),-1,"i4")
        diffs=np.empty((n,len(LAY)),bool)
        for m,name in enumerate(LAY[:-1]):
            file=test/(name+".npz")
            assert sha(file)==ledger["files"][file.name]
            with np.load(file,allow_pickle=False)as z:
                ll=z["full"][0].astype("f8")
                if m==0:reference=ll.argmax(1)
                diffs[:,m]=ll.argmax(1)!=reference
                if name in MIX:assert not diffs[:,m].any()
                choice=values(fit/(name+".npz"),["chosen","best"])
                if name!="dedicated":assert np.array_equal(choice["best"],choice["chosen"])
                choices[m]=choice["chosen"][[0,2]]
                for i,axis in enumerate(("AP","VP")):
                    change=ll-z[axis][0].astype("f8")
                    effect[:,m,i]=change[:,2]-change[:,0]
        effect[:,-1]=external
        diffs[:,-1]=values(test/"test.npz",["target"])["target"].argmax(1)!=reference
        assert np.isfinite(effect).all()
        stored.append(dict(idx=ix,group=g,fold=np.full(n,f),ratings=ratings,
                           conflict=mask,effects=effect,choices=np.broadcast_to(choices,(n,)+choices.shape),
                           full_prediction_diff=diffs))
    z={k:np.concatenate([v[k] for v in stored],axis=0)for k in stored[0]}
    keep=z["conflict"]
    n=int(keep.sum())
    assert n>0
    group,idx=np.unique(z["group"][keep],return_inverse=True)
    idx=idx.ravel();count=len(group)
    signs=np.sign(z["ratings"][keep])
    u=z["effects"][keep]
    assert np.all(signs.prod(1)==-1)
    match=u*signs[:,None,:]
    h=(match>0).all(-1);swap=(match<0).all(-1)
    ties=(match==0).any(-1)
    distinct=(np.sign(u[:,:,0])*np.sign(u[:,:,1])<0)
    assert np.array_equal(h+swap,distinct)
    same=(z["choices"][keep,:,0]==z["choices"][keep,:,1]).all(-1)
    same[:,-1]=False
    assert not np.any(h&same)and not np.any(swap&same)
    seed=int(hashlib.sha256(("R8.conflict."+key).encode()).hexdigest()[:16],16)
    draws=np.random.Generator(np.random.PCG64(seed)).integers(count,size=(NBOOT,count),dtype="i4")
    weight=np.zeros_like(draws)
    np.add.at(weight,(np.arange(NBOOT)[:,None],draws),1)
    sizes=np.bincount(idx,minlength=count)
    total=(weight@sizes)[:,None]
    assert (total>0).all()
    measures={"joint":h,"swapped":swap,"net":h.astype(int)-swap.astype(int),
              "audio":match[:,:,0]>0,"vision":match[:,:,1]>0,
              "opposed":distinct,"same_units":same,"zero":ties}
    rows=[];stats=[]
    for m,name in enumerate(LAY):
        rows.append(dict(key=key,layout=name,n=n,sources=count,positive_audio=int((signs[:,0]>0).sum()),
                         different_pre=int(z["full_prediction_diff"][:,m].sum()),
                         **{k:int(v[:,m].sum()) for k,v in measures.items()}))
        if name=='external': rows[-1]["same_units"]=""
    for kind,val in measures.items():
        acc=np.zeros((count,len(LAY)),dtype="i8")
        np.add.at(acc,idx,val.astype("i8"))
        point=100*acc.sum(0)/n
        boot=100*(weight@acc)/total
        def record(label,p,b):
            lo,hi=np.quantile(b,[.025,.975])
            stats.append(dict(key=key,n=n,sources=count,kind=kind,layout=label,
                              point=float(p),lower=lo,upper=hi,draws=NBOOT))
        for j,name in enumerate(LAY):
            if name!="external"or kind!="same_units":record(name,point[j],boot[:,j])
        pm=np.median(point[1:11]);bm=np.median(boot[:,1:11],axis=1)
        record("median10",pm,bm);record("dedicated_minus_median",point[0]-pm,boot[:,0]-bm)
        if kind!="same_units":
            record("dedicated_minus_external",point[0]-point[-1],boot[:,0]-boot[:,-1])
    with (out/(key+".npz")).open("xb")as f:
        np.savez_compressed(f,**z,signs=signs,mask=keep,group_keys=group,group_draws=draws,
                            layouts=np.array(LAY),**measures)
    hashes["joined"]=sha(out/(key+".npz"))
    print(key,n,count,[(x["layout"],round(x["point"],2),round(x["lower"],2),round(x["upper"],2))
           for x in stats if x["kind"]=="joint" and x["layout"] not in MIX],flush=True)
    return rows,stats,hashes
def main():
    if not __debug__:raise RuntimeError("Do not use -O")
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("work","base","output"):p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--crema-run",type=Path)
    a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    records=[];dist=[];manifest={}
    for key in DSETS:
        c,s,h=analyze(a.work,a.base,a.crema_run or a.base,key,out)
        records.extend(c);dist.extend(s);manifest[key]=h
    savecsv(out/"conflict_counts.csv",records)
    savecsv(out/"conflict_rates.csv",dist)
    manifest["files"]={q.name:sha(q)for q in out.glob("*.csv")}
    manifest["code"]=sha(Path(__file__))
    manifest["plan"]=sha(Path(__file__).with_name("conflict_plan.md"))
    (out/"lineage.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
