"""Check the triangle bound from the saved physical interventions, pooled before division."""
from pathlib import Path
import csv,sys,json,hashlib
import numpy as np
from conflicts import sha,savecsv,MIX
PROTOCOLS=("sims2_group5","sims2","sims2_new5","crema","mosei","meld","meld_group5")
B=np.array([[-1.,0.,1.],[-1.,2.,-1.]]).T/np.sqrt([2,6])
def project(x,ok):
    projected=(x[:,ok].astype("f8")/4)@B
    return np.concatenate([projected[0]-projected[j:j+12] for j in [1,13]]+
                          [np.broadcast_to(projected[25],(12,)+projected[0].shape)],axis=2)
def norm(s):return np.sqrt(np.mean(s*s,axis=(0,1)))
def err(a,base,j):
    v=a-base
    v[:,:,j]=a[:,:,j]
    return 100*norm(v)/norm(base)
def key_rows(work,out,k):
    root=work/"runs/matrix"/k
    nfold=5 if k.endswith("5") else 1
    ref={x['layout']:x for x in csv.DictReader((work/"tables"/("matrix_summary_"+k+".csv")).open())}
    result=[];pairs=[];masks={}
    for f in range(nfold):
        d=out/k/str(f)
        stamp=json.loads((d/"verified.json").read_text())
        assert stamp["selection"]==sha(out/k/"locked_assignment.json")
        assert stamp["previous"]==sha(root/str(f)/"test/verified.json")
        for layout,h in stamp["files"].items():assert h==sha(d/(layout+".npz"))
        with np.load(root/str(f)/"test/test.npz",allow_pickle=False)as data:masks[f]=data["movable"]
    for layout in ("dedicated","compact")+MIX:
        full=[];side={variant:[]for variant in (("original","disjoint","intact")if layout in MIX else ("original",))}
        sameness={v:[]for v in side}
        for f in range(nfold):
            src=root/str(f)
            ok=masks[f]
            with np.load(src/"test"/(layout+".npz"),allow_pickle=False)as data:
                full.append(project(data["full"],ok))
                orig=np.stack([project(data[axis],ok)for axis in ("AP","VP")])
                side["original"].append(orig)
            with np.load(src/"fit"/(layout+".npz"),allow_pickle=False)as fit:choice=fit["chosen"][[0,2]]
            sel={"original":choice}
            if layout in MIX:
                with np.load(out/k/str(f)/(layout+".npz"),allow_pickle=False)as change:
                    for j,(arm,vals) in enumerate(zip(("disjoint","intact"),change["scores"])):
                        sel[arm]=change["choices"][j]
                        side[arm].append(np.stack([project(a,ok)for a in vals]))
            for variant,(a,b) in sel.items():
                overlap=len(set(a)&set(b))
                if variant!="original":assert overlap==0
                sameness[variant].append(overlap==2)
                if overlap==2:assert np.array_equal(side[variant][-1][0],side[variant][-1][1])
                pairs.append(dict(key=k,fold=f,layout=layout,variant=variant,
                   AP="+".join(str(v+1)for v in a),VP="+".join(str(v+1)for v in b),overlap=overlap))
        base=np.concatenate(full,axis=1);den=norm(base)
        assert np.all(den>0)
        for variant,parts in side.items():
            a,v=np.concatenate(parts,axis=2)
            shift=norm(a-v)/den
            q=np.array([err(a,base,0),err(v,base,2)])
            e4=q[:,:4].max(axis=1);e6=q.max(axis=1)
            raw=100*np.maximum(0.,1-shift[[0,2]])
            lower=raw.max()/2
            assert e4.sum()+1e-8>=raw.max()
            assert e6.max()+1e-8>=e4.max() and e4.max()+1e-8>=lower
            if variant=="original":
                for j,axis in enumerate(("AP","VP")):
                    for measure,value in [("E4",e4[j]),("E6",e6[j])]:
                        assert abs(float(ref[layout][axis+"_"+measure])-value)<1e-7,(k,layout,axis,measure,value)
            result.append(dict(key=k,layout=layout,variant=variant,eligible=base.shape[1],
                               folds=nfold,same_folds=sum(sameness[variant]),
                               delta_AP=shift[0],delta_VP=shift[2],lower=lower,
                               AP4=e4[0],VP4=e4[1],AP6=e6[0],VP6=e6[1],
                               worst4=e4.max(),worst6=e6.max(),slack=e6.max()-lower))
    for v in ("original","disjoint","intact"):
        z=[x for x in result if x["layout"] in MIX and x["variant"]==v]
        assert len(z)==10
        print(k,v,"same",sum(x["same_folds"]for x in z),"median bound / maximum six-check error",
              *(round(np.median([r[q]for r in z]),3)for q in ("lower","worst6")),flush=True)
    return result,pairs
def main(work,out):
    if not __debug__:raise RuntimeError("Do not use -O")
    records=[];pairs=[]
    for k in PROTOCOLS:
        a,b=key_rows(work,out,k);records.extend(a);pairs.extend(b)
    assert len(records)==224 and len(pairs)==608
    savecsv(out/"bound_results.csv",records)
    savecsv(out/"bound_pairs.csv",pairs)
    source=Path(__file__).resolve().parent
    info={p.name:sha(p)for p in out.glob("*.csv")}
    info.update({p:sha(source/p)for p in ("bound_replay.py","bound_stats.py","bound_plan.md","run_bound.py")})
    (out/"manifest.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main(*(Path(x)for x in sys.argv[1:]))
