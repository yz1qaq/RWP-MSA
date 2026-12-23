"""Frozen physical replays after a joint, train-only pair assignment.
This driver runs under the setup in run_extra.py. No model selection uses test inputs.
"""
from matrix8 import *
from itertools import permutations
from pathlib import Path
import sys
import torch
import json

MIX=tuple("mix"+str(i) for i in range(10))
RESTRICTIONS=("disjoint","intact")
def assignment(fit):
    pairs=fit["pairs"]
    assert pairs.shape==(66,2)
    assert np.array_equal(pairs,np.array(list(combinations(range(12),2))))
    errors=fit["relative"][:,[0,2]].max(-1)
    assert errors.shape==(66,2)and np.isfinite(errors).all()
    valid=np.flatnonzero(np.array([tuple(x) in ((4,5),(8,9))for x in pairs]))
    assert len(valid)==2
    disjoint=[(i,j)for i,j in permutations(range(66),2)if not set(pairs[i])&set(pairs[j])]
    assert len(disjoint)==66*45
    def choose(options):
        def key(item):
            i,j=item
            a,b=errors[i,0],errors[j,1]
            return max(a,b),a+b,i,j
        i,j=min(options,key=key)
        return pairs[[i,j]],np.array([errors[i,0],errors[j,1]])
    return tuple(zip(choose(disjoint),choose(list(permutations(valid,2)))))

def lock(ref,out,key):
    meta={}
    for fold in range(5 if key.endswith("5") else 1):
        root=ref/str(fold)/"fit"
        seal=read(root/"locked.json")
        entries=[]
        for layout in MIX:
            fn=root/(layout+".npz")
            assert digest(fn)==seal["files"][fn.name]
            data=load(fn)
            sel,errs=assignment(data)
            entries.append({"layout":layout,"choice":np.stack(sel).tolist(),
                            "error":np.stack(errs).tolist()})
        meta[str(fold)]={"inputs":digest(root/"locked.json"),"selection":entries}
    target=out/"locked_assignment.json"
    put(target,meta)
    return digest(target)

@torch.inference_mode()
def test(key,ref,out):
    profile()
    seal=lock(ref,out,key)
    rows=read(out/"locked_assignment.json")
    for a in references(key):
        f=str(a.fold)
        src=ref/f
        rec=rows[f]
        assert digest(src/"fit/locked.json")==rec["inputs"]
        assert digest(out/"locked_assignment.json")==seal
        saved=read(src/"fit/locked.json")
        meta=load(src/"test/test.npz")
        assert np.array_equal(a.te["idx"],meta["idx"])
        assert np.array_equal(a.te["group"],meta["groups"])
        assert not np.intersect1d(a.te["idx"],a.tr["idx"]).size
        h,av,x=e.make_data(a)
        # The first batch is the original and three fixed replacement examples
        # per row. Preserve it exactly so no output changes from GEMM shape.
        probe=(h,av,x[:4])
        n=len(h)
        def raw(p):
            return e.score(a,probe,p)[0]
        results=[];choices=[];before=[];original_arms=[]
        for name in ("dedicated","compact")+MIX:
            path=src/"fit"/(name+".safetensors")
            assert digest(path)==saved["files"][path.name]
            patch=load_file(str(path))
            old=m.pe.backup(a.net,patch["positions"])
            def restore(idx):
                res=m.ad.replace(patch,old,list(map(int,idx)))
                z=raw(res)
                assert m.pe.is_back(a.net,old)
                return z
            intact=raw(patch)
            assert m.pe.is_back(a.net,old)
            standard=load(src/"fit"/(name+".npz"))["chosen"][[0,2]]
            named=np.stack([restore(c) for c in standard])
            with np.load(src/"test"/(name+".npz"),allow_pickle=False)as z:
                assert np.array_equal(intact,z["full"][0]),(key,f,name,"full")
                for j,op in enumerate(("AP","VP")):
                    assert np.array_equal(named[j],z[op][0]),(key,f,name,op)
            if name=="dedicated":
                predicted=intact.argmax(1)
            if name in MIX:
                assert np.array_equal(predicted,intact.argmax(1))
                entry=rec["selection"][int(name[3:])]
                assert name==entry["layout"]
                arms=[]
                for i,pair in enumerate(entry["choice"]):
                    assert len(set(pair[0]+pair[1]))==4
                    if i==1:assert sorted(pair)==[[4,5],[8,9]]
                    arms.append(np.stack([restore(c)for c in pair]))
                results.append(np.stack(arms));choices.append(np.array(entry["choice"]))
                before.append(intact);original_arms.append(named)
        assert m.parameter_sha(a.net)==a.state
        vals=np.stack(results)
        assert vals.shape==(10,2,2,n,3)
        target=out/(f+".npz")
        arrays(target,idx=meta["idx"],group=meta["groups"],full=before,selected=choices,
               previous=original_arms,after=vals)
        put(out/(f+".json"),{"assignment":seal,"sha":digest(target),"backbone_after":a.state,
                            "inputs":n,"verified":12*3,"new_actions":10*2*2})
        print(key,"fold",f,"rows",n,"verified",flush=True)
if __name__=="__main__":
    if not __debug__:raise RuntimeError("Do not use -O")
    key=sys.argv[1]
    test(key,Path(sys.argv[2])/"runs/matrix"/key,Path(sys.argv[3])/key)
