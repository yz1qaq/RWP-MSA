"""Time-matched restoration with different pairs for two targets. Read saved fits only."""
from matrix8 import *
from paired_units import assignment,MIX,RESTRICTIONS,lock
import json
from pathlib import Path
import itertools
import numpy as np
import sys

PROTOCOLS=("sims2_group5","sims2","sims2_new5","crema","mosei","meld","meld_group5")
@torch.inference_mode()
def run(key,work,extra,out):
    profile()
    root=work/"runs/matrix"/key
    dest=out/key
    original=extra/key/"locked_assignment.json"
    seal=lock(root,dest,key)
    if original.exists():
        assert read(original)==read(dest/"locked_assignment.json")
    config=read(dest/"locked_assignment.json")
    for a in references(key):
        fold=str(a.fold);src=root/fold
        prior=read(src/"test/verified.json")
        record=config[fold]
        assert digest(dest/"locked_assignment.json")==seal
        assert prior["fit"]==digest(src/"fit/locked.json")==record["inputs"]
        catalogue=read(src/"fit/locked.json")
        meta=load(src/"test/test.npz")
        assert np.array_equal(meta["idx"],a.te["idx"]) and np.array_equal(meta["order"],a.order)
        assert np.array_equal(meta["movable"],a.ok)
        existing=None
        if original.exists():
            existing=load(extra/key/(fold+".npz"))
            assert np.array_equal(existing["idx"],a.te["idx"])
        h,av,bundle=inputs(a)
        assert len(bundle)==26
        def raw(p):
            first=e.score(a,(h,av,bundle[:25]),p)
            mean=m.logits(a,p,av=bundle[25].cpu().numpy())
            return np.concatenate([first,mean[None]])
        for i,name in enumerate(MIX):
            file=src/"fit"/(name+".safetensors")
            assert digest(file)==catalogue["files"][file.name]
            patch=load_file(str(file))
            old=m.pe.backup(a.net,patch["positions"])
            hyp=load(src/"fit"/(name+".npz"))
            original_scores=load(src/"test"/(name+".npz"))
            assert np.array_equal(raw(patch),original_scores["full"])
            assert m.pe.is_back(a.net,old)
            computed={}
            def changed(pair):
                ix=tuple(int(v)for v in pair)
                if ix not in computed:
                    q=m.ad.replace(patch,old,list(ix))
                    computed[ix]=raw(q)
                    assert m.pe.is_back(a.net,old)
                return computed[ix]
            for k,ax in enumerate(("AP","VP")):
                assert np.array_equal(changed(hyp["chosen"][k*2]),original_scores[ax])
            pairs=np.array(record["selection"][i]["choice"])
            assert record["selection"][i]["layout"]==name
            result=np.stack([np.stack([changed(x) for x in pair])for pair in pairs])
            if existing is not None:
                assert np.array_equal(pairs,existing["selected"][i])
                assert np.array_equal(result[:,:,0],existing["after"][i])
            arrays(dest/fold/(name+".npz"),choices=pairs,scores=result)
        assert m.parameter_sha(a.net)==a.state
        put(dest/fold/"verified.json",dict(backbone_after=a.state,selection=seal,
              previous=digest(src/"test/verified.json"),
              files={name:digest(dest/fold/(name+".npz"))for name in MIX}))
        print(key,fold,len(a.te["idx"]),"responses verified",flush=True)
if __name__=="__main__":
    if not __debug__:raise RuntimeError("Do not use -O")
    run(sys.argv[1],*(Path(x) for x in sys.argv[2:]))
