"""Check R8 release integrity and recompute key claims from aggregates only (standard library).
The computation on private per-example predictions is in check_runs.py.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib,csv,json,math,statistics
from collections import Counter
from replay import plan
ROOT=Path(__file__).resolve().parent
D=("sims2","mosei","meld","crema")
C=("sims2_group5","sims2_new5","meld_group5")
AX=("AP","AN","VP","VN")
MIX=tuple("mix"+str(i) for i in range(10))
def rows(root,key):
    with (root/(key+".csv")).open(encoding="utf-8",newline="")as f:return list(csv.DictReader(f))
def one(v,**kw):
    r=[q for q in v if all(q[k]==str(value)for k,value in kw.items())]
    if len(r)!=1:raise AssertionError((kw,len(r)))
    return r[0]
def close(a,b,eps=2e-7):
    if not math.isclose(float(a),float(b),rel_tol=0,abs_tol=eps):raise AssertionError((a,b))
def digest(p):
    h=hashlib.sha256()
    with p.open("rb")as f:
        for data in iter(lambda:f.read(1<<18),b""):h.update(data)
    return h.hexdigest()
def integrity():
    paths=set()
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        sha,name=line.split("  ",1)
        f=ROOT/name
        assert f.is_file() and not f.is_symlink() and ROOT in f.resolve().parents
        assert name not in paths and sha==digest(f),name
        paths.add(name)
    assert "replay.py" in paths
    return len(paths)
def med(v,k):return statistics.median(float(x[k])for x in v)
def num(r):return {k:float(w)for k,w in r.items() if k not in ("data","layout")}
def validate(root):
    out={};panels={};stats=Counter()
    paths=sorted(root.glob("*.csv"))
    assert len(paths)==114,len(paths)
    all_rows=0
    for p in paths:
        rec=rows(root,p.stem);assert rec,p
        all_rows+=len(rec)
        for r in rec:
            assert None not in r and None not in r.values()
            for v in r.values():
                try:x=float(v)
                except ValueError:continue
                assert math.isfinite(x),(p,v)
    for key in D+C:
        u=rows(root,"matrix_summary_"+key)
        q={a["layout"]:num(a) for a in u}
        assert set(q)==set(("dedicated","compact",*MIX)) and len(u)==12
        r=q["dedicated"];n=int(r["n"]);folds=int(r["folds"])
        assert folds==(1 if key in D else 5)and r["eligible"]<=n
        axes=rows(root,"matrix_axes_"+key)
        choices=rows(root,"matrix_selection_"+key)
        assert len(axes)==48 and len(choices)==folds*48
        for lay,v in q.items():
            stats["panels"]+=1
            close(v["delta_F1"],v["F1"]-v["text_F1"])
            close(v["delta_acc"],v["acc"]-v["text_acc"])
            if lay in MIX:
                assert not v["full_differences"]
                close(v["F1"],r["F1"]);close(v["acc"],r["acc"])
            misses=0
            for a in AX:
                d=one(axes,layout=lay,axis=a)
                m=int(d["misses"]);misses+=m
                close(v[a+"_E4"],max(float(d[f])for f in AX))
                close(v[a+"_E6"],max(float(d[f])for f in AX+("TP","TN")))
                close(v[a+"_gap"],100*m/n)
                close(v[a+"_residual"],d[a])
            close(v["deletion_misses"],misses)
            close(v["gap"],100*misses/(4*n))
            for z in ("E4","E6"):close(v[z],max(v[a+"_"+z]for a in AX))
            for f in range(folds):
                ids=[]
                for a in AX:
                    c=one(choices,layout=lay,fold=f,axis=a)
                    if lay!="dedicated":assert c["evaluated"]==c["best6"]
                    ids.append(c["evaluated"])
                    stats["pair_choices"]+=1
                if lay in MIX:
                    stats["mixed_fits"]+=1
                    stats["same_AP_VP"]+=int(ids[0]==ids[2])
                    if key in D:
                        stats["standard_same_AP_VP"]+=int(ids[0]==ids[2])
                        if ids[0]==ids[2]:assert max(v["AP_E4"],v["VP_E4"])>=50-1e-8
        intervals=rows(root,"matrix_intervals_"+key)
        assert len(intervals)==434
        for x in intervals:
            lay=x["layout"];k=x["measure"]
            v=statistics.median(q[m][k]for m in MIX)
            exp=q[lay][k] if lay in q else v if lay=="median10" else v-r[k]
            close(x["point"],exp)
            assert float(x["lower"])<=float(x["upper"])and int(x["draws"])==5000
            stats["interval_points"]+=1
        def estimate(metric,arm="dedicated"):
            e=one(intervals,layout=arm,measure=metric)
            return [round(float(e[k]),4)for k in ("point","lower","upper")]
        panels[key]=dict(n=n,restoration_checks=4*n,gaps=int(r["deletion_misses"]),
                         text=[round(r[k],4)for k in ("text_F1","text_acc")],
                         full=[round(r[k],4)for k in ("F1","acc")],
                         delta_F1=estimate("delta_F1"),delta_accuracy=estimate("delta_acc"),
                         VP_D=estimate("VP_E6"),VP_M=estimate("VP_E6","median10"),
                         VP_M_minus_D=estimate("VP_E6","paired_difference"))
        if key in C:continue
        stats["standard_items"]+=n;stats["standard_checks"]+=4*n
        stats["standard_gaps"]+=int(r["deletion_misses"])
        for ax in AX:
            m=one(rows(root,"search_results_"+key),criterion="anchor",size=4,axis=ax)
            a=one(rows(root,"cross_search"),data=key,op=ax)
            assert int(a["full_options"])==sum(math.comb(12,k)for k in range(1,5))==793
            assert m["chosen"]==m["assigned"]and a["assigned"]=="True"
            assert int(m["strict_wins"])==5000
            close(m["error"],a["minimum"]); close(m["error"],r[ax+"_E6"])
            stats["unique_wins"]+=int(m["strict_wins"])
        tech=one(rows(root,"calibration_"+key),variant="exact")
        assert int(tech["directional_values"])==512
        assert float(tech["directional_max"])<1.4e-10
        assert float(tech["relative_J"])<4e-7
        close(tech["macro"],r["F1"]);close(tech["accuracy"],r["acc"])
        close(tech["eplus"],r["E6"])
        pairs=rows(root,"timing_"+key)
        assert len(pairs)==16
        for j in range(8):
            group=[q for q in pairs if int(q["rep"])==j]
            assert {q["method"] for q in group}=={"fd","exact"}
            assert {q["order"]for q in group}=={"0","1"}
            for a in group:
                assert a["warmup"]==str(j==0)
                close(a["total"],sum(float(a[n]) for n in ("fit","states","jacobian","solve","pack")),eps=1e-5)
        panels[key]["build_medians_ms"]={k:round(1000*med([q for q in pairs if q["rep"]!="0"and q["method"]==k],"total"),2)for k in ("fd","exact")}
        if key!="mosei":
            loc=rows(root,"attribution_"+key)
            for axis in AX:
                a=one(loc,axis=axis,stage="restore",layout="dedicated_ridge")
                assert a["written_pair"]=="True"
                stats["IG_assigned"]+=1
    assert all(stats[k]==v for k,v in dict(panels=84,interval_points=3038,standard_items=10754,
           standard_checks=43016,standard_gaps=103,unique_wins=80000,pair_choices=912,
           mixed_fits=190,same_AP_VP=189,standard_same_AP_VP=40,IG_assigned=12).items())
    x=one(rows(root,"cross_sign"),key="sims2",cue="V")
    assert [int(x[k])for k in ("n","program","sign_diff")]==[123,101,0]
    out["opposite_text_and_vision"]=[int(x["program"]),int(x["n"])]
    conflicts=rows(root,"cross_sign")
    out["opposing_text_in_video_folds"]={}
    for key,vc,ac in (("sims2_group5",(358,478),(186,296)),("sims2_new5",(122,154),(34,68))):
        for cue,expected in (("V",vc),("A",ac)):
            subset=[r for r in conflicts if r["key"]==key and r["cue"]==cue]
            assert sorted(int(x["fold"]) for x in subset)==list(range(5))
            result={k:sum(int(q[k]) for q in subset) for k in ("n","program","score","sign_diff","ties")}
            assert (result["program"],result["n"])==expected
            assert abs(result["program"]-result["score"])<=result["sign_diff"]
            out["opposing_text_in_video_folds"][key+"_"+cue]=result
    a=one(rows(root,"vocab_sims2"),axis="VP")
    out["nonlabel_top_changed"]=[int(a["top_changed"]),int(a["n"])]
    assert out["nonlabel_top_changed"]==[26,1034]
    q=rows(root,"qfull")
    assert len(q)==6 and sum(int(x["n"])for x in q)==16602
    assert all(float(x["rollback_logit_diffs"])==0 for x in q)
    out["qwen"]={}
    for k in ("standard","mosei","meld"):
        a=one(rows(root,"qoff_"+k),arm="triggerbase14",split="all")
        assert not int(a["rollback_logit_mismatches"])
        t=rows(root,"qtask_"+k)
        out["qwen"][k]={"top_agreement":[round(float(a[j]),3) for j in ("top_before","top_after")],
            "BF16_E_max":[round(float(one(t,arm=j,prec="bf16")["E"]),3)for j in ("base12","jac12","base14","triggerbase14")]}
    tr=rows(root,"search_contrast_sims2")
    out["VP_and_text_gaps"]=[int(one(tr,axis="VP",extra=x)["mismatch"])for x in ("assigned","plusTP","plusTN")]
    assert out["VP_and_text_gaps"]==[5,599,16]
    return dict(rows=all_rows,tables=len(paths),checks=dict(stats),panels=panels,other=out)


def extras(folder):
    counts=rows(folder,"conflict_counts");arms=rows(folder,"assignment_counts")
    choices=rows(folder,"assignment_choices")
    summaries=rows(folder,"conflict_rates")
    joined=rows(folder,"assignment_rates")
    assert len(counts)==52 and len(arms)==80 and len(choices)==240
    by={}
    for k in ("sims2_group5","sims2","sims2_new5","crema"):
        d=one(counts,key=k,layout="dedicated")
        n=int(d["n"])
        base=lambda r,m:100*int(r[m])/n
        for lay in ("dedicated","compact",*MIX,"external"):
            r=one(counts,key=k,layout=lay)
            assert int(r["n"])==n
            if lay in MIX:
                assert int(r["different_pre"])==0 and int(r["same_units"])==n
            assert int(r["joint"])-int(r["swapped"])==int(r["net"])
            assert int(r["joint"])+int(r["swapped"])==int(r["opposed"])
            for y in ("joint","swapped","net","opposed","audio","vision"):
                close(one(summaries,key=k,layout=lay,kind=y)["point"],base(r,y))
        by[k]={"n":n,"sources":int(d["sources"]),"both":int(d["joint"]),"exchanged":int(d["swapped"])}
        for variant in ("disjoint","intact"):
            records=[r for r in arms if r["variant"]==variant and r["key"]==k]
            assert {q["layout"] for q in records}==set(MIX) and len(records)==10
            if variant=="disjoint":
                assert all(int(q["opposed"])==int(q["zero"])==0 for q in records)
            if k=="sims2_group5":
                assert [int(d[v]) for v in ("n","sources","joint","swapped","audio","vision","zero")]==[283,106,83,47,129,190,0]
                assert [d[v] for v in ("joint","swapped")]==[one(counts,key=k,layout="external")[v]for v in ("joint","swapped")]
            for kind in ("joint","swapped","net","opposed","zero"):
                def get(arm):
                    t=one(joined,key=k,variant=variant,kind=kind,layout=arm)
                    assert float(t["lower"])<=float(t["upper"]) and int(t["draws"])==5000
                    return [float(t[v])for v in ("point","lower","upper")]
                for r in records:close(get(r["layout"])[0],base(r,kind))
                m=statistics.median(base(r,kind)for r in records)
                close(get("median10")[0],m)
                delta=get("dedicated_minus_median")
                close(delta[0],base(d,kind)-m)
                if kind in ("joint","net"):by[k][variant+"_"+kind+"_D_minus_M"]=[round(v,4)for v in delta]
    for r in choices:
        indices=[int(x)for k in ("AP","VP")for x in r[k].split("+")]
        assert len(set(indices))==4
        if r["variant"]=="intact":assert sorted(indices)==[5,6,9,10]
    bounds=rows(folder,"bound_results");pairs=rows(folder,"bound_pairs")
    assert len(bounds)==224 and len(pairs)==608
    for record in bounds:
        k=record["key"];v=record["variant"];lay=record["layout"]
        cases=[t for t in pairs if t["key"]==k and t["variant"]==v and t["layout"]==lay]
        assert len(cases)==int(record["folds"])
        for t in cases:
            sharing=len(set(t["AP"].split("+"))&set(t["VP"].split("+")))
            assert int(t["overlap"])==sharing
            if v!="original":assert not sharing
            if v!="original"and k in by:
                chosen=one(choices,key=k,layout=lay,variant=v,fold=t["fold"])
                assert (chosen["AP"],chosen["VP"])==(t["AP"],t["VP"])
        assert int(record["same_folds"])==sum(int(t["overlap"])==2 for t in cases)
        a,b=[float(record[z])for z in ("delta_AP","delta_VP")]
        low=50*max(0,1-min(a,b))
        close(record["lower"],low)
        for j in ("4","6"):
            u,h=float(record["AP"+j]),float(record["VP"+j])
            close(record["worst"+j],max(u,h))
            assert u+h>=2*low-1e-7
        close(record["slack"],float(record["worst6"])-low)
        if int(record["same_folds"])==len(cases):close(low,50)
    limits={}
    for key in D+C:
        target=[r for r in bounds if r["key"]==key]
        limits[key]={"dedicated":float(one(target,layout="dedicated",variant="original")["worst6"])}
        for kind in ("original","disjoint","intact"):
            mixed=[q for q in target if q["layout"] in MIX and q["variant"]==kind]
            assert len(mixed)==10
            limits[key][kind]={j:med(mixed,j)for j in ("lower","worst6")}
        assert limits[key]["dedicated"]<2
    assert round(limits["sims2"]["disjoint"]["worst6"],2)==50.07
    return dict(human=by,pair_folds=len(pairs),bounds=len(bounds),polarity_bounds=limits)
def resource(name,k):
    if name.startswith("timing_"):return k in ("fit","states","jacobian","solve","pack","calibration","total","host_peak")
    if name.startswith("nominal_times_"):return k in ("fit","cal","write","seconds")
    if name.startswith("nominal_scores_"):return k=="seconds"
    if name.startswith("qbuild_"):return k in ("J_s","solve_s")
    return False
def compare(reference,run):
    files=sorted(p.stem for p in reference.glob("*.csv"))
    actual=sorted(p.stem for p in run.glob("*.csv"))
    assert files==actual,(set(files)-set(actual),set(actual)-set(files))
    scores=Counter();examples=[];details=Counter()
    for name in files:
        a,b=rows(reference,name),rows(run,name)
        assert len(a)==len(b),(name,len(a),len(b))
        for i,(x,y)in enumerate(zip(a,b)):
            assert list(x)==list(y)
            for k,s in x.items():
                t=y[k]
                if resource(name,k):
                    assert math.isfinite(float(t)) and float(t)>0
                    scores["machine_measurements"]+=1
                    continue
                if s==t:scores["identical"]+=1;continue
                # Do not tolerate differences in integer counts, class labels,
                # slot choices or categorical fields. Report all float drift.
                if any(c in s.lower()for c in ".e"):
                    try:
                        if math.isclose(float(s),float(t),rel_tol=1e-7,abs_tol=1e-8):
                            scores["close_but_different"]+=1;details[(name,k,"close")]+=1
                            continue
                    except ValueError:pass
                scores["mismatches"]+=1;details[(name,k,"mismatch")]+=1
                if len(examples)<30:examples.append(dict(file=name,row=i+2,field=k,reference=s,actual=t))
    return dict(tables=len(files),counts=dict(scores),examples=examples,
                changes=[dict(table=k[0],field=k[1],level=k[2],count=v)for k,v in sorted(details.items())])
def main():
    if not __debug__:raise RuntimeError("Run without -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,help="Compare tables/ from a fresh full run.")
    p.add_argument("--joined",type=Path,help="Extra checks, only together with --extra and --bounds.")
    p.add_argument("--extra",type=Path)
    p.add_argument("--bounds",type=Path)
    p.add_argument("--json",type=Path,help="Save a new JSON report without overwriting a file.")
    a=p.parse_args()
    result=dict(verified_files=integrity(),jobs=len(plan()),reference=validate(ROOT/"reference"),
                controls=extras(ROOT/"extra_reference"))
    if a.work:
        result["comparison"]=compare(ROOT/"reference",a.work/"tables")
        if not result["comparison"]["examples"]:result["regenerated"]=validate(a.work/"tables")
    fields=[a.joined,a.extra,a.bounds]
    if any(fields):
        if not all(fields):p.error("Supply --joined, --extra and --bounds together.")
        changes=[]
        for f in sorted((ROOT/"extra_reference").glob("*.csv")):
            path={"conflict":a.joined,"assignment":a.extra,"bound":a.bounds}[f.name.split("_")[0]]/f.name
            if f.read_bytes()!=path.read_bytes():changes.append(f.name)
        result["extra_byte_differences"]=changes
    s=json.dumps(result,indent=2,sort_keys=True)+"\n"
    if a.json:
        with a.json.open("x")as f:f.write(s)
    print(s,end="")
    if result.get("comparison",{}).get("examples") or result.get("extra_byte_differences"):raise SystemExit(1)
if __name__=="__main__":main()
