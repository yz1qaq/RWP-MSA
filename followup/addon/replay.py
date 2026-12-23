#!/usr/bin/env python3
"""Rebuild the R8 experiments from a completed RWP-MSA v1.1.0 run.

The source and reference tables are never used as a work directory. The
drivers access only local checkpoints, datasets and v1.1.0 run products.
"""
from __future__ import annotations
import argparse
import concurrent.futures as futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SRC = Path(__file__).resolve().parent
DATA = ("sims2", "mosei", "meld", "crema")
FOLDS = ("sims2_group5", "sims2_new5", "meld_group5")
def plan():
    tasks = {}
    def add(tag, command, *needs):
        assert tag not in tasks
        tasks[tag] = (command.split(), list(needs))
    # Timings use a single device with no other jobs from this script.
    for k in DATA:
        add("time-"+k, "calibration8 "+k+" timer")
    for ds in ("standard", "meld", "mosei"):
        key = "zh" if ds == "standard" else ds
        add("qbuild-"+key, "q8build "+ds)
        add("eval-"+key, "q8eval "+ds, "qbuild-"+key)
    add("qfull", "q8full standard", "eval-zh", "eval-meld", "eval-mosei")
    for k in ("meld", "crema", "sims2"):
        add("an-"+k, "anchor8 "+k)
        add("boot-"+k, "anchor_stats8 "+k, "an-"+k)
        add("ig-"+k, "interpret8 "+k)
    for k in DATA:
        add("deriv-"+k, "calibration8 "+k+" compare")
        add("sweep-"+k, "calibration8 "+k+" sweep")
        add("matr-"+k, "matrix8 "+k, "deriv-"+k)
        add("mstats-"+k, "matrix_stats8 "+k, "matr-"+k)
        add("search-"+k, "search8 "+k, "mstats-"+k)
    for k,short in zip(FOLDS,("v2","new","meld")):
        add("fold-"+short,"matrix8 "+k)
        add("stats-"+k,"matrix_stats8 "+k,"fold-"+short)
    for k in ("crema","meld"):
        add("nominal-"+k,"nominal8 "+k)
    add("tv8","interaction8 sims2")
    add("prompt8b","prompts8 sims2")
    add("audit8","audit8 standard",*list(tasks))
    assert len(tasks) == 51
    return tasks

def choose(profile, tasks):
    if profile == "full": return tasks
    if profile == "sims2":
        return {t:v for t,v in tasks.items() if v[0][1] in ("sims2","sims2_group5","sims2_new5")}
    if profile == "qwen":
        return {t:v for t,v in tasks.items() if v[0][0].startswith("q8")}
    if profile == "core":
        return {t:v for t,v in tasks.items() if v[0][0] in (
            "matrix8","matrix_stats8","search8","calibration8")}
    raise ValueError(profile)

def cmdpath(name):
    # Preserve venv symlinks. Resolving python itself can select system packages.
    return str(Path(name).expanduser().absolute())
def require(root, names):
    missing = [str(root / f) for f in names if not (root / f).exists()]
    if missing:
        raise SystemExit("Missing v1.1.0 prerequisites\n" + "\n".join(missing))
def stage(a,tasks):
    os.umask(0o077)
    if not a.base or not a.work or not a.assets:
        raise SystemExit("Supply --work, --base and --assets. Use --plan for a dry run.")
    base,assets,work = [Path(x).expanduser().resolve() for x in (a.base,a.assets,a.work)]
    crema = Path(a.crema_run).expanduser().resolve() if a.crema_run else base
    p = cmdpath(a.encoder_python)
    q = cmdpath(a.decoder_python or a.encoder_python)
    if any(v[0][0].startswith("q8") for v in tasks.values()):
        if not a.decoder_python:raise SystemExit("Provide the v1.1.0 Qwen interpreter via --decoder-python.")
        require(base,["decoder/code/q6.py","decoder/checks/inputs.json","decoder/arrays/offtask","controls/outputs/centering"])
        require(assets,["Qwen3-8B"])
    if a.profile!="qwen":
        require(base,["matched/code/matched3.py","withdrawal/code/budget4.py","controls/code/program5.py"])
        require(assets,["chinese-roberta-wwm-ext"])
        if a.profile!="sims2":
            require(assets,["bert-base-uncased"])
            require(crema,["matched/cache/crema.npz","withdrawal/outputs/budget/crema"])
    require(base,["base/classic","base/src"])
    for x in (p,q):
        if not Path(x).is_file() or not os.access(x,os.X_OK):
            raise SystemExit("Not executable: "+x)
    for path in (SRC,base,assets,crema):
        if path == work or path in work.parents or work in path.parents:
            raise SystemExit("Choose an independent work directory outside both the inputs and the package.")
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        raise SystemExit("Work directory is not empty. Use a new path. No outputs were replaced.")
    work.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("code","logs","tables","runs","receipts","temp"):
        (work/name).mkdir()
    files = sorted(list((SRC/"code").glob("*.py")) + [SRC/f for f in
        ("job.sh","setup.sh","timers.sh","design.md","matrix.md","check_runs.py","replay.py")])
    record={}
    for f in files:
        key = f.relative_to(SRC).as_posix()
        shutil.copyfile(f,work/key)
        record[key]=hashlib.sha256((work/key).read_bytes()).hexdigest()
    if len(list((work/"code").glob("*.py"))) != 18:
        raise SystemExit("Incomplete driver set")
    (work/"plan.json").write_text(json.dumps({"commands":tasks,"files":record,"profile":a.profile,
        "devices":a.device},indent=2,sort_keys=True)+"\n",encoding="utf-8")
    env = dict(os.environ,C=str(base.parent),RUN_BASE=str(base),ASSET_BASE=str(assets),
               CREMA_RUN=str(crema),P=p,QPYTHON=q,PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONOPTIMIZE",None)
    env.pop("PYTHONPATH",None)
    return work,env

def execute(tasks,work,env,devices):
    def run(tag,device):
        args = ["bash","job.sh",tag,device,*tasks[tag][0]]
        start=time.time()
        print("START",tag,"GPU",device,flush=True)
        with (work/"logs"/(tag+".log")).open("xb") as log:
            code=subprocess.call(args,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT)
        receipt=work/"logs"/(tag+".exit")
        if code!=0 or not receipt.exists() or receipt.read_text().strip()!="0":
            raise RuntimeError(f"{tag} failed. Inspect logs/{tag}.log. The run directory is preserved.")
        print("OK",tag,round(time.time()-start,2),"s",flush=True)
    done=set()
    for tag in tasks:
        if tag.startswith("time-"):
            run(tag,devices[0]);done.add(tag)
    running={}
    with futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        while len(done)<len(tasks):
            busy = {x[1] for x in running.values()}
            planned = {x[0] for x in running.values()}
            for dev in devices:
                if dev in busy:continue
                tag=next((k for k,(_,needs) in tasks.items()
                    if k not in done and k not in planned and set(needs)<=done),None)
                if tag is None:break
                running[pool.submit(run,tag,dev)]=(tag,dev)
                planned.add(tag)
            if not running:raise RuntimeError("Invalid dependency graph")
            for f in futures.wait(running,return_when=futures.FIRST_COMPLETED).done:
                tag,dev=running.pop(f)
                f.result()
                done.add(tag)

def main():
    if not __debug__:raise SystemExit("Do not use -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",action="store_true")
    p.add_argument("--profile",choices=["full","core","qwen","sims2"],default="full")
    p.add_argument("--work")
    p.add_argument("--base",help="Completed full v1.1.0 run root")
    p.add_argument("--assets",help="v1.1.0 asset root")
    p.add_argument("--crema-run",help="Optional independent v1.1.0 CREMA-D workspace")
    p.add_argument("--encoder-python",default=sys.executable)
    p.add_argument("--decoder-python")
    p.add_argument("--device",default="0",help="One CUDA index or a comma-separated list")
    a=p.parse_args()
    ds=[x.strip() for x in a.device.split(",")]
    if not all(k.isdecimal() for k in ds) or len(set(map(int,ds))) != len(ds):
        raise SystemExit("Supply distinct nonnegative CUDA indices.")
    tasks=choose(a.profile,plan())
    assert all(set(v[1])<=tasks.keys() for v in tasks.values())
    if a.plan:
        print(json.dumps({"profile":a.profile,"count":len(tasks),"jobs":tasks},indent=2))
        return
    work,env=stage(a,tasks)
    execute(tasks,work,env,ds)
    if a.profile=="full":
        if len(list((work/"tables").glob("*.csv")))!=114:
            raise RuntimeError("Unexpected aggregate count")
        cmd=[env["P"],"-B",str(work/"check_runs.py"),str(work)]
        with (work/"row-replay.txt").open("xb") as log:
            subprocess.run(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print((work/"row-replay.txt").read_text(),end="")
    print("Completed",len(tasks),"jobs",flush=True)
if __name__=="__main__":main()
