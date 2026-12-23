"""Replay a lower-bound diagnostic after run_extra.py. Requires the original encoder environment."""
import argparse,os,subprocess,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
from bound_stats import PROTOCOLS
def main():
    if not __debug__:raise RuntimeError("Do not use -O")
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","base","extra","output","assets"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--crema-run",type=Path)
    p.add_argument("--encoder-python",default=sys.executable)
    p.add_argument("--device",default="0")
    a=p.parse_args()
    if not a.device.isdecimal():raise SystemExit("Supply a single CUDA device index.")
    os.umask(0o077)
    base,assets,work,extra,out=[x.resolve() for x in (a.base,a.assets,a.work,a.extra,a.output)]
    crema=(a.crema_run or a.base).resolve()
    py=str(Path(a.encoder_python).absolute())
    if any(p==out or p in out.parents for p in (ROOT,base,assets,work,crema,extra)):
        raise SystemExit("Supply a fresh directory outside the study inputs.")
    for k in PROTOCOLS[:4]:
        if not (extra/k/"locked_assignment.json").is_file():raise SystemExit("Run run_extra.py first")
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,C=str(base.parent),P=py,RUN_BASE=str(base),CREMA_RUN=str(crema),
             ASSET_BASE=str(assets),CUDA_VISIBLE_DEVICES=a.device,OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONNOUSERSITE="1")
    env.pop("PYTHONOPTIMIZE",None);env.pop("PYTHONPATH",None)
    stage=out/"scratch";stage.mkdir()
    shutil.copytree(ROOT/"code",stage/"code")
    shutil.copyfile(ROOT/"setup.sh",stage/"setup.sh")
    for ds in PROTOCOLS:
        script='source setup.sh; prepare "$1"; exec "$P" -B -u "$2" "$1" "$3" "$4" "$5"'
        cmd=["bash","-c",script,"_",ds,str(ROOT/"bound_replay.py"),str(work),str(extra),str(out)]
        subprocess.run(cmd,check=True,env=env,cwd=stage)
    subprocess.run([py,"-B","-u",str(ROOT/"bound_stats.py"),str(work),str(out)],
                   cwd=out,check=True,env=env)
if __name__=="__main__":main()
