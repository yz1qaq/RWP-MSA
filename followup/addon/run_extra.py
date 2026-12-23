"""Optional adversarial controls. Use an empty output path. Never change the main results."""
import argparse,os,subprocess,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
from conflicts import DSETS
def main():
    if not __debug__:raise RuntimeError("Do not use -O")
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","base","output","assets"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--crema-run",type=Path)
    p.add_argument("--encoder-python",default=sys.executable)
    p.add_argument("--device",default="0")
    p.add_argument("--reuse-joined",type=Path,help="Optional verified output of conflicts.py for the SAME work directory")
    a=p.parse_args()
    if not a.device.isdecimal():raise SystemExit("Supply a single device index")
    os.umask(0o077)
    base=a.base.resolve();assets=a.assets.resolve();work=a.work.resolve()
    crema=(a.crema_run or a.base).resolve()
    out=a.output.resolve();py=str(Path(a.encoder_python).absolute())
    if any(p==out or p in out.parents for p in (ROOT,base,assets,work,crema)):
        raise SystemExit("Supply a fresh directory outside the study inputs.")
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,C=str(base.parent),P=py,RUN_BASE=str(base),CREMA_RUN=str(crema),
             ASSET_BASE=str(assets),CUDA_VISIBLE_DEVICES=a.device,OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONNOUSERSITE="1")
    env.pop("PYTHONOPTIMIZE",None);env.pop("PYTHONPATH",None)
    joined=a.reuse_joined.resolve() if a.reuse_joined else out/"joined"
    if not a.reuse_joined:
        subprocess.run([py,"-u","-B",str(ROOT/"conflicts.py"),"--base",str(base),"--crema-run",str(crema),
                        "--work",str(work),"--output",str(joined)],cwd=out,check=True,env=env)
    stage=out/"scratch";stage.mkdir()
    shutil.copytree(ROOT/"code",stage/"code")
    shutil.copyfile(ROOT/"setup.sh",stage/"setup.sh")
    for ds in DSETS:
        script='source setup.sh; prepare "$1"; exec "$P" -B -u "$2" "$1" "$3" "$4"'
        cmd=["bash","-c",script,"_",ds,str(ROOT/"paired_units.py"),str(work),str(out)]
        subprocess.run(cmd,check=True,env=env,cwd=stage)
    subprocess.run([py,"-u","-B",str(ROOT/"assignment_stats.py"),str(work),str(joined),str(out)],
                   cwd=out,check=True,env=env)
if __name__=="__main__":main()
