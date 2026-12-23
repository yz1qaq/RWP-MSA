"""Shared paths and append-only experiment records for the follow-up."""
from pathlib import Path
import hashlib, io, os, sys, csv, time, json
import numpy as np
WORK=Path(os.environ["W"]).resolve()
ROOT=WORK/"runs"
TAB=WORK/"tables"
def digest(path):
    s=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): s.update(b)
    return s.hexdigest()
def clean(x):
    if isinstance(x,(np.generic,np.ndarray)):return x.tolist()
    if isinstance(x,Path):return str(x)
    raise TypeError(str(type(x)))
def put(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,default=clean,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+"\n"
    if path.exists():assert path.read_text()==text,path
    else:
        with path.open("x")as f:f.write(text)
def table(stem,rows):
    rows=list(rows);assert rows
    dest=TAB/(stem+".csv")
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
    w.writeheader()
    for r in rows:
        for k,v in r.items():
            if isinstance(v,(float,np.floating)):assert np.isfinite(v),(k,v)
        w.writerow(r)
    if dest.exists():assert dest.read_text()==f.getvalue(),dest
    else:
        with dest.open("x")as out:out.write(f.getvalue())
def arrays(path,**kwargs):
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True)
    for key,val in kwargs.items():
        q=np.asarray(val);assert not q.dtype.hasobject,key
        if q.dtype.kind=='f':assert np.isfinite(q).all(),key
    assert not p.exists(),p
    t=p.with_suffix('.temp.'+str(os.getpid()))
    with t.open("xb")as f:np.savez_compressed(f,**kwargs)
    t.rename(p)
def load(p):
    with np.load(p,allow_pickle=False)as f:return dict(f)
def read(p):return json.loads(Path(p).read_text())
def profile():
    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','1')))
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(4321)
    np.random.seed(4321)
    assert torch.cuda.is_available()
def score(y,s):
    labels=np.argmax(s,-1)
    c=s.shape[1]
    assert labels.shape==y.shape and y.min()>=0 and y.max()<c
    cm=np.bincount(y*c+labels,minlength=c*c).reshape(c,c)
    return float(100*np.mean(2*np.diag(cm)/np.maximum(1,cm.sum(0)+cm.sum(1)))),float(100*np.mean(labels==y))
def rms(x,axis=None):return np.sqrt(np.mean(np.square(np.asarray(x,dtype=np.float64)),axis=axis))
def ci(y):return tuple(map(float,np.quantile(y,[.025,.975])))
def ratio(x,y):return 100*float(x)/float(y) if y>1e-9 else None
def seed(s):return int(hashlib.sha256(("R8."+s).encode()).hexdigest()[:16],16)
def rng(s):return np.random.default_rng(seed(s))
def summary(tag):
    print(time.strftime("%H:%M:%S",time.gmtime()),tag,flush=True)
def check_patch(a,patch,raw,av,selected=13):
    import matched3 as m
    pre=m.pe.backup(a.net,patch["positions"])
    with m.n.written(a.net,patch):
        ii,actual=m.pe.direct(a.net,a.t,a.lang,a.ix,a.te,patch,av,count=selected)
    assert m.pe.is_back(a.net,pre)
    diff=np.max(np.abs(actual-raw[ii]))
    assert diff<.005, float(diff)
    return dict(native_n=len(ii),native_max_abs=float(diff),native_changes=int((actual.argmax(-1)!=raw[ii].argmax(-1)).sum()))
