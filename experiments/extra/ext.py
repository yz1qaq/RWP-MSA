"""Isolated post-lock work. The original chronology and result names stay intact."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from native import *

LANG["mosei"] = "en"
EE = A / "extra"
EX = C / "extra"
EX.mkdir(parents=True, exist_ok=True)
MO = ROOT / "replication" / "mosei"
EMO = MO / "output"


def gatecheck(ds, sp, phase=None):
    if sp != "test":
        return
    check_lock()
    if ds == "mosei" or phase:
        family = "mosei" if ds == "mosei" else "base"
        stamp = ROOT / "extensions" / ("seal_" + family + ".json")
        if not stamp.exists():
            raise RuntimeError("Please seal the extension first")
        for f, h in read(stamp)["code"].items():
            assert sha(ROOT / f) == h, f


def ext_data(ds, sp, k):
    gatecheck(ds, sp)
    if ds != "mosei":
        return corpus(ds, sp, k)
    z = corpus("mosei", sp, 3)
    if k == 2:
        good = z["reg"] != 0
        z = {key: value[good] for key, value in z.items()}
        z["y"] = np.asarray(z["reg"] > 0, dtype=int)
    return z


def tasks(mo):
    return [("mosei", 2), ("mosei", 3)] if mo else TASKS


def ismm(ds):
    return ds in ("mosi", "sims", "mosei")


def dsfunc(ds):
    return "mosi" if ds == "mosei" else ds


class ExtLedger(Ledger):
    def __init__(self, run, ds, n, sp):
        self.split = sp
        self.ds = ds
        self.n = n
        self.z = ext_data(ds, sp, n)
        self.y = self.z["y"]
        self.scores = {}
        self.stem = R / run / sp / taskname(ds, n)
        self.stem.parent.mkdir(exist_ok=True, parents=True)


def extension_feats(ds, sp, items, k):
    data = items
    if k in ("pre", "last", "cls", "m4", "m8", "mean", "logits"):
        return getfeat(ds, sp, data, keys=[k])[k]
    return np.load(
        EX / (base(ds) + "_" + sp + "_" + k + ".npy"), mmap_mode="r", allow_pickle=False
    )[data["ix"]]


def launch(fn, multimodal=False):
    part = "test" if "--final" in sys.argv else "valid"
    mo = "--mosei" in sys.argv
    gatecheck("mosei" if mo else "sst", part, "checks")
    for lang in (["en"] if mo else ["en", "zh"]):
        todo = [
            (ds, k)
            for ds, k in tasks(mo)
            if LANG[ds] == lang and (not multimodal or ismm(ds))
        ]
        if not todo:
            continue
        net, t = fresh(lang)
        for ds, k in todo:
            fn(net, t, ds, k, part)
        del net, t
