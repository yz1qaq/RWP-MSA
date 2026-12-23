"""Inference stages never inspect a held-out split until the run is fixed."""

from common import *
import re

LANG = {
    "sst": "en",
    "mosi": "en",
    "simt": "zh",
    "sims": "zh",
    "tweet": "en",
    "chn": "zh",
}


def base(data):
    return "sims" if data == "simt" else data


def split_path(data, split):
    return C / f"{base(data)}_{split}.npz"


def sign2(reg, key):
    return np.asarray(reg > 0, dtype=int)


def corpus(data, split="train", task=3):
    if split == "test":
        check_lock()
    with np.load(split_path(data, split), allow_pickle=False) as z:
        info = {k: z[k] for k in z.files}
    info["reg"] = info["regt"] if data == "simt" else info["reg"]
    reg = info["reg"]
    if task == 2:
        ii = (reg != 0) if data in ("mosi", "sst", "tweet") else np.ones(len(reg), bool)
        info["y"] = sign2(reg, data)
    elif task == 3:
        ii = np.ones(len(reg), bool)
        info["y"] = np.sign(reg).astype(int) + 1
    else:
        raise ValueError(task)
    info["ix"] = np.arange(len(reg))
    return {k: v[ii] for k, v in info.items()}


def check_lock():
    manifest = P / "lock.json"
    if not manifest.exists():
        raise RuntimeError("No final protocol lock")
    for f, h in read(manifest)["files"].items():
        assert sha(ROOT / f) == h, ("Protocol changed", f)


def save_split(ds, sp, ids, text, reg, **kw):
    ids = np.asarray(ids, dtype="U")
    text = np.asarray(text, dtype="U")
    reg = np.asarray(reg, dtype="f8").reshape(-1)
    n = len(ids)
    assert len(set(ids)) == n and len(reg) == len(text) == n and np.isfinite(reg).all()
    assert all(len(x) == n for x in kw.values())
    grp = [i.split("$_$")[0] for i in ids] if ds in ["sims", "mosi"] else ids
    arrays = dict(text=text, ids=ids, reg=reg, grp=np.asarray(grp, dtype="U"), **kw)
    assert not any(v.dtype.hasobject for v in arrays.values())
    np.savez_compressed(split_path(ds, sp), **arrays)
    print(
        ds,
        sp,
        n,
        "unique_text",
        len(set(text)),
        "unique_groups",
        len(set(grp)),
        "blank",
        sum(not a.strip() for a in text),
    )


def statseq(arr, lens):
    # Use the published prefix lengths. No target label or text-derived feature here.
    out = []
    lengths = []
    for v, l in zip(arr, lens):
        v = np.nan_to_num(
            v[: max(1, min(int(l), len(v)))].astype("f4"),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        d = (
            np.mean(np.abs(np.diff(v, axis=0)), axis=0)
            if len(v) > 1
            else np.zeros_like(v[0])
        )
        out.append(np.r_[v.mean(0), v.std(0), d])
    a = np.stack(out)
    assert np.isfinite(a).all()
    return a


def prep(ds, heldout=False):
    if heldout:
        check_lock()
    splits = ["test"] if heldout else ["train", "valid"]
    if ds == "sst":
        for sp in splits:
            tag = {"valid": "dev"}.get(sp, sp)
            f = validated("sst5/" + tag + ".jsonl")
            rows = [json.loads(s) for s in f.read_text().splitlines() if s.strip()]
            assert len(rows) == dict(train=8544, valid=1101, test=2210)[sp]
            assert all(x["label"] in range(5) for x in rows)
            save_split(
                ds,
                sp,
                [f"sst-{sp}-{i}" for i in range(len(rows))],
                [x["text"] for x in rows],
                [(x["label"] - 2) / 2 for x in rows],
            )
    elif ds in ["mosi", "sims"]:
        dat = avdata(ds)
        for sp in splits:
            d = dat[sp]
            labels = np.asarray(d["regression_labels"]).reshape(-1)
            classes = np.asarray(d["classification_labels"]).reshape(-1)
            assert np.array_equal(np.sign(labels) + 1, classes)
            add = {}
            if ds == "sims":
                add["regt"] = np.asarray(d["regression_labels_T"]).flatten()
                assert np.array_equal(
                    np.sign(add["regt"]) + 1,
                    np.asarray(d["classification_labels_T"]).reshape(-1),
                )
                assert not np.any((abs(labels) > 0) & (abs(labels) <= 0.1))
            for mod, k in [("audio", "a"), ("vision", "v")]:
                add[k] = statseq(d[mod], d[mod + "_lengths"])
            save_split(ds, sp, d["id"], d["raw_text"], labels, **add)
    else:
        raise ValueError(ds)


def audit(heldout):
    out = {}
    for key in ("sst", "mosi", "simt", "sims"):
        sps = ["train", "valid"] + (["test"] if heldout else [])
        seen = set()
        seen_grp = set()
        res = {}
        for sp in sps:
            z = corpus(key, sp, 3)
            texts = set("".join(w.lower().split()) for w in z["text"])
            gr = set(z["grp"])
            res[sp] = dict(
                n=len(z["ids"]),
                texts=len(texts),
                groups=len(gr),
                overlap_text=len(texts & seen),
                overlap_group=len(gr & seen_grp),
                counts_3=np.bincount(z["y"], minlength=3),
                counts_2=np.bincount(corpus(key, sp, 2)["y"], minlength=2),
            )
            seen |= texts
            seen_grp |= gr
        out[key] = res
    runlog("data_audit_" + ("final" if heldout else "dev"), out)


if __name__ == "__main__":
    h = "--final" in sys.argv
    for ds in ("sst", "mosi", "sims"):
        prep(ds, h)
    audit(h)
