"""Common deterministic data formats. No raw examples in exports."""

from pathlib import Path
import numpy as np
import json, csv, time, hashlib, os, sys, unicodedata, re, collections

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
Q = HERE / "protocol"
D = HERE / "results"
T = HERE / "tables"
P = HERE / "patches"
C = HERE / "cache"
IN = HERE / "inputs"
SPLITS = ("train", "valid", "test")


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def save(path, **d):
    p = Path(path)
    p.parent.mkdir(exist_ok=True, parents=True)
    for k, v in d.items():
        z = np.asarray(v)
        assert not z.dtype.hasobject, k
        if z.dtype.kind == "f":
            assert np.isfinite(z).all(), k
    if p.exists():
        old = load(p)
        assert set(old) == set(d) and all(
            np.array_equal(old[k], v) for k, v in d.items()
        ), p
        return
    tmp = p.with_suffix(".tmp-" + str(os.getpid()))
    with tmp.open("xb") as f:
        np.savez_compressed(f, **d)
    tmp.replace(p)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def dump(path, x):
    p = Path(path)
    p.parent.mkdir(exist_ok=True, parents=True)
    s = (
        json.dumps(
            x,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: (
                x.tolist() if isinstance(x, (np.ndarray, np.generic)) else str(x)
            ),
        )
        + "\n"
    )
    if p.exists():
        assert p.read_text(encoding="utf8") == s, p
    else:
        p.write_text(s, encoding="utf8")


def tab(p, rows):
    rows = list(rows)
    assert rows, p
    p = T / (p + ".csv")
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def csvs(p):
    with (T / (p + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for a in iter(lambda: f.read(8 << 20), b""):
            h.update(a)
    return h.hexdigest()


def seed(key):
    return int(hashlib.sha256(("BERT-R2|" + key).encode()).hexdigest()[:8], 16)


def check(keys=("01", "src")):
    """Keep the named checks, with a digest ledger generated for this checkout."""
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    for what in keys:
        lines = (Q / (what + ".lock")).read_text().strip().splitlines()[1:]
        assert lines, what
        for line in lines:
            h, p = line.split(maxsplit=1)
            assert sha(HERE / p) == h, (p, what)


def study_host():
    assert ROOT == Path(os.environ["WSP_ROOT"]) and Path.cwd() == HERE
    sys.path.insert(0, str(ROOT / "src"))
    check()


def norm(s):
    return "".join(
        c for c in unicodedata.normalize("NFKC", str(s)).casefold() if c.isalnum()
    )


def factor(x):
    return np.unique(x, return_inverse=True)[1].reshape(-1).astype("i4")


def part(d, i):
    return {k: v[i] for k, v in d.items()}


def readcache(ds):
    return load(C / (ds + ".npz"))


def audit_data(ds, d, extra=None):
    n = len(d["ids"])
    assert all(len(v) == n for v in d.values())
    assert len(set(d["ids"])) == n and all(
        d[k].ndim == 1 for k in ["reg", "grp", "text", "split", "ids", "source"]
    )
    assert all(d[k].ndim == 2 for k in ["a", "v"])
    s = {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in d.items()}
    tr = d["split"] == "train"
    word = np.array([norm(x) for x in d["text"]])
    stats = {}
    for split in np.unique(d["split"]):
        i = d["split"] == split
        group = lambda k: len(set(d[k][i]))
        overlap = lambda x: int(np.isin(x[i], x[tr]).sum())
        stats[split] = dict(
            n=int(i.sum()),
            n_group=group("grp"),
            n_source=group("source"),
            n_exact_words=len(set(word[i])),
            empty=int((word[i] == "").sum()),
            sign_counts=np.bincount(np.sign(d["reg"][i]).astype("i4") + 1, minlength=3),
            overlap_train_text=overlap(word),
            overlap_train_group=overlap(d["grp"]),
            overlap_train_source=overlap(d["source"]),
        )
    save(C / (ds + ".npz"), **d)
    dump(D / "inputs" / (ds + ".json"), dict(fields=s, splits=stats, extra=extra or {}))
    print(
        ds,
        {k: a["n"] for k, a in stats.items()},
        d["a"].shape,
        d["v"].shape,
        flush=True,
    )
