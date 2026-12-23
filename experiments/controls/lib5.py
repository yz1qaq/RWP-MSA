"""R5 uses immutable R2/R3/R4 input trees. Never store raw features in the portable archive."""

from stats3 import *
from types import SimpleNamespace
import io, itertools, random, shutil

F5 = Path(os.environ["F"]).resolve()
R4 = Path(os.environ["Z"]).resolve()
assert F5.parent == R3.parent and F5 not in (ROOT, R3, R4)
TC = F5 / "tables"
OUT = F5 / "outputs"
CHECK = F5 / "checks"
PATCH = F5 / "patches"
CACHE = F5 / "cache"
DATASETS = ("sims2", "mosei", "meld")
SEEDS = (17, 31, 47)
NEURALS = ("lora", "lora_text", "mag", "late", "ft_text")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def npsafe(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.bool_, np.floating)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def put(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        assert p.read_text(encoding="utf8") == text, p
        return
    stage = p.with_suffix(p.suffix + ".tmp" + str(os.getpid()))
    stage.write_text(text, encoding="utf8")
    stage.replace(p)


def record(p, x):
    put(
        p,
        json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2, default=npsafe)
        + "\n",
    )


def rows5(name):
    with (TC / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def tab5(name, rows):
    items = list(rows)
    assert items
    f = io.StringIO()
    w = csv.DictWriter(
        f,
        fieldnames=list(dict.fromkeys(k for v in items for k in v)),
        lineterminator="\n",
    )
    w.writeheader()
    for v in items:
        assert all(
            not isinstance(r, (float, np.floating)) or np.isfinite(r)
            for r in v.values()
        ), v
        w.writerow(v)
    put(TC / (name + ".csv"), f.getvalue())


def fixed5(kind):
    return int(hashlib.sha256(("R5|" + kind).encode()).hexdigest()[:8], 16)


def draw5(g, tag, repeat=5000):
    by = factor(g)
    n = by.max() + 1
    return by, np.random.default_rng(fixed5(tag)).multinomial(
        n, np.ones(n) / n, size=repeat
    ).astype(float)


def known(key):
    return "zh" if key == "sims2" else "en"


def tpath(key):
    return os.environ["WSP_ZH" if known(key) == "zh" else "WSP_EN"]


def data5(key, split):
    assert key in DATASETS and split in SPLITS
    return load(CACHE / key / (split + ".npz"))


def quick(y, lo):
    c = conf(y, pred(lo))
    z = stats(c)
    return {
        **{k: z[k] for k in ("f1", "acc", "U_rec", "U_fp", "U_f1", "N_f1", "P_f1")},
        **fields(c),
    }


def disk(amount=8):
    assert shutil.disk_usage(F5).free > amount * 1024**3


def norm5(a):
    m = a.astype("f8").mean(0)
    s = a.astype("f8").std(0).clip(min=1.0e-5)
    return m, s


def diagnostic(o, y, ok, full, ideal=None):
    d = dresp(full)
    res = {}
    pre = np.mean(d[:, ok] ** 2, axis=(0, 1))
    assert (pre > 0).all()
    for j, act in enumerate(AX):
        after = dresp(o[act])
        dif = after - d
        dif[..., j] = after[..., j]
        rel = 100 * np.sqrt(np.mean(dif[:, ok] ** 2, axis=(0, 1)) / pre)
        row = dict(
            action=act,
            **dict(zip(AX, rel)),
            E=rel.max(),
            target=rel[j],
            collateral=np.delete(rel, j).max()
        )
        if ideal is not None:
            mismatch = pred(o[act][0]) != pred(ideal[act])
            row.update(disagreements=mismatch.sum(), gap=100 * mismatch.mean())
        res[act] = row
    return res


def batch5(n, sz):
    return [slice(x, min(n, x + sz)) for x in range(0, n, sz)]
