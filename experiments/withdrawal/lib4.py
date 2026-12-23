"""R4 shared definitions. R2 and R3 are dependency trees and are never output destinations."""

from stats3 import *
import itertools, shutil

Z = Path(os.environ["Z"]).resolve()
assert Z.parent == R3.parent and Z not in (HERE, ROOT, R3)
out4 = Z / "outputs"
checks = Z / "checks"
tables = Z / "tables"
patches = Z / "patches"
allkeys = [
    "sims2",
    "meld",
    "crema",
    "meld_distil",
    "crema_distil",
    "meld_electra",
    "crema_electra",
    "crema_transfer",
]


def csv4(key, rows):
    p = tables / (key + ".csv")
    rows = list(rows)
    assert rows, key
    import io

    f = io.StringIO()
    w = csv.DictWriter(
        f,
        fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
        lineterminator="\n",
    )
    w.writeheader()
    for r in rows:
        w.writerow(
            {
                k: (
                    ""
                    if isinstance(v, (float, np.floating)) and not math.isfinite(v)
                    else v
                )
                for k, v in r.items()
            }
        )
    if p.exists():
        assert p.read_text() == f.getvalue(), p
    else:
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(f.getvalue())


def csvread(key):
    with (tables / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def stream4(tag):
    return np.random.default_rng(
        int(hashlib.sha256(("WSP|R4|" + tag).encode()).hexdigest()[:16], 16)
    )


def boot4(groups, tag, n=5000):
    by = factor(groups)
    N = by.max() + 1
    return by, stream4(tag).multinomial(N, np.ones(N) / N, size=n).astype(float)


def average(x, w, by, use=None):
    x = np.asarray(x, dtype="f8")
    if use is None:
        use = np.ones(len(x), bool)
    use = np.asarray(use)
    N = w.shape[1]
    a = grouptotal(by[use], x[use], N)
    b = grouptotal(by[use], np.ones(use.sum()), N)
    denom = w @ b
    num = w @ a
    if x.ndim == 2:
        denom = denom[:, None]
    return np.divide(num, denom, out=np.full_like(num, np.nan), where=denom > 0)


def interval(key, x):
    a, b = ci(x)
    return {key + "_lo": a, key + "_hi": b, key + "_valid": int(np.isfinite(x).sum())}


def ctr(x):
    return x - x.mean(-1, keepdims=True)


def predictions(data, ax):
    q = data[ax]
    return q[0] if q.ndim == 3 else q


def oracle(full, external, u):
    return full - (predictions(external, "full") - predictions(external, u))


def roll(q, y, g, v):
    a, b = boot4(g, "class/" + q)
    return per_metrics(a, b, y, v)


def limit_space(amount):
    free = shutil.disk_usage(Z).free
    assert free > amount + 15000000000, (free, amount)


def cirow(prefix, point, b, fields):
    return {
        k: v
        for j in fields
        for k, v in bounds(prefix + j, float(point[j]), b[j]).items()
    }
