"""Common R3 record format. R2 is read-only. Use a separate output folder per experiment."""

from study import *
import math, platform, subprocess

R3 = Path(os.environ["R"]).resolve()
assert R3 != ROOT and R3 != HERE and (R3 / "protocol/plan.lock").is_file()
Q3 = R3 / "protocol"
K3 = R3 / "cache"
T3 = R3 / "tables"
P3 = R3 / "patches"
D3 = R3 / "outputs"
C3 = R3 / "checks"
AX = ["AP", "AN", "VP", "VN"]
BASIS = np.array([[-1.0, 0.0, 1.0], [-1.0, 2.0, -1.0]]).T / np.sqrt([2, 6])


def rng(key):
    return np.random.default_rng(
        int(hashlib.sha256(("R3|" + key).encode()).hexdigest()[:16], 16)
    )


def table(key, rows):
    rows = list(rows)
    assert rows
    import io

    s = io.StringIO()
    w = csv.DictWriter(
        s,
        fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
        lineterminator="\n",
    )
    w.writeheader()
    for row in rows:
        w.writerow(
            {
                k: (
                    ""
                    if isinstance(v, (float, np.floating)) and not math.isfinite(v)
                    else v
                )
                for k, v in row.items()
            }
        )
    p = T3 / (key + ".csv")
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.exists():
        assert p.read_text() == s.getvalue(), p
    else:
        p.write_text(s.getvalue())


def readtab(name):
    with (T3 / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def summary(x):
    return dict(
        zip(
            ("mean", "median", "p95", "p99", "max"),
            [np.mean(x), *np.percentile(x, [50, 95, 99, 100])],
        )
    )


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def checklock(p):
    for line in p.read_text().splitlines()[1:]:
        expected, f = line.split(maxsplit=1)
        assert sha(R3 / f) == expected, (p, f)


def dataset(ds):
    return ds.split("_")[0]


def sec():
    import torch

    torch.cuda.synchronize()
    return time.perf_counter()


def hardware():
    import torch

    return dict(
        name=torch.cuda.get_device_name(0),
        cuda=torch.version.cuda,
        torch=torch.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        batch=512,
    )


def bootstrap(group, tag, repeat=5000):
    by = factor(group)
    N = by.max() + 1
    w = rng("boot/" + tag).multinomial(N, np.ones(N) / N, size=repeat).astype(float)
    return by, w


def grouptotal(by, x, ng=None):
    x = np.asarray(x)
    out = np.zeros(((by.max() + 1 if ng is None else ng),) + x.shape[1:], float)
    np.add.at(out, by, x)
    return out


def ci(b, level=0.95):
    good = np.asarray(b)[np.isfinite(b)]
    if len(good) == 0:
        return [np.nan, np.nan]
    return np.quantile(good, [(1 - level) / 2, (1 + level) / 2])


def bounds(key, v, dist, level=0.95):
    l, u = ci(dist, level)
    return {
        key: v,
        key + "_lo": l,
        key + "_hi": u,
        key + "_valid": int(np.isfinite(dist).sum()),
    }


def weightmean(weights, by, x):
    counts = grouptotal(by, np.ones(len(by)))
    sums = grouptotal(by, x)
    return (weights @ sums) / (weights @ counts)


def ofile(key, name):
    return D3 / key / (name + ".npz")
