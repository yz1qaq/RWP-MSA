"""Common train-only statistics, no gradients. Unique prediction ledger per stage."""

from netw import *
from scipy.linalg import solve
import csv
from contextlib import contextmanager

TASKS = [(ds, k) for ds in ("sst", "mosi", "simt", "sims") for k in (2, 3)]


def taskname(ds, k):
    return f"{ds}{k}"


def sup_index(y, k, seed):
    if k == -1:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.permutation(np.flatnonzero(y == c))[:k] for c in np.unique(y)]
    )


def centerall(ds, num, limit=512):
    return np.random.default_rng(956).permutation(num)[:limit]


def gap(x):
    return x[:, 2] - x[:, 0]


def ordinal(z, k, tau=0.32):
    if k == 2:
        return np.column_stack([-z, z])
    return np.column_stack([-z, np.full_like(z, tau), z])


def moment(u, ii):
    a = gap(u)[ii]
    return float(a.mean()), max(float(a.std()), 1e-7)


def standardized(v, center):
    return (gap(v) - center[0]) / center[1]


def affine(X, y, lam=1.0, normalize=False):
    # Penalized least-squares, unpenalized intercept, deterministic primal/dual.
    X = X.astype("f8")
    y = np.array(y, dtype="f8")
    m = X.mean(0)
    X -= m
    s = np.maximum(X.std(0), 1e-5) if normalize else np.ones(X.shape[1])
    X /= s
    y0 = y.mean(0)
    reg = max((X * X).sum() / len(X) * lam, 1e-9)
    if X.shape[1] <= len(X):
        G = X.T @ X
        G.flat[:: len(G) + 1] += reg
        W = solve(G, X.T @ (y - y0), assume_a="pos", check_finite=True)
    else:
        G = X @ X.T
        G.flat[:: len(G) + 1] += reg
        W = X.T @ solve(G, y - y0, assume_a="pos", check_finite=True)
    W = W / s.reshape((-1,) + (1,) * (y.ndim - 1))
    return W, y0 - m @ W


def apply(w, X):
    return X @ w[0] + w[1]


def head(X, y, n, kind, reg=1.0):
    if kind == "ridge":
        return affine(X, np.eye(n)[y], reg)
    if kind == "centroid":
        w = np.stack([X[y == c].mean(0) for c in range(n)], axis=1).astype("f8")
        return w, -0.5 * (w * w).sum(0)
    raise ValueError(kind)


class Ledger:
    def __init__(self, run, ds, n, split):
        if split == "test":
            check_lock()
        self.split = split
        self.ds = ds
        self.n = n
        self.z = corpus(ds, split, n)
        self.y = self.z["y"]
        self.scores = {}
        self.stem = R / run / split / taskname(ds, n)
        self.stem.parent.mkdir(exist_ok=True, parents=True)

    def add(self, name, logits):
        assert name not in self.scores, name
        x = np.asarray(logits, dtype=np.float32)
        assert x.shape == (len(self.y), self.n) and np.isfinite(x).all(), (
            name,
            x.shape,
        )
        self.scores[name] = x
        return few(self.y, x)

    def done(self):
        # No raw utterances or modality features. Row ID and group are opaque per-dataset hashes.
        def idhash(x):
            return hashlib.sha256((self.ds + "|" + str(x)).encode()).hexdigest()[:20]

        ids = np.array([idhash(x) for x in self.z["ids"]])
        grp = np.array([idhash(x) for x in self.z["grp"]])
        s = {k: metrics(self.y, x.argmax(1), self.n) for k, x in self.scores.items()}
        v = dict(
            ids=ids,
            group=grp,
            y=self.y,
            methods=np.array(list(self.scores)),
            scores=np.stack(list(self.scores.values())),
        )
        np.savez_compressed(str(self.stem) + ".npz", **v)
        dump(str(self.stem) + ".json", s)
        return s


def scores_mlp(d, k, s, tm, tag):
    z = getfeat(d, s, corpus(d, s, 3), tm, tag, ["logits"])["logits"]
    return z


def basic(d, k, split, tag):
    L = Ledger("heads_" + tag, d, k, split)
    train = corpus(d, "train", k)
    va = L.z
    unlab = corpus(d, "train", 3)
    idx = centerall(d, len(unlab["ix"]))
    prior = np.bincount(train["y"], minlength=k)
    L.add("prior", np.tile(prior, (len(va["y"]), 1)))
    ss = []
    pars = {}
    for tm in (0, 1, 2):
        u = scores_mlp(d, k, "train", tm, tag)
        a = scores_mlp(d, k, split, tm, tag)[va["ix"]]
        mu_sd = moment(u, idx)
        L.add("raw" + str(tm), select(a, k))
        L.add("center" + str(tm), select(a - u[idx].mean(0), k))
        z = standardized(a, mu_sd)
        ss.append(z)
        L.add("ord" + str(tm), ordinal(z, k))
        pars[tm] = dict(mean=mu_sd[0], sd=mu_sd[1])
    L.add("ensemble", ordinal(np.mean(ss, axis=0), k))
    tr = getfeat(d, "train", train, tag=tag)
    vt = getfeat(d, split, va, tag=tag)
    weights = {}
    for key in ["cls", "mean", "m8", "last", "pre", "stack"]:
        X = (
            np.hstack([tr[a] for a in ["m4", "m8", "last"]])
            if key == "stack"
            else tr[key]
        )
        Q = (
            np.hstack([vt[a] for a in ["m4", "m8", "last"]])
            if key == "stack"
            else vt[key]
        )
        for kind in ["centroid", "ridge"]:
            w = head(X, train["y"], k, kind)
            name = kind + "_" + key
            L.add(name, apply(w, Q))
            weights[name + "_W"], weights[name + "_b"] = w
        if key in ["last", "pre", "stack"]:
            for nv in [16, 64]:
                for rep in [17, 31, 47, 61, 89]:
                    i = sup_index(train["y"], nv, rep)
                    w = head(X[i], train["y"][i], k, "ridge")
                    name = "ridge_%s_%s_%s" % (key, nv, rep)
                    L.add(name, apply(w, Q))
                    weights[name + "_W"], weights[name + "_b"] = w
    if split == "valid":
        folder = A / "readouts"
        folder.mkdir(exist_ok=True)
        dump(folder / f"{tag}_{d}{k}.json", pars)
        np.savez_compressed(folder / f"{tag}_{d}{k}.npz", **weights)
    s = L.done()
    print(
        d,
        k,
        tag,
        "mF1",
        [
            (p, round(s[p]["mf"] * 100, 2))
            for p in [
                "ord0",
                "ord1",
                "ensemble",
                "centroid_last",
                "ridge_pre",
                "ridge_last",
                "ridge_stack",
            ]
        ],
        flush=True,
    )


if __name__ == "__main__":
    for ds, n in TASKS:
        for tag in ["base", "H"]:
            basic(ds, n, "test" if "--final" in sys.argv else "valid", tag)
