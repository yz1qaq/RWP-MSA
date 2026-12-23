"""Use the exact outer groups, train IDs and held-out donor orders already frozen in R4."""

from lib5 import *

FOLDS = ("sims2", "meld")


def validate_plan():
    for line in (F5 / "protocol/folds.lock").read_text().splitlines()[1:]:
        h, name = line.split()
        assert h == sha(F5 / name)


def pick_fold(ds, f):
    assert ds in FOLDS and f in range(5)
    key = ds + "_group5"
    p = R4 / "patches" / "cv" / key / str(f)
    u = R4 / "outputs" / "cv" / key / str(f)
    assert sha(p / "locked.json") == read(u / "complete.json")["lock"]
    assert (
        sha(p / "train_idx.npz") == read(p / "locked.json")["hashes"]["train_idx.npz"]
    )
    tr = load(p / "train_idx.npz")
    ev = load(u / "meta.npz")
    assert not (set(tr["idx"]) & set(ev["idx"]) or set(tr["group"]) & set(ev["group"]))
    return tr, ev, p, u


def pool(ds):
    tr = [data5(ds, s) for s in SPLITS]
    meta = {
        k: np.concatenate([z[k] for z in tr])
        for k in ["tokens", "y", "idx", "length", "group", "block"]
    }
    meta = part(meta, np.argsort(meta["idx"]))
    z = readcache(ds)
    assert np.array_equal(meta["y"], np.sign(z["reg"][meta["idx"]]) + 1)
    assert np.all(np.diff(meta["idx"]) > 0)
    meta.update({k: z[k][meta["idx"]] for k in "av"})
    return meta


def subset(ds, f, z, standardize=True):
    a, b, src, out = pick_fold(ds, f)

    def r(q):
        jj = np.searchsorted(z["idx"], q["idx"])
        d = part(z, jj)
        for k in ("idx", "group", "y", "block"):
            if k in q:
                assert np.array_equal(d[k], q[k])
        return d

    tr = r(a)
    ev = r(b)
    assert len(z["y"]) == len(a["idx"]) + len(b["idx"])
    if standardize:
        weights = {}
        for c in "av":
            mu, sd = norm5(tr[c])
            weights[c + "_mean"] = mu
            weights[c + "_sd"] = sd
            for u in (tr, ev):
                u[c] = ((u[c] - mu) / sd).astype("f4")
        save(PATCH / "folds" / ds / str(f) / "features.npz", idx=tr["idx"], **weights)
    ev.update(order=b["order"], movable=b["movable"])
    assert np.array_equal(
        ev["block"][ev["order"]], np.broadcast_to(ev["block"], ev["order"].shape)
    )
    return tr, ev


def audit(ds):
    z = pool(ds)
    results = []
    indices = []
    sources = []
    for f in range(5):
        tr, ev = subset(ds, f, z)
        indices += list(ev["idx"])
        src = set(ev["group"])
        assert not src & set(sources)
        sources += list(src)
        results.append(
            dict(
                key=ds,
                fold=f,
                training=len(tr["idx"]),
                test=len(ev["idx"]),
                train_sources=len(set(tr["group"])),
                held_out_sources=len(src),
                overlap=len(set(tr["group"]) & src),
                movable=ev["movable"].sum(),
                train_idx=digest(tr["idx"]),
                test_idx=digest(ev["idx"]),
                order=digest(ev["order"]),
            )
        )
    assert np.array_equal(np.sort(indices), z["idx"])
    assert len(set(sources)) == len(set(z["group"]))
    print(ds, len(z["idx"]), len(sources), len(indices))
    return results


if __name__ == "__main__":
    validate_plan()
    tab5("fold_inputs", [r for ds in FOLDS for r in audit(ds)])
