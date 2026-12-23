"""Primary five paired estimates. One row of the bootstrap samples whole actors."""

from stats3 import *


def primary():
    key = "crema"
    checklock(Q3 / "independent.lock")
    z = load(ofile(key, "meta"))
    y = z["y"]
    g = z["group"]
    assert len(np.unique(g)) == 31
    d = load(ofile(key, "dedicated_ridge"))
    rows = []
    draws = {}

    def record(name, n, ng, pt, dist):
        assert len(dist) == 5000 and np.isfinite(dist).all()
        lo, hi = ci(dist, 0.99)
        rows.append(
            dict(
                contrast=name,
                n=n,
                actors=ng,
                **bounds("estimate", pt, dist),
                lo99=lo,
                hi99=hi,
                positive99=int(lo > 0)
            )
        )
        draws[name] = dist

    by, w = bootstrap(g, key + "/classification")
    s, b, _ = per_metrics(by, w, y, pred(d["full"][0]))
    t, r, _ = per_metrics(by, w, y, pred(d["text"]))
    for name in ("f1", "acc"):
        record(name, len(y), w.shape[1], s[name] - t[name], b[name] - r[name])
    ok = z["movable"]
    by, w = bootstrap(g[ok], key + "/response")

    def vp(name):
        f = load(D3 / key / "paired_sufficient" / (name + ".npz"))
        assert np.array_equal(f["groups"], np.unique(g[ok]))
        u = f["VP"]
        boot = rep_error((w @ u.reshape(len(u), -1)).reshape(len(w), 4, 2)).max(1)
        return rep_error(u.sum(0)).max(), boot

    ref, q = vp("dedicated_ridge")
    for k, title in [
        ("whole_ridge", "pair_VP"),
        ("dedicated_initial", "calibration_VP"),
    ]:
        base, t = vp(k)
        record(title, int(ok.sum()), w.shape[1], base - ref, t - q)
    yv = z["humanV"]
    valid = (abs(yv) == 1) & ok
    sign = np.sign((d["full"][0].astype(float) - d["VP"][0]) @ BASIS[:, 0])
    sh = load(D3 / key / "dedicated_ridge_perm_V.npz")
    assert np.array_equal(sh["order"], z["shuffle"])
    per = (sign[valid] == yv[valid]).astype(float) - (
        np.sign(sh["direct"][:, valid, 0]) == yv[valid]
    ).mean(0)
    by, w = bootstrap(g[valid], key + "/sign-test")
    record(
        "sign_VP", len(per), w.shape[1], 100 * per.mean(), 100 * weightmean(w, by, per)
    )
    table("crema/primary", rows)
    save(D3 / key / "primary_draws.npz", **draws)
    for row in rows:
        print(row)


if __name__ == "__main__":
    primary()
