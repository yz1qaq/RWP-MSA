"""Score-blind quality alert. Its only per-input argument is the pooled visual feature vector."""

from lib4 import *


def fit(visual):
    center = visual.mean(0, dtype=np.float64)
    threshold = np.percentile(np.linalg.norm(visual - center, axis=1), 95)
    return center, threshold


def call(visual, center, threshold):
    return np.linalg.norm(visual - center, axis=-1) > threshold


def run(key):
    z = load(K3 / "crema.npz") if key == "crema" else readcache(key)
    train = z["split"] == "train"
    if "complete" in z:
        train &= z["complete"]
    tr = z["v"][train]
    center, cut = fit(tr)
    meta = load(ofile(key, "meta"))
    p = D3 / key / "damage"
    clean = load(p / "condition_clean.npz")["new_v"]
    assert np.array_equal(clean, z["v"][meta["idx"]])
    assert len(tr) == int(read(D3 / key / "matched.json")["train"])
    y, g = meta["y"], meta["group"]
    by, w = boot4(g, "alerts/" + key)
    out = []
    counts = []
    pairs = []
    oldr = {
        (r["state"], r["damage"], r["policy"], r["action"]): r
        for r in readtab(key + "/fault")
        if r["scope"] == "all"
    }
    flags = {}
    allpred = {}
    for cond in ["clean", "sd1", "sd2", "sd4", "swap"]:
        d = load(p / ("condition_" + cond + ".npz"))
        scores = d["new_v"]
        flag = call(scores, center, cut)
        possible = d["broken"]
        for method, keep in [
            ("known", possible),
            ("alert", d["alert"]),
            ("norm", flag),
        ]:
            flags[cond + "__" + method] = keep
            H = int(np.sum(keep & possible))
            FP = int(np.sum(keep & ~possible))
            counts.append(
                dict(
                    model=key,
                    condition=cond,
                    trigger=method,
                    n=len(y),
                    ntrain=len(tr),
                    positive=int(possible.sum()),
                    hits=H,
                    fp=FP,
                    sensitivity=(100 * H / possible.sum() if possible.any() else ""),
                    fpr=100 * FP / (~possible).sum(),
                    threshold=(
                        cut
                        if method == "norm"
                        else float(d["train_threshold"]) if method == "alert" else ""
                    ),
                    dimensions=len(center),
                )
            )
            decisions = {}
            for name in [
                "dedicated_ridge",
                "compact_ridge",
                "parallel_ridge",
                "external",
            ]:
                a = load(p / (name + "_" + cond + ".npz"))
                pre = pred(a["full"])
                good = pre == y
                for op, col in [("keep", "full"), ("VP", "VP"), ("removeV", "A")]:
                    post = np.where(keep, pred(a[col]), pre)
                    decisions[name, op] = post
                    allpred["__".join((cond, method, name, op))] = post
                    gain = (post == y).astype(int) - good
                    correct = int(np.sum(gain > 0))
                    loss = int(np.sum(gain < 0))
                    assert not gain[~keep].any()
                    if method != "norm":
                        r = oldr[name, cond, method, op]
                        assert correct == int(r["corrected"]) and loss == int(
                            r["spoiled"]
                        )
                    q = stats(conf(y, post))
                    dist = 100 * average(gain, w, by)
                    out.append(
                        dict(
                            model=key,
                            condition=cond,
                            trigger=method,
                            layout=name,
                            method=op,
                            n=len(y),
                            alerts=int(keep.sum()),
                            fix=correct,
                            new_errors=loss,
                            net=correct - loss,
                            flips=(pre != post).sum(),
                            damage_fixes=int(((gain > 0) & possible).sum()),
                            clean_new=int(((gain < 0) & ~possible).sum()),
                            macro_f1=q["f1"],
                            accuracy=q["acc"],
                            **bounds("change", 100 * gain.mean(), dist)
                        )
                    )
            for name, op in [
                ("dedicated_ridge", "removeV"),
                ("compact_ridge", "VP"),
                ("external", "VP"),
            ]:
                left = decisions["dedicated_ridge", "VP"]
                right = decisions[name, op]
                effect = (left == y).astype(float) - (right == y)
                pairs.append(
                    dict(
                        model=key,
                        condition=cond,
                        trigger=method,
                        left="dedicated_VP",
                        right=name + "_" + op,
                        n=len(y),
                        **bounds(
                            "acc_difference",
                            100 * effect.mean(),
                            100 * average(effect, w, by),
                        )
                    )
                )
    for name, r in [
        ("visible_actions", out),
        ("visible_flags", counts),
        ("visible_pairs", pairs),
    ]:
        csv4(key + "/" + name, r)
    save(
        out4 / "alerts" / (key + ".npz"),
        center=center,
        threshold=cut,
        **flags,
        **allpred
    )
    print(
        key,
        "train",
        len(tr),
        "tests",
        len(y),
        "clean and damaged arms",
        len(out),
        "R3 matched",
        len(out) * 2 // 3,
        flush=True,
    )


if __name__ == "__main__":
    for k in sys.argv[1:] or ["sims2", "meld", "crema"]:
        run(k)
