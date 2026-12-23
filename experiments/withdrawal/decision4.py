"""Contrast-level arithmetic, transitions and paired margin strata. CPU, no target fitting."""

from lib4 import *


def outcome(s, q, reference, action):
    ext = predictions(reference, "full")
    deleted = predictions(reference, action)
    ideal = oracle(s, reference, action)
    delta = q - ideal
    err = delta @ BASIS
    centered3 = ctr(delta)
    r = delta.max(1) - delta.min(1)
    sort = np.sort(ideal, axis=-1)
    gap = sort[:, 2] - sort[:, 1]
    ai = pred(q)
    ie = pred(ideal)
    mismatch = ai != ie
    before = pred(s) != pred(ext)
    post = ai != pred(deleted)
    assert not (mismatch & (gap > r + 1e-11)).any()
    assert np.max(abs(centered3 - err @ BASIS.T)) < 1e-10
    return dict(
        ideal=ideal,
        gap=gap,
        err=err,
        before=before,
        post=post,
        mismatch=mismatch,
        actual=ai,
        ref=ie,
        span=r,
        new=post & ~before,
        resolved=~post & before,
        centered=centered3,
    )


def strata(margin):
    masks = np.digitize(margin, [0.05, 0.20, 0.50], right=False)
    q = np.zeros(len(margin), bool)
    q[np.argsort(margin, kind="stable")[: len(q) // 4]] = True
    return {
        "all": np.ones(len(q), bool),
        **{"gap" + str(j): masks == j for j in range(4)},
        "q1": q,
        "q2_4": ~q,
    }


def compute_metrics(y, src, z, u, info, by, w, base):
    e = z["err"]
    d = z["mismatch"]
    post = z["post"]
    old = z["before"]
    masks = strata(z["gap"])
    mc = np.stack(list(masks.values()), axis=1)
    v = np.column_stack(
        [
            mc,
            mc * d[:, None],
            old,
            post,
            z["new"],
            z["resolved"],
            1.0 - old,
            z["span"],
            np.abs(e),
            np.abs(z["centered"]).mean(1),
        ]
    )
    sw = w @ grouptotal(by, v)
    size = sw[:, 0]
    nm = mc.shape[1]
    rates = np.divide(
        100 * sw[:, nm : 2 * nm],
        sw[:, :nm],
        out=np.full_like(sw[:, :nm], np.nan),
        where=sw[:, :nm] > 0,
    )
    tail = sw[:, 2 * nm :]
    bracket = tail / size[:, None]
    row = dict(
        **info,
        n=len(old),
        ng=int(w.shape[1]),
        before=int(old.sum()),
        same_before_n=int((~old).sum()),
        after=int(post.sum()),
        resolved=int(z["resolved"].sum()),
        new=int(z["new"].sum()),
        ideal_errors=int(d.sum())
    )
    assert row["after"] == row["before"] + row["new"] - row["resolved"]
    row.update(bounds("pre_pct", 100 * old.mean(), 100 * bracket[:, 0]))
    row.update(bounds("post_pct", 100 * post.mean(), 100 * bracket[:, 1]))
    row.update(
        bounds(
            "new_pct",
            100 * z["new"].sum() / row["same_before_n"],
            100 * tail[:, 2] / tail[:, 4],
        )
    )
    row.update(bounds("ideal_pct", 100 * d.mean(), rates[:, 0]))
    row.update(
        bounds(
            "post_minus_ideal",
            100 * (post.mean() - d.mean()),
            100 * bracket[:, 1] - rates[:, 0],
        )
    )
    row.update(bounds("mean_span", z["span"].mean(), bracket[:, 5]))
    row.update(bounds("centered_mae", abs(z["centered"]).mean(), bracket[:, 8]))
    row.update(
        avg_gap=z["gap"].mean(),
        max_span=z["span"].max(),
        certified=int((z["gap"] > z["span"] + 1e-11).sum()),
        ties=int((z["gap"] == 0).sum()),
    )
    for j, name in enumerate(["P", "N"]):
        row.update(bounds("mae_" + name, abs(e[:, j]).mean(), bracket[:, 6 + j]))
        row["rms_" + name] = np.sqrt(np.mean(e[:, j] ** 2))
    for label, p in [("actual", z["actual"]), ("ideal", z["ref"])]:
        st = stats(conf(y, p))
        row[label + "_f1"] = st["f1"]
        row[label + "_acc"] = st["acc"]
    assert (
        int(base["post_label_gap"]) == row["after"]
        and int(base["same_before_n"]) == row["same_before_n"]
    )
    assert (
        int(base["new_gap"]) == row["new"] and int(base["fixed_gap"]) == row["resolved"]
    )
    assert (
        abs(row["actual_f1"] - float(base["f1"])) < 1e-9
        and abs(row["actual_acc"] - float(base["acc"])) < 1e-9
    )
    k = AX.index(u) % 2
    for field, j in [("target", k), ("other", 1 - k)]:
        assert (
            abs(abs(e[:, j]).mean() - float(base["change_" + field + "_mean"]))
            < 1.0e-10
        )
        assert (
            abs(
                np.sqrt(np.mean(e[:, j] ** 2)) - float(base["change_" + field + "_rms"])
            )
            < 1e-10
        )
    bars = []
    for j, (name, keep) in enumerate(masks.items()):
        n = int(keep.sum())
        bars.append(
            dict(
                **info,
                stratum=name,
                n=n,
                ng=len(set(src[keep])),
                errors=int(d[keep].sum()),
                min_gap=float(z["gap"][keep].min()) if n else "",
                max_gap=float(z["gap"][keep].max()) if n else "",
                **bounds(
                    "mismatch",
                    float(100 * d[keep].mean()) if n else np.nan,
                    rates[:, j],
                )
            )
        )
    return row, bars, rates[:, 0]


def analyze(key):
    print("decisions", key, time.asctime(), flush=True)
    meta = load(ofile(key, "meta"))
    y = meta["y"]
    group = meta["group"]
    by, w = boot4(group, "decision/" + key)
    archive = read(D3 / key / "matched.json")["variants"]
    fixed = {(r["state"], r["action"]): r for r in readtab(key + "/fixed")}
    es = {(r["state"], r["action"]): r for r in readtab(key + "/responses")}
    rawdir = out4 / "decisions" / key
    save(
        rawdir / "index.npz", idx=meta["idx"], group=group, source_counts=w.astype("i2")
    )
    refs = {
        b: load(ofile(key, "external_bias" if b else "external")) for b in [True, False]
    }
    rows = []
    bars = []
    agg = []
    pair = []
    outs = {}
    for name, rec in archive.items():
        ext = refs[rec["offset"]]
        d = units(load(ofile(key, name)), name)
        full = d["full"][0]
        traces = {}
        for u in AX:
            z = outcome(full, d[u][0], ext, u)
            info = dict(model=key, state=name, action=u)
            row, bins, draws = compute_metrics(
                y, group, z, u, info, by, w, fixed[name, u]
            )
            row["E"] = float(es[name, u]["E"])
            row["n_movable"] = int(es[name, u]["n"])
            rows.append(row)
            bars += bins
            outs[name, u] = row["ideal_pct"], draws
            if name.startswith("external"):
                assert not z["mismatch"].any()
            traces[u] = z
        save(
            rawdir / (name + ".npz"),
            **{u + "_" + k: v for u, x in traces.items() for k, v in x.items()}
        )
        indicators = np.stack([x["mismatch"] for x in traces.values()], 1)
        bins = np.stack([strata(x["gap"])["q1"] for x in traces.values()], 1)
        for s, mask in [("all", np.ones_like(bins)), ("q1", bins), ("q2_4", ~bins)]:
            n = mask.sum()
            bad = (mask & indicators).sum()
            sums = grouptotal(
                by, np.column_stack([mask.sum(1), (mask & indicators).sum(1)])
            )
            bb = w @ sums
            agg.append(
                dict(
                    model=key,
                    state=name,
                    stratum=s,
                    clips=len(y),
                    ng=w.shape[1],
                    n=n,
                    errors=bad,
                    **bounds("mismatch", 100 * bad / n, 100 * bb[:, 1] / bb[:, 0])
                )
            )
    for a, b in [
        ("compact_ridge", "dedicated_ridge"),
        ("parallel_ridge", "dedicated_ridge"),
        ("dedicated_initial", "dedicated_ridge"),
        ("no_bias_ridge", "compact_ridge"),
        ("whole_ridge", "dedicated_ridge"),
    ]:
        for u in AX:
            p, q = outs[a, u]
            r, t = outs[b, u]
            pair.append(
                dict(
                    model=key,
                    left=a,
                    right=b,
                    action=u,
                    **bounds("mismatch_difference", p - r, q - t)
                )
            )
    for name, contents in [
        ("decisions", rows),
        ("margins", bars),
        ("actions_pooled", agg),
        ("decision_pairs", pair),
    ]:
        csv4(key + "/" + name, contents)
    print(
        key,
        len(rows),
        "checks passed on transitions, magnitude, targets and classifications",
        time.asctime(),
        flush=True,
    )


if __name__ == "__main__":
    for key in sys.argv[1:] or allkeys:
        analyze(key)
