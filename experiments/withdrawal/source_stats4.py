"""Out-of-fold estimation, without fitting any model to pooled outputs."""

from lib4 import *
from decision4 import outcome


def concat(sets):
    return {k: np.concatenate([s[k] for s in sets]) for k in sets[0]}


def relative(A):
    # ordered nonnegative denominator, numerator x source x observation
    err = 100 * np.sqrt(np.maximum(0, A[..., 1]) / A[..., 0])
    return err, err.max(-1)


def summarystats(z):
    n = len(z["y"])
    baseline = stats(conf(z["y"], z["text"]))
    state = stats(conf(z["y"], z["pred"]))
    v = dict(
        text_f1=baseline["f1"],
        text_acc=baseline["acc"],
        f1=state["f1"],
        acc=state["acc"],
        gain_f1=state["f1"] - baseline["f1"],
        gain_acc=state["acc"] - baseline["acc"],
    )
    for i, u in enumerate(AX):
        r = z["sums"][z["ok"], i].sum(0)
        er, E = relative(r)
        v.update(
            {
                u + "_E": E,
                u + "_mismatch": 100 * z["bad"][:, i].mean(),
                u + "_after": 100 * z["post"][:, i].mean(),
            }
        )
        for j, b in enumerate(AX):
            v[u + "_" + b] = er[j]
    v["mismatch"] = 100 * z["bad"].mean()
    v["max_E"] = max(v[u + "_E"] for u in AX)
    v["text_full_flip"] = 100 * (z["text"] != z["pred"]).mean()
    return v


def calc(z, by, w):
    s = summarystats(z)
    g = len(w[0])
    y = z["y"]
    full, df, cf = per_metrics(by, w, y, z["pred"])
    text, dt, ct = per_metrics(by, w, y, z["text"])
    simu = dict(
        text_f1=dt["f1"],
        text_acc=dt["acc"],
        f1=df["f1"],
        acc=df["acc"],
        gain_f1=df["f1"] - dt["f1"],
        gain_acc=df["acc"] - dt["acc"],
    )
    groups = grouptotal(
        by, (z["sums"] * z["ok"][:, None, None, None]).reshape(len(y), -1)
    )
    q = (w @ groups).reshape(len(w), 4, 4, 2)
    comp, err = relative(q)
    bad = 100 * average(z["bad"], w, by)
    post = 100 * average(z["post"], w, by)
    for j, u in enumerate(AX):
        simu[u + "_E"] = err[:, j]
        simu[u + "_mismatch"] = bad[:, j]
        simu[u + "_after"] = post[:, j]
        for k, b in enumerate(AX):
            simu[u + "_" + b] = comp[:, j, k]
    simu["mismatch"] = bad.mean(1)
    simu["max_E"] = err.max(-1)
    simu["text_full_flip"] = 100 * average(z["pred"] != z["text"], w, by)
    assert set(s) == set(simu)
    return s, simu


def foldout(root, model, f):
    folder = root / str(f)
    z = load(folder / "meta.npz")
    valid = z["movable"]
    ext = load(folder / "external.npz")
    name, pre = {
        "whole_compact": ("compact", "whole_"),
        "selected_compact": ("compact", "sel_"),
    }.get(model, (model, "sel_" if model.startswith("mix") else ""))
    d = ext if name == "external" else units(load(folder / (name + ".npz")), name)
    p = d["full"][0]
    primary = dresp(d["full"])
    bad = []
    post = []
    sums = []
    for i, u in enumerate(AX):
        out = d[pre + u]
        a = dresp(out)
        delta = a - primary
        delta[:, :, i] = a[:, :, i]
        sums.append(
            np.stack([(primary * primary).mean(0), (delta * delta).mean(0)], -1)
        )
        r = outcome(p, out[0], ext, u)
        bad.append(r["mismatch"])
        post.append(r["post"])
    return dict(
        y=z["y"],
        idx=z["idx"],
        group=z["group"],
        ok=valid,
        fold=np.full(len(p), f),
        text=pred(d["text"]),
        pred=pred(p),
        sums=np.stack(sums, axis=1),
        bad=np.stack(bad, axis=1),
        post=np.stack(post, axis=1),
    )


def signs(root, f):
    path = root / str(f)
    z = load(path / "meta.npz")
    d = units(load(path / "dedicated.npz"), "dedicated")
    out = dict(y=z["y"], group=z["group"], idx=z["idx"], text=z["humanT"])
    for m, other in [("A", "V"), ("V", "A")]:
        u = load(path / ("perm_" + m + ".npz"))
        out[m] = z["human" + m]
        out[m + "_direct"] = (d["full"][0] - d[m + "P"][0]) @ BASIS[:, 0]
        out[m + "_shap"] = (
            0.5 * (d["full"][0] + d[m] - d[other] - d["text"]) @ BASIS[:, 0]
        )
        for tag in ("direct", "shap"):
            out[m + "_" + tag + "_perm"] = u[tag].T
    return out


def cues(task, root):
    records = []
    perms = {}
    zd = [signs(root, f) for f in range(5)]
    for fold, d in list(enumerate(zd)) + [("all", concat(zd))]:
        group = d["group"]
        if fold == "all":
            by, w = boot4(group, "cv/" + task)
        for m in ("A", "V"):
            truth = d[m]
            known = (np.abs(truth) <= 1.0001) & (truth != 0)
            for scope, ok in [
                ("nonneutral", known),
                ("opposite", known & (truth * d["text"] < 0)),
            ]:
                y = np.sign(truth[ok])
                if not len(y):
                    continue
                for typ in ("direct", "shap"):
                    v = d[m + "_" + typ]
                    comparison = np.sign(v[ok]) == y
                    perm = np.sign(d[m + "_" + typ + "_perm"][ok]) == y[:, None]
                    dist = 100 * perm.mean(0)
                    obs = 100.0 * comparison.mean()
                    pre = dict(
                        task=task,
                        fold=fold,
                        cue=m,
                        effect=typ,
                        scope=scope,
                        n=len(y),
                        ng=len(np.unique(group[ok])),
                        correct=int(comparison.sum()),
                        nonpositive=int((y < 0).sum()),
                        obs=obs,
                        perm=dist.mean(),
                        gain=obs - dist.mean(),
                        p=(1 + np.sum(dist >= obs - 1e-12)) / 500,
                    )
                    if fold == "all":
                        who = by[ok]
                        sz = np.bincount(who, minlength=w.shape[1])
                        val = grouptotal(
                            who, np.column_stack([comparison, perm.mean(1)]), w.shape[1]
                        )
                        div = (w @ sz)[:, None]
                        draw = 100 * w @ val
                        draw = np.divide(
                            draw, div, out=np.full_like(draw, np.nan), where=div > 0
                        )
                        pre.update(interval("obs", draw[:, 0]))
                        pre.update(interval("gain", draw[:, 0] - draw[:, 1]))
                        perms["_".join((m, typ, scope))] = dist
                    records.append(pre)
    csv4(task + "/cv_cues", records)
    save(root / "cue_nulls.npz", **perms)


def describe(task):
    root = out4 / "cv" / task
    models = [
        "external",
        "compact",
        "whole_compact",
        "selected_compact",
        "dedicated",
    ] + ["mix" + str(i) for i in range(10)]
    rows = []
    pool = []
    splits = []
    membership = []
    samples = {}
    draws = {}
    info = {}
    gids = set()
    assigned = set()
    for f in range(5):
        tr = patches / "cv" / task / str(f)
        manifest = read(tr / "locked.json")
        te = root / str(f)
        audit = read(te / "complete.json")
        assert audit["lock"] == sha(tr / "locked.json")
        x = load(te / "meta.npz")
        t = load(tr / "train_idx.npz")
        assert len(set(x["group"]) & set(t["group"])) == 0
        assert not gids & set(x["group"]) and not assigned & set(x["idx"])
        gids.update(x["group"])
        assigned.update(x["idx"])
        for g in np.unique(x["group"]):
            membership.append(
                dict(
                    task=task,
                    group=int(g),
                    test_fold=f,
                    n=int(sum(x["group"] == g)),
                    movable=int(np.sum(x["movable"] & (x["group"] == g))),
                )
            )
        for layout in ["compact", "dedicated"] + ["mix" + str(j) for j in range(10)]:
            mom = load(tr / layout / "moments.npz")
            assert np.isin(mom["probe_idx"], t["idx"]).all()
            if layout == "compact":
                probe = mom["probe_idx"]
                penalty = mom["ridge"]
            assert np.array_equal(mom["probe_idx"], probe) and mom["ridge"] == penalty
            if layout != "dedicated":
                scores = load(tr / layout / "training.npz")
                assert np.array_equal(
                    scores["selected"], scores["pairs"][scores["candidate_E"].argmin(0)]
                )
        splits.append(
            dict(
                task=task,
                fold=f,
                ntrain=len(t["idx"]),
                ntest=len(x["idx"]),
                ngtrain=len(set(t["group"])),
                ngtest=len(set(x["group"])),
                overlap=0,
                movable=int(sum(x["movable"])),
                selected_from=manifest["n_selection"],
                calibrated_on=manifest["n_calibration"],
                r2_max_difference=max(manifest["refit_max_diff"].values(), default=""),
                forward_checks=sum(d["n"] for d in audit["native"]),
                forward_changes=sum(d["different"] for d in audit["native"]),
                max_logit_delta=audit["max_raw_diff"],
                lock=sha(tr / "locked.json"),
            )
        )
    csv4(task + "/cv_sources", membership)
    csv4(task + "/cv_splits", splits)
    for model in models:
        parts = [foldout(root, model, f) for f in range(5)]
        for f, z in enumerate(parts):
            rows.append(
                dict(
                    task=task,
                    model=model,
                    fold=f,
                    n=len(z["y"]),
                    movable=int(z["ok"].sum()),
                    ng=len(set(z["group"])),
                    **summarystats(z)
                )
            )
        data = concat(parts)
        assert len(data["y"]) == len(assigned) and len(set(data["idx"])) == len(
            assigned
        )
        if model == "external":
            by, w = boot4(data["group"], "cv/" + task)
            info = dict(
                n=len(by),
                ng=w.shape[1],
                movable=int(data["ok"].sum()),
                movable_ng=len(set(data["group"][data["ok"]])),
            )
            save(
                root / "source_draws.npz",
                source=np.unique(data["group"]),
                weights=w.astype("i2"),
            )
        else:
            assert np.array_equal(by, factor(data["group"]))
        save(root / (model + "_pred.npz"), **data)
        s, dist = calc(data, by, w)
        samples[model] = s
        draws[model] = dist
        print(task, model, s["f1"], s["acc"], s["VP_E"], s["VP_mismatch"], flush=True)
    for f in range(5):
        sub = [x for x in rows if x["fold"] == f and x["model"].startswith("mix")]
        assert len(sub) == 10
        rows.append(
            dict(
                task=task,
                model="mixed_median",
                fold=f,
                n=sub[0]["n"],
                movable=sub[0]["movable"],
                ng=sub[0]["ng"],
                **{k: np.median([r[k] for r in sub]) for k in s}
            )
        )
    csv4(task + "/cv_folds", rows)
    for data in [samples, draws]:
        data["mixed_median"] = {
            k: np.median(np.array([data["mix" + str(i)][k] for i in range(10)]), axis=0)
            for k in s
        }
    for name in models + ["mixed_median"]:
        pool.append(
            dict(
                task=task,
                model=name,
                **info,
                **cirow("", samples[name], draws[name], s)
            )
        )
        save(root / (name + "_draws.npz"), **draws[name])
    csv4(task + "/cv_summary", pool)
    pairs = []
    for name in (
        "external",
        "compact",
        "whole_compact",
        "selected_compact",
        "mixed_median",
    ):
        for k in ["f1", "acc", "gain_f1", "gain_acc", "mismatch", "max_E"] + [
            a + post for a in AX for post in ("_E", "_mismatch")
        ]:
            gap = draws[name][k] - draws["dedicated"][k]
            pairs.append(
                dict(
                    task=task,
                    left=name,
                    right="dedicated",
                    metric=k,
                    **bounds("delta", samples[name][k] - samples["dedicated"][k], gap)
                )
            )
    csv4(task + "/cv_pairs", pairs)
    if task.startswith("sims2"):
        cues(task, root)
    print(task, "validated source groups and statistics", info, flush=True)


if __name__ == "__main__":
    for task in sys.argv[1:]:
        describe(task)
