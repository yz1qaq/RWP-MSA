"""Rebuild matched classification, paired gains and selective probes from frozen arrays.
Only source labels and numeric scores are read here. No neural runtime required.
"""

from lib5 import *

MODES = ["external", "compact", "parallel", "dedicated"]


def prefix5(d, p):
    return {p + k: v for k, v in d.items()}


def ms(v):
    x = np.asarray(v, float)
    return float(x.mean()), float(x.std(ddof=1) if len(x) > 1 else 0)


def analysis(key):
    z = data5(key, "test")
    y, g, ok = z["y"], z["group"], z["movable"]
    n = len(y)
    by, W = draw5(g, key + "/test")
    gy, W2 = draw5(g[ok], key + "/response")
    summ = []
    pairs = []
    perf = {}
    class_raw = []
    seeds = []
    timing = []
    errs = []
    eavg = []
    basis = []

    def add_pred(name, logits):
        assert name not in perf
        assert len(logits) in (1, 3)
        M = []
        B = []
        for i, lo in enumerate(logits):
            assert lo.shape == (n, 3) and np.isfinite(lo).all()
            mm, bb, c = per_metrics(by, W, y, pred(lo))
            M.append(mm)
            B.append(bb)
            class_raw.append(
                dict(
                    dataset=key,
                    model=name,
                    seed=SEEDS[i] if len(logits) > 1 else "",
                    **quick(y, lo)
                )
            )
        S = dict(dataset=key, model=name, seeds=len(logits), n=n, sources=len(set(g)))
        perf[name] = {}
        for metric in ["f1", "acc", "U_rec", "U_f1", "N_f1", "P_f1"]:
            mu, sd = ms([row[metric] for row in M])
            val = np.mean([row[metric] for row in B], axis=0)
            S.update(bounds(metric, mu, val))
            S[metric + "_sd"] = sd
            perf[name][metric] = (mu, val)
        summ.append(S)

    def paired(a, b):
        row = dict(dataset=key, first=a, second=b)
        for metric in ["f1", "acc", "U_rec"]:
            x, X = perf[a][metric]
            v, V = perf[b][metric]
            row.update(bounds(metric, x - v, X - V))
        pairs.append(row)

    def restore(name, levels, canmatch=True):
        # Each seed uses the same source bootstrap draws and the same block replacements.
        allE = []
        allR = []
        allGap = []
        allGapB = []
        allF = []
        allA = []
        allN = []
        for seed, (d, f, t) in levels.items():
            b0 = dresp(f)
            base = np.mean(b0[:, ok] ** 2, axis=0)
            assert (base.mean(0) > 0).all()
            target = (
                {k: f[0] - (t["full"][0] - t[k][0]) for k in AX} if canmatch else None
            )
            orig = diagnostic(d, y, ok, f, target)
            E = []
            R = []
            matches = []
            selF = []
            selA = []
            nos = []
            for j, k in enumerate(AX):
                pr = d[k][0]
                after = dresp(d[k])
                res = after - b0
                res[..., j] = after[..., j]
                post = np.mean(res[:, ok] ** 2, axis=0)
                dd = 100 * np.sqrt(post.mean(0) / base.mean(0))
                assert abs(orig[k]["E"] - dd.max()) < 1.0e-8
                fracB = 100 * np.sqrt(
                    (W2 @ grouptotal(gy, post)) / (W2 @ grouptotal(gy, base))
                )
                c = quick(y, pr)
                row = dict(
                    dataset=key,
                    model=name,
                    seed=seed,
                    **orig[k],
                    changes=int((pred(pr) != pred(f[0])).sum()),
                    post_f1=c["f1"],
                    post_acc=c["acc"]
                )
                row.update(bounds("E", dd.max(), fracB.max(1)))
                if canmatch:
                    miss = pred(pr) != pred(target[k])
                    matches.append(miss)
                    row["vs_term_parent"] = int((pred(pr) != pred(t[k][0])).sum())
                    row["pre_mismatch"] = int((pred(f[0]) != pred(t["full"][0])).sum())
                    gold = quick(y, target[k])
                    row.update(ideal_f1=gold["f1"], ideal_acc=gold["acc"])
                more = dict(dataset=key, model=name, seed=seed, action=k)
                for r, act in enumerate(AX):
                    more[act + "_pre_rms"] = np.sqrt(base[:, r].mean())
                    more[act + "_res_rms"] = np.sqrt(post[:, r].mean())
                basis.append(more)
                errs.append(row)
                E.append(dd)
                R.append(fracB)
                selF.append(c["f1"])
                selA.append(c["acc"])
                nos.append(row["changes"])
            if canmatch:
                allGap.append(100 * np.mean(matches, axis=1))
                allGapB.append(
                    100
                    * (W @ grouptotal(by, np.stack(matches, axis=1)))
                    / (W @ np.bincount(by))[:, None]
                )
            allE.append(E)
            allR.append(R)
            allF.append(selF)
            allA.append(selA)
            allN.append(nos)
        # Report mean per-seed maximum at each action, then the maximum across actions.
        allE = np.array(allE)
        allR = np.array(allR)
        aE = allE.max(-1).mean(0)
        aR = allR.max(-1).mean(0)
        for j, k in enumerate(AX + ["all"]):
            r = dict(
                dataset=key,
                model=name,
                seeds=len(levels),
                action=k,
                n=n,
                movable=ok.sum(),
            )
            if k == "all":
                r.update(
                    bounds("E", aE.max(), aR.max(0)),
                    **dict(
                        post_f1=np.mean(allF),
                        post_acc=np.mean(allA),
                        changes=np.mean(allN),
                    )
                )
                if canmatch:
                    r.update(
                        bounds("gap", np.mean(allGap), np.mean(allGapB, axis=(0, 2)))
                    )
            else:
                r.update(
                    bounds("E", aE[j], aR[j]),
                    **dict(zip(AX, allE[:, j, :].mean(0))),
                    post_f1=np.array(allF)[:, j].mean(),
                    post_acc=np.array(allA)[:, j].mean(),
                    changes=np.array(allN)[:, j].mean()
                )
                if canmatch:
                    r.update(
                        bounds("gap", np.mean(allGap, 0)[j], np.mean(allGapB, 0)[:, j])
                    )
            eavg.append(r)
        print(
            key,
            name,
            "E",
            round(aE.max(), 6),
            "gap",
            (round(float(np.mean(allGap)), 6) if canmatch else "n/a"),
        )

    programs = {k: load(OUT / "program" / key / (k + ".npz")) for k in MODES}
    for k, d in programs.items():
        add_pred(k, [d["full"][0]])
        add_pred(k + "_off", [d["text"]])
        paired(k, k + "_off")
        restore(k, {"": (d, d["full"], programs["external"])})
        if k != "external":
            paired(k, "external")
    for parent, suffix in [("dedicated", ""), ("external", "ext_")]:
        for concept in ("score", "label"):
            v = load(OUT / "erasure" / key / (suffix + concept + ".npz"))
            restore(
                parent + "_" + concept,
                {"": (v, programs[parent]["full"], programs["external"])},
            )
    for mode in NEURALS:
        levels = {}
        raw = []
        text = []
        for s in SEEDS:
            folder = OUT / "neural" / key / mode / str(s)
            tx = read(folder / "complete.json")
            tr = read(PATCH / "neural" / key / mode / str(s) / "locked.json")
            assert tx["output"] == sha(folder / "scores.npz")
            dr = load(folder / "scores.npz")
            for k in ["idx", "group", "y", "movable"]:
                assert np.array_equal(dr[k], z[k])
            assert tx["f1"] == quick(y, dr["raw"])["f1"]
            assert tr["best_epoch"] == 1 + np.argmax(
                [f["f1"] for f in tr["fit_traces"]]
            )
            row = {k: v for k, v in tr.items() if k != "fit_traces"}
            row.update(
                test_f1=tx["f1"],
                test_acc=tx["acc"],
                duration_all_s=tr["fit_selection_s"] + tr["serialization_s"],
                forward_changes=sum(
                    int(v) for k, v in tx["audit"].items() if k.endswith("labels")
                ),
                output=tx["output"],
            )
            seeds.append(row)
            raw.append(dr["raw"])
            text.append(dr["text"])
            if mode == "mag":
                q = {k: dr["without_" + k[0]] for k in AX}
                levels[s] = (q, dr["full"], None)
            if mode in ("lora", "late"):
                levels[s] = (dr, dr["full"], dr)
        add_pred(mode, raw)
        if levels:
            add_pred(mode + "_off", text)
            paired(mode, mode + "_off")
            restore(mode, levels, mode != "mag")
        for ref in ("dedicated", "external"):
            paired(mode, ref)
        rows = [p for p in seeds if p["method"] == mode]
        agg = dict(
            dataset=key,
            method=mode,
            train=len(data5(key, "train")["idx"]),
            runs=len(rows),
        )
        for k in [
            "params",
            "total_params",
            "steps",
            "fit_s",
            "validation_s",
            "serialization_s",
            "duration_all_s",
            "fit_selection_s",
            "peak_MiB",
            "checkpoint_B",
            "tensor_B",
        ]:

            def boundsN(v):
                a = np.asarray(v)
                return {k: np.median(a), k + "_min": a.min(), k + "_max": a.max()}

            agg.update(boundsN([p[k] for p in rows]))
        timing.append(agg)
    for a, b in [
        ("lora", "lora_text"),
        ("late", "ft_text"),
        ("mag", "ft_text"),
        ("mag", "late"),
        ("late", "lora"),
        ("late", "dedicated_off"),
        ("lora_text", "dedicated_off"),
        ("ft_text", "dedicated_off"),
    ]:
        paired(a, b)
    for nm, rr in [
        ("decisions", summ),
        ("pred_seeds", class_raw),
        ("differences", pairs),
        ("withdrawal_seeds", errs),
        ("withdrawal", eavg),
        ("neural_seeds", seeds),
        ("neural_costs", timing),
        ("response_rms", basis),
    ]:
        tab5(key + "/" + nm, rr)
    save(
        OUT / "bootstrap" / key / "paired.npz",
        **{k + "_" + m: v[1] for k, u in perf.items() for m, v in u.items()}
    )
    print("verified", key)


if __name__ == "__main__":
    for key in sys.argv[1:] or DATASETS:
        analysis(key)
