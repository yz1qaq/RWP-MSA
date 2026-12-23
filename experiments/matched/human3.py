"""Paired sign, rank and stratified comparisons. Observation is always a clip."""

from stats3 import *
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def effects(d, m, kind):
    full = d["full"][0]
    if kind == "direct":
        return np.column_stack(
            [((full - d[m + k][0]) @ BASIS)[:, i] for i, k in enumerate("PN")]
        )
    other = "V" if m == "A" else "A"
    return 0.5 * ((full - d[other]) + (d[m] - d["text"])) @ BASIS


def arrays(key):
    names = {
        "external": "external",
        "direct_initial": "dedicated_initial",
        "shap_initial": "dedicated_initial",
    }
    if key == "sims2_new5":
        z = load(D / "address" / "sims23_new5_test" / "fused.npz")
        z["movable"] = np.ones(len(z["y"]), bool)
        scores = {}
        for name in names:
            sys = "E" if name == "external" else "I"
            k = 1 if sys == "E" else 4
            d = {m: z[sys + m].astype(float) / k for m in ["T", "A", "V", "AV"]}
            d.update(text=d["T"], full=d["AV"][None])
            if sys == "I":
                for i, u in enumerate(AX):
                    d[u] = (
                        z["restore_" + u[0].lower() + str(i % 2)][None].astype(float)
                        / 4
                    )
            scores[name] = {
                m: effects(d, m, "shap" if name != "direct_initial" else "direct")
                for m in "AV"
            }
        return z, scores
    z = load(ofile(key, "meta"))
    names.update(
        direct_ridge="dedicated_ridge",
        shap_ridge="dedicated_ridge",
        compact_ridge="compact_ridge",
        parallel_ridge="parallel_ridge",
    )
    scores = {}
    for name, f in names.items():
        d = units(load(ofile(key, f)), f)
        scores[name] = {
            m: effects(d, m, "shap" if name.startswith("shap") else "direct")
            for m in "AV"
        }
    return z, scores


def weighted_auc(y, x, by, w):
    a = x[y]
    b = x[~y]
    pair_count = (w @ np.bincount(by[y], minlength=w.shape[1])) * (
        w @ np.bincount(by[~y], minlength=w.shape[1])
    )
    M = np.zeros((w.shape[1], w.shape[1]))
    for j in np.unique(by[~y]):
        t = np.sort(b[by[~y] == j])
        z = 0.5 * (np.searchsorted(t, a, "left") + np.searchsorted(t, a, "right"))
        M[:, j] = np.bincount(by[y], weights=z, minlength=w.shape[1])
    obs = M.sum() / len(a) / len(b)
    assert abs(obs - roc_auc_score(y, x)) < 1e-11
    trials = np.sum((w @ M) * w, axis=1)
    return obs, np.divide(
        trials, pair_count, out=np.full(len(w), np.nan), where=pair_count > 0
    )


def perm_aucs(y, X):
    ranks = rankdata(X, axis=1, method="average")
    m = y.sum()
    return (ranks[:, y].sum(1) - m * (m + 1) / 2) / m / (len(y) - m)


def cond(y, x, stratum, group, tag):
    # Restrict the pairs to the same source and context. Bootstrap sources, not pairs.
    j = np.flatnonzero(y == 1)
    k = np.flatnonzero(y == -1)
    left, right = np.where(stratum[j, None] == stratum[k][None, :])
    if not len(left):
        return None
    l = j[left]
    r = k[right]
    assert np.array_equal(group[l], group[r])
    by, w = bootstrap(group[l], tag)
    ans = {}
    for name, s in x.items():
        v = 0.5 + 0.5 * np.sign(s[l] - s[r])
        ans[name] = (
            v.mean(),
            weightmean(w, by, v),
            len(v),
            w.shape[1],
            len(np.unique(np.r_[l, r])),
            len(np.unique(stratum[l])),
        )
    return ans


def compare(key):
    z, S = arrays(key)
    group = z["group"]
    idx = z["movable"]
    N = len(group)
    vals = {}
    allrows = []
    condrows = []
    perms = []
    swaps = []
    controls = []
    have_text = "humanT" in z
    is_crema = key.startswith("crema")
    for m, m2 in [("A", "V"), ("V", "A")]:
        truth = z["human" + m]
        other = z["human" + m2]
        known = abs(truth) <= 1.0001
        known_other = abs(other) <= 1.0001
        y = np.sign(truth)
        keep = known & (y != 0)
        scopes = {"nonneutral": keep}
        if key != "sims2_new5":
            scopes["movable"] = keep & idx
        if have_text:
            scopes["opposite_text"] = keep & (truth * z["humanT"] < 0)
        if is_crema:
            scopes["unique_winner"] = keep & ~z["human" + m + "Tie"] & ~z["regTie"]
        u = known & known_other & (truth != 0) & (other != 0)
        sgn = np.sign(other)
        if np.any(u):
            by, w = bootstrap(group[u], key + "/" + m + "/negative-control-sign")
            for name in S:
                score = np.sign(S[name][m][u, 0])
                good = (score == y[u]).astype(float)
                bad = (score == sgn[u]).astype(float)
                zeta = good - bad
                swaps.append(
                    dict(
                        model=key,
                        cue=m,
                        stat="sign_pct",
                        effect=name,
                        n=int(u.sum()),
                        ng=w.shape[1],
                        same=100 * good.mean(),
                        swapped=100 * bad.mean(),
                        opposed=int((y[u] != sgn[u]).sum()),
                        **bounds(
                            "gap", 100 * zeta.mean(), 100 * weightmean(w, by, zeta)
                        )
                    )
                )
        u = known & known_other
        by, w = bootstrap(group[u], key + "/" + m + "/negative-control-neutral")
        for name in S:
            q = S[name][m][u, 1]
            a, b = weighted_auc(truth[u] == 0, q, by, w)
            c, d = weighted_auc(other[u] == 0, q, by, w)
            swaps.append(
                dict(
                    model=key,
                    cue=m,
                    stat="neutral_auc",
                    effect=name,
                    n=int(u.sum()),
                    ng=w.shape[1],
                    same=a,
                    swapped=c,
                    opposed="",
                    **bounds("gap", a - c, b - d)
                )
            )
        for scope, ok in {**scopes, "neutral_auc": known}.items():
            by, w = bootstrap(group[ok], key + "/" + m + "/" + scope)
            target = y[ok]
            neutral = scope == "neutral_auc"
            labels = target == 0
            prefix = dict(
                model=key,
                cue=m,
                scope=scope,
                n=int(ok.sum()),
                ng=w.shape[1],
                positive=int((target == 1).sum()),
                negative=int((target == -1).sum()),
                neutral=int(labels.sum()),
            )
            results = {}
            for name in S:
                X = S[name][m][ok, int(neutral)]
                if neutral:
                    obs, dist = weighted_auc(labels, X, by, w)
                    hits = ""
                    diff = ""
                else:
                    matched = (np.sign(X) == target).astype(float)
                    hits = int(matched.sum())
                    diff = int((np.sign(X) != np.sign(S["external"][m][ok, 0])).sum())
                    obs = 100 * matched.mean()
                    dist = 100 * weightmean(w, by, matched)
                    vals[m + "_" + name + "_" + scope] = matched
                results[name] = obs, dist
                base, base_dist = results["external"]
                allrows.append(
                    dict(
                        **prefix,
                        effect=name,
                        correct=hits,
                        sign_diff_vs_external=diff,
                        zero_score=int((X == 0).sum()),
                        **bounds("obs", obs, dist),
                        **bounds("gap_ext", obs - base, dist - base_dist)
                    )
                )
            for name in [
                "direct_initial",
                "direct_ridge",
                "shap_initial",
                "shap_ridge",
            ]:
                path = (
                    D3
                    / key
                    / ("dedicated_" + name.split("_")[1] + "_perm_" + m + ".npz")
                )
                if not path.is_file():
                    continue
                with np.load(path) as f:
                    assert np.array_equal(f["order"], z["shuffle"])
                    X = f["direct" if name.startswith("direct") else "shapley"][
                        :, ok, int(neutral)
                    ]
                actual, dist = results[name]
                if neutral:
                    draws = perm_aucs(labels, X)
                    lo = hi = ""
                else:
                    success = 100.0 * (np.sign(X) == target)
                    draws = success.mean(1)
                    lo, hi = ci(dist - weightmean(w, by, success.mean(0)))
                p = (1 + int(np.sum(draws >= actual - 1e-12))) / (len(draws) + 1)
                perms.append(
                    dict(
                        **prefix,
                        effect=name,
                        observed=actual,
                        perm_mean=draws.mean(),
                        gain=actual - draws.mean(),
                        gain_lo=lo,
                        gain_hi=hi,
                        permutations=len(draws),
                        p=p,
                        q025=np.percentile(draws, 2.5),
                        q975=np.percentile(draws, 97.5)
                    )
                )
                vals["perm_" + m + "_" + name + "_" + scope] = draws
        z1 = np.where(keep, y, 0)
        contexts = {"source_only": factor(group)}
        if have_text:
            contexts.update(
                source_text_y=factor(
                    (group.astype("i8") * 3 + np.sign(z["humanT"]).astype("i8") + 1) * 3
                    + z["y"]
                )
            )
        if is_crema:
            contexts.update(
                actor_script=factor(z["block"]),
                actor_script_y=factor(z["block"] * 3 + z["y"]),
            )
        for mode, g in contexts.items():
            ans = cond(
                z1,
                {name: S[name][m][:, 0] for name in S},
                g,
                group,
                key + "/" + m + "/" + mode,
            )
            if not ans:
                condrows.append(
                    dict(
                        model=key,
                        cue=m,
                        scope=mode,
                        effect="none",
                        pairs=0,
                        ng=0,
                        n=0,
                        strata=0,
                    )
                )
                continue
            base, base_dist = ans["external"][:2]
            for name, (obs, dist, n, ng, nn, ns) in ans.items():
                condrows.append(
                    dict(
                        model=key,
                        cue=m,
                        scope=mode,
                        effect=name,
                        pairs=n,
                        ng=ng,
                        n=nn,
                        strata=ns,
                        **bounds("rank", obs, dist),
                        **bounds("gap_ext", obs - base, dist - base_dist)
                    )
                )
        for name in S:
            vals["effect_" + m + "_" + name] = S[name][m]
    table(key + "/human", allrows)
    table(key + "/conditional", condrows)
    table(key + "/swapped", swaps)
    if perms:
        table(key + "/permutation", perms)
    save(D3 / key / "human_effects.npz", **vals)
    for row in allrows:
        if row["scope"] in ("opposite_text", "nonneutral", "neutral_auc") and row[
            "effect"
        ] in ("direct_ridge", "direct_initial"):
            print(
                key,
                row["cue"],
                row["scope"],
                row["effect"],
                row["correct"],
                row["n"],
                round(row["obs"], 4),
                flush=True,
            )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        compare(key)
