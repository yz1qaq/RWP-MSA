"""Pure numerical reconstruction of every paired response from saved per-clip scores."""

from base3 import *


def pred(z):
    return np.argmax(z, axis=-1)


def conf(y, p):
    return np.bincount(3 * y + p, minlength=9).reshape(3, 3)


def frac(x, d):
    out = np.zeros_like(x, dtype=float)
    return np.divide(x, d, out=out, where=d > 0)


def stats(c):
    total = c.sum((-2, -1))
    tp = np.diagonal(c, axis1=-1, axis2=-2)
    truth = c.sum(-1)
    guess = c.sum(-2)
    prec = frac(tp, guess)
    rec = frac(tp, truth)
    f1 = frac(2 * tp, truth + guess)
    f = dict(f1=f1.mean(-1) * 100, acc=tp.sum(-1) / total * 100)
    for i, m in enumerate("NUP"):
        f.update(
            {
                m + "_prec": 100 * prec[..., i],
                m + "_rec": 100 * rec[..., i],
                m + "_f1": 100 * f1[..., i],
                m + "_fp": guess[..., i] - tp[..., i],
                m + "_tp": tp[..., i],
            }
        )
    return f


def per_metrics(by, w, y, p):
    k = 3 * y + p
    counts = conf(y, p)
    x = grouptotal(by, np.eye(9)[k])
    return stats(counts), stats((w @ x).reshape(-1, 3, 3)), counts


def fields(c):
    return {"cm" + str(i) + str(j): int(c[i, j]) for i in range(3) for j in range(3)}


def dresp(q):
    assert q.shape[0] == 25
    q = q.astype(float)
    return np.concatenate([(q[0] - q[i : i + 12]) @ BASIS for i in (1, 13)], axis=-1)


def centered(q, name):
    return q.astype(float) if name.startswith("external") else q.astype(float) / 4.0


def code(row, prefix):
    return {prefix + k: v for k, v in row.items()}


def rep_error(t):
    return 100 * np.sqrt(np.maximum(0, t[..., 1]) / t[..., 0])


def units(data, name):
    return {k: centered(v, name) for k, v in data.items()}


def analyze(key):
    meta = load(ofile(key, "meta"))
    info = read(D3 / key / "matched.json")
    y, grp, eligible = meta["y"], meta["group"], meta["movable"]
    by, w = bootstrap(grp, key + "/classification")
    bm, mw = bootstrap(grp[eligible], key + "/response")
    n = len(y)
    nn = int(eligible.sum())
    choices = list(info["variants"])
    external = units(load(ofile(key, "external")), "external")
    extbias = units(load(ofile(key, "external_bias")), "external_bias")
    scores, errors, fix, tails, pairs, comparisons = [], [], [], [], [], []
    draws = {}
    accu = {}
    nets = {}
    for name in choices:
        d = units(load(ofile(key, name)), name)
        target = extbias if info["variants"][name]["offset"] else external
        full = d["full"]
        pre = dresp(full)[..., :]
        base_rms = np.sqrt(np.mean(pre**2, axis=0))
        start = dict(model=key, state=name)
        p = pred(full[0])
        po = pred(d["text"])
        q = pred(target["full"][0])
        sf, df, cf = per_metrics(by, w, y, p)
        st, dt, ct = per_metrics(by, w, y, po)
        accu[name] = sf, df, p, full[0] @ BASIS
        row = dict(
            **start,
            n=n,
            ng=int(by.max() + 1),
            **sf,
            **fields(cf),
            **code(st, "text_"),
            **code(fields(ct), "text_"),
            changed_vs_external=int(sum(p != q)),
            changed_vs_text=int(sum(p != po)),
            corrected=int(((po != y) & (p == y)).sum()),
            spoiled=int(((po == y) & (p != y)).sum()),
            mean_abs_vs_external=np.mean(abs((full[0] - target["full"][0]) @ BASIS)),
            max_abs_vs_external=np.max(abs((full[0] - target["full"][0]) @ BASIS))
        )
        for k in ("f1", "acc", "U_prec", "U_rec", "U_f1"):
            row.update(bounds(k, sf[k], df[k]))
            row.update(bounds("gain_" + k, sf[k] - st[k], df[k] - dt[k]))
        scores.append(row)
        cases = {}
        for i, u in enumerate(AX):
            after = dresp(d[u])
            res = after - pre
            res[..., i] = after[..., i]
            v = np.stack([np.mean(a**2, axis=0) for a in (pre, res)], axis=-1)
            sums = grouptotal(bm, v[eligible])
            e = rep_error(sums.sum(0))
            b = rep_error((mw @ sums.reshape(len(sums), -1)).reshape(len(mw), 4, 2))
            E = e.max()
            dist = b.max(1)
            cases[u] = sums
            draws[name, u] = E, dist
            err = dict(
                **start,
                action=u,
                n=nn,
                ng=mw.shape[1],
                worst=AX[np.argmax(e)],
                **bounds("E", E, dist)
            )
            for j, t in enumerate(AX):
                err.update(bounds(t, e[j], b[:, j]))
                err["den_" + t], err["err_" + t] = np.sqrt(v[eligible, j].mean(0))
            errors.append(err)
            if name.startswith("external"):
                assert E < 1e-8, E
            clip_err = np.sqrt(v[:, :, 1])
            absE = clip_err[eligible].max(-1)
            denom = base_rms[eligible]
            include = np.min(denom, axis=1) >= 1.0e-4
            rare = np.min(denom, 1) < 1.0e-4
            relE = 100 * np.max(clip_err[eligible][include] / denom[include], axis=1)
            tail = dict(
                **start,
                action=u,
                n=nn,
                tiny=int(rare.sum()),
                tiny_target=int((denom[:, i] < 1e-4).sum()),
                relative_n=len(relE),
                **code(summary(absE), "abs_"),
                **code(summary(relE), "rel_")
            )
            tails.append(tail)
            jj = i % 2
            desired = target[u][0] @ BASIS
            actual = d[u][0] @ BASIS
            diff = actual - desired
            step = ((full[0] - d[u][0]) - (target["full"][0] - target[u][0])) @ BASIS
            prior = (full[0] - target["full"][0]) @ BASIS
            assert np.max(abs(prior - step - diff)) < 1e-10
            pp = pred(d[u][0])
            qq = pred(target[u][0])
            z = dict(
                **start,
                action=u,
                n=n,
                flips_internal=int((pp != p).sum()),
                flips_external=int((qq != q).sum()),
                post_label_gap=int((pp != qq).sum()),
                post_gap_pct=100 * np.mean(pp != qq),
                same_before_n=int((p == q).sum()),
                new_gap=int(((pp != qq) & (p == q)).sum()),
                fixed_gap=int(((pp == qq) & (p != q)).sum()),
                **stats(conf(y, pp))
            )
            for label, r in [("post", diff), ("change", step)]:
                for desc, j in [("target", jj), ("other", 1 - jj)]:
                    h = r[:, j]
                    z.update(
                        code(
                            dict(
                                **summary(abs(h)),
                                bias=h.mean(),
                                rms=np.sqrt(np.mean(h * h))
                            ),
                            label + "_" + desc + "_",
                        )
                    )
            fix.append(z)
        nets[name] = np.array([draws[name, u][0] for u in AX])
        save(
            D3 / key / "paired_sufficient" / (name + ".npz"),
            groups=np.unique(grp[eligible]),
            **cases
        )
    comparisons_list = (
        [("compact_" + x, "dedicated_" + x) for x in ("initial", "mean", "ridge")]
        + [
            ("compact_shared", "dedicated_ridge"),
            ("compact_ridge", "dedicated_shared"),
            ("compact_shared", "compact_ridge"),
            ("dedicated_shared", "dedicated_ridge"),
            ("parallel_ridge", "dedicated_ridge"),
            ("whole_initial", "dedicated_initial"),
            ("whole_ridge", "dedicated_ridge"),
            ("no_bias_ridge", "compact_ridge"),
            ("dedicated_ridge", "external"),
            ("compact_ridge", "external"),
            ("parallel_ridge", "external"),
            ("dedicated_initial", "external"),
            ("dedicated_ridge_bias", "external_bias"),
        ]
        + [
            (m + "_" + x, m + "_" + z)
            for m in ("dedicated", "compact", "parallel")
            for x, z in [
                ("ridge", "initial"),
                ("mean", "initial"),
                ("ridge", "mean"),
                ("ridge_bias", "ridge"),
                ("initial_bias", "initial"),
                ("ridge_bias", "initial_bias"),
            ]
        ]
    )
    for a, c in comparisons_list:
        start = dict(model=key, left=a, right=c)
        for u in AX:
            e0, b0 = draws[a, u]
            e1, b1 = draws[c, u]
            l, u99 = ci(b0 - b1, 0.99)
            pairs.append(
                dict(
                    **start,
                    action=u,
                    **bounds("delta_E", e0 - e1, b0 - b1),
                    lo99=l,
                    hi99=u99
                )
            )
        s, d, p, zc = accu[a]
        ss, dd, pp, zz = accu[c]
        row = dict(
            **start,
            n=len(y),
            changed=int((p != pp).sum()),
            mean_gap=np.mean(abs(zc - zz)),
            max_gap=np.max(abs(zc - zz))
        )
        for k in ["f1", "acc", "U_rec", "U_prec", "U_f1"]:
            row.update(bounds("delta_" + k, s[k] - ss[k], d[k] - dd[k]))
        comparisons.append(row)
    for path, arr in [
        ("classification", scores),
        ("responses", errors),
        ("fixed", fix),
        ("tails", tails),
        ("paired_E", pairs),
        ("paired_scores", comparisons),
    ]:
        table(key + "/" + path, arr)
    for state in (
        "external",
        "compact_initial",
        "dedicated_initial",
        "compact_ridge",
        "dedicated_ridge",
        "parallel_ridge",
        "whole_ridge",
        "no_bias_ridge",
        "dedicated_ridge_bias",
    ):
        s, _, _, _ = accu[state]
        print(
            key,
            state,
            "F/Acc",
            round(s["f1"], 3),
            round(s["acc"], 3),
            "E",
            nets[state].round(4),
            "TP,FP",
            s["U_tp"],
            s["U_fp"],
            flush=True,
        )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        analyze(key)
