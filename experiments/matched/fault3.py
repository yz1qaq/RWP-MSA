"""Held-out operational tests. No test labels are read by the policies."""

from matched3 import *
import stats3 as st

STATES = {
    "external": "external",
    "compact_ridge": "compact",
    "dedicated_ridge": "dedicated",
    "parallel_ridge": "parallel",
}


def attacks(a):
    W = (0.5 * a.M["v"]) @ BASIS
    B = W[:-1]
    u = B @ np.linalg.solve(B.T @ B, np.array([1.0, 0.0]))
    assert np.allclose(u @ B, [1.0, 0.0])
    t = n.ev(a.tr["v"], W)[:, 0]
    v = a.te["v"]
    N = len(v)
    sd = t.std()
    center = t.mean()
    threshold = np.quantile(abs(t - center), 0.95)
    rng0 = rng("fault/" + a.key)
    sel = rng0.permutation(N)[: N // 2]
    signed = np.zeros(N)
    signed[sel] = rng0.permutation(1 - 2 * (np.arange(len(sel)) % 2))
    assert abs(signed.sum()) <= 1
    before = n.ev(v, W)
    for label in ("clean", "sd1", "sd2", "sd4", "swap"):
        x = v.copy()
        if label == "swap":
            x[sel] = v[a.order[0, sel]]
        elif label != "clean":
            strength = int(label[-1]) * sd
            change = signed[:, None] * strength * u
            x = (v + change).astype("f4")
            assert (
                np.max(abs((x - v) @ B - np.stack([signed * strength, np.zeros(N)], 1)))
                < 2.0e-5
            )
        broken = (signed != 0) & (label != "clean")
        if label == "swap":
            broken &= a.ok
        score = n.ev(x, W)
        flags = abs(score[:, 0] - center) > threshold
        yield label, dict(a.te, v=x), dict(
            broken=broken,
            alert=flags,
            sign=signed,
            diff=score - before,
            train_sd=np.array(sd),
            train_center=np.array(center),
            train_threshold=np.array(threshold),
            new_v=x,
        )


def as_ext(a, z):
    M = a.M
    B = M["B"]
    t = n.ev(a.fe["pre"], M["t"]) @ B
    aa = n.ev(z["a"], M["a"]) @ B * 0.5
    vv = n.ev(z["v"], M["v"]) @ B * 0.5
    out = dict(full=(t + aa + vv) @ B.T, A=(t + aa) @ B.T, V=(t + vv) @ B.T)
    for i, u in enumerate(AX):
        q, w = aa.copy(), vv.copy()
        if i < 2:
            q[:, i] = 0
        else:
            w[:, i % 2] = 0
        out[u] = (t + q + w) @ B.T
    return out


@torch.inference_mode()
def execute(key):
    a = inputs(key)
    sets = {}
    for state, mode in STATES.items():
        if mode != "external":
            sets[state] = {
                k: load_file(str(P3 / key / state / (k + ".safetensors")))
                for k in ["full", "A", "V"] + AX
            }
    for label, z, info in attacks(a):
        path = D3 / key / "damage"
        save(path / ("condition_" + label + ".npz"), **info)
        av = pe.extra(z, "tav")
        ext = as_ext(a, z)
        for state, mode in STATES.items():
            if mode == "external":
                d = ext
            else:
                d = {
                    k: logits(a, p, mode, av=av).astype(float) / 4
                    for k, p in sets[state].items()
                }
            if label == "clean":
                ref = st.units(load(ofile(key, state)), state)
                for op, x in d.items():
                    before = ref[op] if ref[op].ndim == 2 else ref[op][0]
                    assert np.max(abs((before - x) @ BASIS)) < 1e-8, (key, op, mode)
            save(path / (state + "_" + label + ".npz"), **d)
        print(
            key, label, int(info["broken"].sum()), int(info["alert"].sum()), flush=True
        )
    assert parameter_sha(a.net) == a.state


def rate(a, b):
    return 100 * a / b if b else np.nan


def counts(y, o, o2):
    good = o == y
    updated = o2 == y
    repaired = int((~good & updated).sum())
    cost = int((good & ~updated).sum())
    return dict(
        corrected=repaired,
        spoiled=cost,
        net=repaired - cost,
        flips=int((o2 != o).sum()),
        original_correct=int(good.sum()),
        spoiled_pct=rate(cost, len(y)),
        loss_on_correct=rate(cost, good.sum()),
    )


def summarize(key, natural=False):
    meta = load(ofile(key, "meta"))
    y, g, idx = meta["y"], meta["group"], meta["idx"]
    path = D3 / key / "damage"
    rows = []
    audit = []
    exceptions = []
    CIs = {}
    store = {}

    def summarize_arm(prefix, indices, old, new):
        truth = y[indices]
        a = old[indices]
        b = new[indices]
        c = st.conf(truth, b)
        s = st.stats(c)
        base = st.stats(st.conf(truth, a))
        info = dict(
            n=len(a),
            ng=len(set(g[indices])),
            **counts(truth, a, b),
            f1=s["f1"],
            acc=s["acc"],
            neutral_recall=s["U_rec"],
            neutral_tp=s["U_tp"],
            neutral_fp=s["U_fp"],
            f1_diff=s["f1"] - base["f1"],
            acc_diff=s["acc"] - base["acc"]
        )
        if prefix["scope"] in ("all", "flagged", "damaged"):
            memo = digest(indices)
            if memo not in CIs:
                CIs[memo] = bootstrap(g[indices], key + "/fault/" + memo)
            by, w = CIs[memo]
            vals = 100.0 * ((b == truth).astype(float) - (a == truth))
            diff = weightmean(w, by, vals)
            info.update(zip(["acc_diff_lo", "acc_diff_hi"], ci(diff)))
        rows.append(dict(**prefix, **info))

    def policy(name, setting, values, cond, select, broken, ops):
        before = st.pred(values["full"])
        for action, k in ops:
            after = np.where(select, st.pred(values[k]), before)
            id0 = "__".join((name, setting, cond, action))
            store[id0] = after
            spans = {"all": np.ones(len(y), bool)}
            if natural:
                spans["flagged"] = select
            else:
                spans["damaged"] = broken
                spans["clean"] = ~broken
            for label, span in spans.items():
                if not np.any(span):
                    continue
                prefix = dict(
                    model=key,
                    state=name,
                    damage=setting,
                    policy=cond,
                    action=action,
                    scope=label,
                    triggered=int((span & select).sum()),
                )
                summarize_arm(prefix, span, before, after)
            for kind, flag in [
                ("loss", (before == y) & (after != y)),
                ("repair", (before != y) & (after == y)),
            ]:
                ids = np.flatnonzero(flag)
                if len(ids):
                    j = int(ids[0])
                    exceptions.append(
                        dict(
                            run=id0,
                            outcome=kind,
                            row=j,
                            source=int(g[j]),
                            truth=int(y[j]),
                            pre=int(before[j]),
                            post=int(after[j]),
                            damaged=bool(broken[j]),
                        )
                    )

    if not natural:
        actions = [
            ("keep", "full"),
            ("VP", "VP"),
            ("VN", "VN"),
            ("removeV", "A"),
            ("AP", "AP"),
        ]
        for setting in ("clean", "sd1", "sd2", "sd4", "swap"):
            d = load(path / ("condition_" + setting + ".npz"))
            broken = d["broken"]
            yhat = d["alert"]
            audit.append(
                dict(
                    model=key,
                    damage=setting,
                    n=len(y),
                    damaged=int(broken.sum()),
                    alerts=int(yhat.sum()),
                    sensitivity=rate((broken & yhat).sum(), broken.sum()),
                    false_positive=rate((~broken & yhat).sum(), (~broken).sum()),
                    train_sd=d["train_sd"].item(),
                    threshold=d["train_threshold"].item(),
                    max_VN_change=float(np.abs(d["diff"][:, 1]).max()),
                    max_VP_change=float(np.abs(d["diff"][:, 0]).max()),
                )
            )
            for name in STATES:
                values = load(path / (name + "_" + setting + ".npz"))
                for cond, select in [
                    ("known", broken),
                    ("alert", yhat),
                    ("always", np.ones(len(y), bool)),
                ]:
                    policy(name, setting, values, cond, select, broken, actions)
        table(key + "/fault_thresholds", audit)
    else:
        if key == "crema":
            z = load(K3 / "crema.npz")
            train = z["quality"][z["split"] == "train"]
            test = z["quality"][idx]
            assert np.array_equal(test, meta["quality"])
        elif key == "meld":
            z = load(K3 / "meld_quality.npz")
            info = readcache("meld")
            train = z["quality"][(info["split"] == "train") & z["complete"]]
            test = z["quality"][idx]
            assert z["complete"][idx].all() and np.array_equal(
                np.sign(info["reg"][idx]) + 1, y
            )
        else:
            raise ValueError(key)
        for index, setting, actions in [
            (
                3,
                "low_sharpness",
                [
                    ("keep", "full"),
                    ("VP", "VP"),
                    ("VN", "VN"),
                    ("removeV", "A"),
                    ("AP", "AP"),
                ],
            ),
            (
                2,
                "low_rms",
                [
                    ("keep", "full"),
                    ("AP", "AP"),
                    ("AN", "AN"),
                    ("removeA", "V"),
                    ("VP", "VP"),
                ],
            ),
        ]:
            cut = np.quantile(train[:, index], 0.10)
            flag = test[:, index] < cut
            audit.append(
                dict(
                    model=key,
                    proxy=setting,
                    ntrain=len(train),
                    train_threshold=cut,
                    n=len(y),
                    flagged=int(flag.sum()),
                    ng=len(set(g[flag])),
                )
            )
            store[setting] = flag
            for name in STATES:
                values = load(path / (name + "_clean.npz"))
                policy(
                    name,
                    setting,
                    values,
                    "quality",
                    flag,
                    np.zeros(len(y), bool),
                    actions,
                )
        table(key + "/quality_thresholds", audit)
    label = "quality" if natural else "fault"
    for row in rows:
        if (
            row["scope"] == "all"
            and row["state"] == "dedicated_ridge"
            and row["action"] == "VP"
        ):
            print(
                key,
                row["damage"],
                row["policy"],
                row["corrected"],
                row["spoiled"],
                round(row["acc_diff"], 3),
                flush=True,
            )
    table(key + "/" + label, rows)
    save(path / (label + "_actions.npz"), **store)
    dump(path / (label + "_examples.json"), exceptions)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg.endswith("_quality"):
            summarize(arg[:-8], True)
        else:
            execute(arg)
            summarize(arg, False)
