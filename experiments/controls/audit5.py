"""Independent reconstruction of headline results from per-clip arrays. No model dependencies.
Run on the experiment host with the four immutable input roots. Does not modify any score file.
"""

from pathlib import Path
import numpy as np, os, json, csv, hashlib, sys

F = Path(os.environ["F"])
C = F / "cache"
O = F / "outputs"
T = F / "tables"
P = F / "patches"
B = Path(os.environ["B"]) / "classic/results"
R = Path(os.environ["R"]) / "outputs"
Z = Path(os.environ["Z"]) / "outputs"
K = ("sims2", "mosei", "meld")
A = ("AP", "AN", "VP", "VN")
result = {}
tests = 0
fits = []


def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def data(p):
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def js(p):
    return json.loads(p.read_text())


def take(p, **attrs):
    with (T / (p + ".csv")).open() as f:
        rr = [
            v
            for v in csv.DictReader(f)
            if all(v[k] == str(z) for k, z in attrs.items())
        ]
    assert len(rr) == 1, (p, attrs, len(rr))
    return rr[0]


def check(x, y, tol=2e-8):
    global tests
    if abs(float(x) - float(y)) > tol or not np.isfinite([float(x), float(y)]).all():
        raise ValueError((x, y, tol))
    tests += 1


def arrcheck(row, cols, v, delta=2e-8):
    for col, w in zip(cols, v, strict=True):
        check(row[col], w, delta)


def pred(s):
    return np.argmax(s, axis=-1)


def score(y, p):
    f = []
    for i in range(3):
        recall_num = np.count_nonzero((y == i) & (p == i))
        div = np.count_nonzero(y == i) + np.count_nonzero(p == i)
        f.append(200 * recall_num / div if div else 0.0)
    return np.array([sum(f) / 3, 100 * (p == y).mean()])


def classrow(q, y, z):
    v = score(y, pred(z))
    arrcheck(q, ("f1", "acc"), v)
    return v


def spectral(y, g, p, W):
    _, grp = np.unique(g, return_inverse=True)
    grp = grp.reshape(-1)

    def boot(v):
        return W @ np.bincount(grp, weights=v, minlength=W.shape[1])

    denom = boot(np.ones(len(y)))
    a = 100 * boot(y == p) / denom
    f = np.zeros(len(a))
    for j in range(3):
        tally = boot(1.0 * (y == j) + (p == j))
        true = boot((y == j) & (p == j))
        f += np.divide(200.0 * true, tally, out=np.zeros_like(a), where=tally > 0) / 3
    return np.array([f, a])


def ci(q, s, boot):
    for lv, sub in zip((0.025, 0.975), ("_lo", "_hi")):
        check(q[s + sub], np.quantile(boot, lv))


def probes(z):
    # Form the two contrast values directly from the three class logits.
    z = z.astype(float)
    assert z.shape[0] == 25
    p = (z[:, :, 2] - z[:, :, 0]) / np.sqrt(2.0)
    n = (2 * z[:, :, 1] - z[:, :, 0] - z[:, :, 2]) / np.sqrt(6.0)
    return np.stack([(s[0] - s[i : i + 12]) for i in (1, 13) for s in (p, n)], axis=-1)


def errors(full, post, ok, ext=None):
    base = probes(full)
    ref = np.square(base).mean(axis=0)[ok]
    assert ref.min() >= 0 and ref.sum(0).min() > 0
    res = []
    miss = []
    low = []
    mx = []
    ideal = []
    for j, k in enumerate(A):
        change = probes(post[k])
        for a in range(4):
            if j != a:
                change[:, :, a] -= base[:, :, a]
        res.append((change**2).mean(axis=0)[ok])
        if ext is not None:
            i0 = ext["full"] if ext["full"].ndim == 2 else ext["full"][0]
            ix = ext[k] if ext[k].ndim == 2 else ext[k][0]
            candidate = full[0] - (i0 - ix)
            ideal.append(candidate)
            err = pred(post[k][0]) != pred(candidate)
            miss.append(err)
            v = np.sort(candidate, axis=1)
            low.append(v[:, 2] - v[:, 1] < 0.05)
            mx.extend((v[:, 2] - v[:, 1])[err].tolist())
    residual = np.stack(res, axis=1)
    E = 100 * np.sqrt(residual.sum(0) / ref.sum(0))
    return E, np.array(miss), np.asarray(low), ref, residual, np.array(ideal)


def eboot(g, ref, er, W):
    grp = np.unique(g, return_inverse=True)[1].reshape(-1)

    def combine(val):
        table = np.zeros((W.shape[1],) + val.shape[1:])
        np.add.at(table, grp, val)
        return W @ table.reshape(len(table), -1)

    base = combine(ref)
    x = combine(er).reshape(len(W), 4, 4)
    return 100 * np.sqrt(x / base[:, None, :]).max((1, 2))


def compatible(k, z, x):
    for name in ("idx", "group", "y"):
        assert np.array_equal(z[name], x[name]), (k, name)


def keyresults():
    byname = {}
    tot = np.zeros(4, dtype=int)
    for k in ("sims2", "meld", "crema"):
        z = data(R / k / "meta.npz")
        y = z["y"]
        ok = z["movable"]
        q = data(R / k / "dedicated_ridge.npz")
        t = data(R / k / "external.npz")
        q = {a: v.astype(float) / 4 for a, v in q.items()}
        E, miss, low, *_ = errors(q["full"], q, ok, t)
        assert not (miss & ~low).any()
        tot += [miss.size, miss.sum(), low.sum(), (miss & low).sum()]
        a = score(y, pred(q["full"][0]))
        b = score(y, pred(q["text"]))
        row = dict(
            n=len(y),
            eligible=int(ok.sum()),
            full=a.tolist(),
            text=b.tolist(),
            gain=(a - b).tolist(),
            miss=miss.sum(1).tolist(),
            E=E.max(1).tolist(),
            near=int(low.sum()),
        )
        if k == "sims2":
            for tag, n, hits in [("V", 123, 101), ("A", 81, 50)]:
                val = z["human" + tag]
                reject = val * z["humanT"] < 0
                delta = q["full"][0] - q[tag + "P"][0]
                n1 = int(reject.sum())
                ok1 = int(((delta[:, 2] - delta[:, 0])[reject] * val[reject] > 0).sum())
                print(k, tag, n1, ok1)
                assert (n, hits) == (n1, ok1)
                row[tag + "_conflict"] = [ok1, n1]
            assert np.round(a - b, 2).tolist() == [5.13, 4.55]
        byname[k] = row
        print("decision", k, row)
    assert tot.tolist() == [24380, 67, 1897, 67], tot
    result["encoder"] = byname
    result["joint_deletions"] = {
        "trials": int(tot[0]),
        "errors": int(tot[1]),
        "low_margin": int(tot[2]),
        "errors_in_low_margin": int(tot[3]),
    }


def checkpoint(sfolder, outdir, ds, phase, arm, seed, fold=-1):
    j = js(sfolder / "locked.json")
    m = js(outdir / "complete.json")
    assert j["checkpoint"] == digest(sfolder / "model.safetensors")
    assert m["scores" if fold >= 0 else "output"] == digest(outdir / "scores.npz")
    if fold < 0:
        assert j["best_epoch"] == 1 + np.argmax([x["f1"] for x in j["fit_traces"]])
    else:
        assert j["epochs"] == 5 and j["fold"] == fold
    assert (j["dataset"], j["method"], j["seed"]) == (ds, arm, seed)
    fits.append(
        dict(
            dataset=ds,
            phase=phase,
            method=arm,
            seed=seed,
            fold=fold,
            checkpoint=j["checkpoint"],
            scorefile=m["scores" if fold >= 0 else "output"],
            lock=digest(sfolder / "locked.json"),
        )
    )


def official(k):
    z = data(C / k / "test.npz")
    y = z["y"]
    ok = z["movable"]
    base = {}
    modes = ["external", "compact", "parallel", "dedicated"]
    for mode in modes:
        q = data(O / "program" / k / (mode + ".npz"))
        base[mode] = q
        for suf, p in [("", q["full"][0]), ("_off", q["text"])]:
            classrow(take(k + "/decisions", model=mode + suf), y, p)
    d = {}

    def match(name, ops):
        values = []
        for post, full, ext in ops:
            E, miss, _, _, _, _ = errors(full, post, ok, ext)
            nchanged = np.array([(pred(post[k][0]) != pred(full[0])).sum() for k in A])
            values.append(
                (E.max(1), 100 * miss.mean(1) if miss.size else np.zeros(4), nchanged)
            )
        e0, g0, c0 = np.mean(np.array(values), axis=0)
        for i, axis in enumerate(A + ("all",)):
            v = take(k + "/withdrawal", model=name, action=axis)
            check(v["E"], e0[i] if i < 4 else e0.max())
            if name != "mag":
                check(v["gap"], g0[i] if i < 4 else g0.mean())
            check(v["changes"], c0[i] if i < 4 else c0.mean())
        d[name] = e0.max()

    for m, q in base.items():
        match(m, [(q, q["full"], base["external"])])
    for par, pre in [("external", "ext_"), ("dedicated", "")]:
        for target in ["label", "score"]:
            q = data(O / "erasure" / k / (pre + target + ".npz"))
            match(par + "_" + target, [(q, base[par]["full"], base["external"])])
    for m in ("lora_text", "lora", "ft_text", "late", "mag"):
        perf = []
        arms = []
        for seed in (17, 31, 47):
            p = Path("neural") / k / m / str(seed)
            t = O / p
            checkpoint(P / p, t, k, "standard", m, seed)
            q = data(t / "scores.npz")
            compatible(k, z, q)
            row = take(k + "/neural_seeds", method=m, seed=seed)
            val = score(y, pred(q["raw"]))
            arrcheck(row, ("test_f1", "test_acc"), val)
            perf.append(val)
            if m == "mag":
                arms.append(({a: q["without_" + a[0]] for a in A}, q["full"], None))
            elif m in ("lora", "late"):
                arms.append((q, q["full"], q))
        if arms:
            match(m, arms)
        v = take(k + "/decisions", model=m)
        arrcheck(v, ("f1", "acc"), np.mean(perf, 0))
        arrcheck(v, ("f1_sd", "acc_sd"), np.std(perf, 0, ddof=1))
    print("standard", k, {n: round(x, 3) for n, x in d.items()})
    return d


def harvest(folder, name, parts, prefix="", needed=A, scale=1.0):
    q = [data(folder / x / (name + ".npz")) for x in parts]
    d = {}
    for k in ("full", "text") + tuple(needed):
        col = (prefix if k in A else "") + k
        d[k] = np.concatenate(
            [z[col].astype(float) / scale for z in q], axis=q[0][col].ndim - 2
        )
    return d


def metadata(folder, parts):
    a = [data(folder / x / "meta.npz") for x in parts]
    return {
        k: np.concatenate([z[k] for z in a]) for k in ("y", "idx", "group", "movable")
    }


def weights(g, tag, r4=False):
    n = len(set(g))
    s = hashlib.sha256((("WSP|R4|" if r4 else "R5|") + tag).encode()).hexdigest()
    seed = int(s[: 16 if r4 else 8], 16)
    return (
        np.random.default_rng(seed)
        .multinomial(n, np.full(n, 1.0 / n), 5000)
        .astype(float)
    )


def fold_check(k):
    fs = list(map(str, range(5)))
    name = k + "_group5"
    folder = Z / "cv" / name
    z = metadata(folder, fs)
    y, g, o = z["y"], z["group"], z["movable"]
    w = weights(g, "cv/" + name, True)
    assert np.array_equal(data(folder / "source_draws.npz")["weights"], w)
    assert len(set(z["idx"])) == len(y)
    for f in fs:
        a = data(Z.parent / "patches/cv" / name / f / "train_idx.npz")
        b = data(folder / f / "meta.npz")
        for v in ("group", "idx"):
            assert not set(a[v]) & set(b[v]) and set(a[v]) | set(b[v]) == set(z[v])
        i = data(Z.parent / "patches/cv" / name / f / "selection_input.npz")
        assert set(i["idx"]) <= set(a["idx"])
    ref = harvest(folder, "external", fs)
    base = harvest(folder, "dedicated", fs, scale=4)
    q = take(k + "/fold_decisions", model="dedicated")
    v = classrow(q, y, base["full"][0])
    u = score(y, pred(base["text"]))
    arrcheck(q, ["gain_f1", "gain_acc"], v - u)
    boots = spectral(y, g, pred(base["full"][0]), w) - spectral(
        y, g, pred(base["text"]), w
    )
    for key, x in zip(("gain_f1", "gain_acc"), boots):
        ci(q, key, x)
    allv = {}
    diff = {}
    codes = ["dedicated", "compact", "selected_compact"] + [
        "mix" + str(i) for i in range(10)
    ]
    for mode in codes:
        if mode == "dedicated":
            m = base
        else:
            m = harvest(
                folder,
                "compact" if mode == "selected_compact" else mode,
                fs,
                prefix="sel_" if mode != "compact" else "",
                scale=4.0,
            )
        diff[mode] = int((pred(m["full"][0]) != pred(base["full"][0])).sum())
        E, bad, *_ = errors(m["full"], m, o, ref)
        sums = data(folder / (mode + "_pred.npz"))
        assert np.array_equal(sums["bad"], bad.T) and np.array_equal(
            sums["pred"], pred(m["full"][0])
        )
        z0 = sums["sums"][o].sum(0)
        assert np.allclose(
            E, 100 * np.sqrt(z0[..., 1] / z0[..., 0]), atol=2.0e-7, rtol=1.0e-7
        )
        allv[mode] = E.max(1).tolist()
    med = np.median([allv[k] for k in codes[3:]], 0)
    vp = [allv[mode][2] for mode in codes[:3]] + [float(med[2])]
    if k == "sims2":
        assert np.round(vp, 2).tolist() == [1.14, 1.14, 60.79, 50.02], vp
    print("folds verified", k, np.round(v - u, 4), np.round(vp, 4), diff, flush=True)
    estimates = {}
    meanfull = None
    off = None
    for m in ("lora", "lora_text"):
        perf = []
        text = []
        boot = []
        btext = []
        for seed in (17, 31, 47):
            seq = []
            for f in fs:
                rel = Path("folds") / k / f / m / str(seed)
                checkpoint(P / rel, O / rel, k, "fold", m, seed, int(f))
                seq.append(data(O / rel / "scores.npz"))
            d = {
                u: np.concatenate(
                    [r[u] for r in seq], axis=1 if u == "components" else 0
                )
                for u in seq[0]
            }
            compatible(k, z, d)
            p = pred(d["pred"])
            perf.append(score(y, p))
            boot.append(spectral(y, g, p, w))
            if m == "lora":
                h = pred(d["text"])
                text.append(score(y, h))
                btext.append(spectral(y, g, h, w))
        if m == "lora":
            meanfull = np.mean(perf, 0)
            off = np.mean(text, 0)
            fb = np.mean(boot, 0)
            tb = np.mean(btext, 0)
        else:
            off = np.mean(perf, 0)
            tb = np.mean(boot, 0)
        t = take(
            k + "/fold_decisions",
            model=("lora_matched" if m == "lora_text" else "lora"),
        )
        arrcheck(
            t,
            ("f1", "acc", "text_f1", "text_acc", "gain_f1", "gain_acc"),
            [*meanfull, *off, *(meanfull - off)],
        )
        for key, x in zip(("gain_f1", "gain_acc"), fb - tb):
            ci(t, key, x)
        estimates[m] = dict(
            full=meanfull.tolist(), text=off.tolist(), gain=(meanfull - off).tolist()
        )
    return dict(
        n=len(y),
        groups=len(set(g)),
        eligible=int(o.sum()),
        gain=(v - u).tolist(),
        vp=vp,
        full_differences=diff,
        errors=allv,
        learned=estimates,
    )


def decoder(k):
    folder = O / "centering"
    pool = k == "videos"
    fs = list(map(str, range(5))) if pool else [k]
    z = metadata(folder, fs)
    ext = harvest(folder, "external", fs)
    y = z["y"]
    g = z["group"]
    ok = z["movable"]
    if pool:
        W = weights(g, "cv/sims2_group5", True)
        W2 = W
    else:
        W = weights(g, "qwen5/base" if k == "standard" else k + "/test")
        W2 = weights(g[ok], "qwen5/paired" if k == "standard" else k + "/response")
    checks = {}
    dist = {}
    for precision in ("bf16", "fp32last"):
        for arm in (
            "original12",
            "orthogonal12",
            "silent14",
            "constant14",
            "subtract14",
            "reverse14",
        ):
            d = harvest(folder, arm + "/" + precision, fs, scale=4)
            t = take("centering/" + k + "_conditions", arm=arm, precision=precision)
            full = d["full"]
            E, miss, _, base, arr, ideal = errors(full, d, ok, ext)
            v = classrow(t, y, full[0])
            v0 = score(y, pred(d["text"]))
            arrcheck(t, ["gain_f1", "gain_acc"], v - v0)
            check(t["max_E"], E.max())
            check(t["raw"], miss.sum())
            check(t["gap"], 100 * miss.mean())
            check(t["common"], np.abs(full[0].sum(-1) * 4 / 3).mean())
            act = np.stack([d[a][0] for a in A], axis=0)
            at = act >= act.max(-1, keepdims=True) - 1.0e-10
            bt = ideal >= ideal.max(-1, keepdims=True) - 1.0e-10
            check(t["minimum"], np.sum(~(at & bt).any(-1)))
            check(t["maximum"], np.sum((at | bt).sum(-1) > 1))
            if pool:
                a = np.zeros((len(y), 4))
                b = np.zeros((len(y), 4, 4))
                a[ok] = base
                b[ok] = arr
                r = eboot(g, a, b, W)
            else:
                r = eboot(g[ok], base, arr, W2)
            ci(t, "max_E", r)
            m = spectral(y, g, pred(full[0]), W)
            for fld, row in zip(("f1", "acc"), m):
                ci(t, fld, row)
            checks[precision + "_" + arm] = dict(
                max_E=E.max(), raw=int(miss.sum()), f1=v[0], acc=v[1]
            )
            dist[precision + "_" + arm] = dict(f1=m[0], acc=m[1], max_E=r)
    for refarm in ("original12", "orthogonal12", "silent14", "constant14", "reverse14"):
        ta = "bf16_subtract14"
        tb = "bf16_" + refarm
        row = take("centering/" + k + "_differences", first=ta, second=tb)
        for metric in ("max_E", "f1", "acc"):
            check(row[metric], checks[ta][metric] - checks[tb][metric])
            ci(row, metric, dist[ta][metric] - dist[tb][metric])
    print("decoder", k, "paired contrasts and 12 arms verified", flush=True)
    return checks


def main():
    keyresults()
    result["oof"] = {k: fold_check(k) for k in ("sims2", "meld")}
    result["causal"] = {k: decoder(k) for k in ("standard", "videos", "mosei", "meld")}
    result["standard"] = {k: official(k) for k in K}
    result["checks"] = tests
    result["fits"] = len(fits)
    assert len(fits) == 105 and len({q["checkpoint"] for q in fits}) == 105
    j = F / "checks/audit5.json"
    file = T / "fit_manifest.csv"
    import io

    b = io.StringIO()
    w = csv.DictWriter(b, fieldnames=fits[0], lineterminator="\n")
    w.writeheader()
    w.writerows(fits)
    for target, txt in [
        (file, b.getvalue()),
        (j, json.dumps(result, indent=2, allow_nan=False) + "\n"),
    ]:
        if target.exists():
            assert target.read_text() == txt
        else:
            target.write_text(txt)
    print("AUDIT PASSED", tests, "scalar checks,", len(fits), "fits")


if __name__ == "__main__":
    main()
