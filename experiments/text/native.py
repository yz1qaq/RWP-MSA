"""Compensated weight writing into original BERT vocabulary logits.
Text evaluation uses a vanilla BertForMaskedLM. No learned readout at inference.
For A/V, auxiliary numeric features enter only via extra columns on the written rows.
"""

from program import *


def native_ids(t, lang, n):
    ids = labels(t, lang)
    return [ids[0], ids[-1]] if n == 2 else ids


def basis(n):
    a = (
        np.array([[-1, 1]], float) / np.sqrt(2)
        if n == 2
        else np.array([[-1, 0, 1], [-1 / np.sqrt(3), 2 / np.sqrt(3), -1 / np.sqrt(3)]])
        / np.sqrt(2)
    )
    assert np.allclose(a @ a.T, np.eye(n - 1)) and np.allclose(a.sum(1), 0)
    return a.T.copy()


def synthesize_axis(net, t, lang, n, pre):
    ix = native_ids(t, lang, n)
    B = as32(basis(n), net)
    I, O, L = modules(net)
    pred = net.cls.predictions
    tr = pred.transform
    h = as32(pre, net)
    a = F.gelu(I(h))
    rms = a.square().mean(0).sqrt() * O.weight.norm(dim=0)
    # Select pairs by observed contribution on an unlabeled calibration slice.
    slots = rms.argsort()[: 2 * (n - 1)].tolist()
    raw = (pred.decoder.weight[ix] * tr.LayerNorm.weight) @ tr.dense.weight
    U = (raw * L.weight).T @ B
    U = U - U.mean(0)
    U = torch.linalg.qr(U, mode="reduced").Q
    p = residual(net, h)
    base = lm(net, L(p), ix) @ B
    responses = []
    for u in U.T:
        responses.append(((lm(net, L(p + u), ix) @ B) - base).mean(0))
    K = torch.stack(responses)
    # If the desired signed shift in contrast coordinates is row d, use d @ K^-1 @ U.T.
    V = np.linalg.solve(K.cpu().numpy().astype(float), U.cpu().numpy().T).T
    assert np.linalg.cond(K.cpu().numpy()) < 100
    return (
        slots,
        V,
        dict(
            probe_response=K.tolist(),
            cond=float(np.linalg.cond(K.cpu().numpy())),
            rms=rms[slots].tolist(),
        ),
    )


def matfit(x, y, lam=1.0, normalize=False):
    w, b = affine(x, y, lam, normalize=normalize)
    return np.vstack([w, b])


def ev(x, w):
    return x @ w[:-1] + w[-1]


def train_channels(ds, n, tr, ft, idx, ordinal_mode=False):
    p = ft["pre"][idx]
    y = tr["y"][idx]
    Y = np.eye(n)[y]
    mods = {"t": p}
    if ds in ("mosi", "sims"):
        mods.update(a=tr["a"][idx], v=tr["v"][idx])
    ret = {}
    if not ordinal_mode:
        for k, x in mods.items():
            w = matfit(x, Y, 1.0, k != "t")
            if k != "t":
                w[-1] -= Y.mean(0)
            ret[k] = w
    else:
        for k, x in mods.items():
            lab = (2 * y / (n - 1) - 1)[:, None]
            w = matfit(x, lab, 1.0, k != "t")
            vals = ev(x, w).ravel()
            w[-1] -= vals.mean()
            w = w / max(vals.std(), 1e-6)
            # Prior and fixed-width cutoffs, fixed blend to reduce sensitivity to prior shift.
            cuts = cutoffs(ev(x, w).ravel(), y, n)
            thr = (np.array(cuts["prior"]) + np.array(cuts["band"])) / 2
            z = np.zeros_like(w)
            logits = np.hstack([-w, w]) if n == 2 else np.hstack([-w, z, w])
            if k == "t":
                logits[-1, 0] += thr[0]
                logits[-1, -1] -= thr[-1]
            ret[k] = logits * 0.5
    return ret


def weighted_target(d, gav, ga=None, gv=None):
    return {
        k: w
        * (
            1.0
            if k == "t"
            else (
                ga
                if k == "a" and ga is not None
                else gv if k == "v" and gv is not None else gav
            )
        )
        for k, w in d.items()
    }


def target_score(Fs, tr, ft):
    return sum(ev(ft["pre"] if k == "t" else tr[k], w) for k, w in Fs.items())


def write(slots, V, old, T, B, G=None, scale=4.0, compensate=True, reverse=False):
    # old: least-squares map from preactivation to the unedited contrast scores.
    # G is a binary prompt detector, fitted solely to unlabeled training inputs.
    r = V.shape[1]
    rho = 4.0
    a = scale * T["t"] @ B
    if compensate:
        a = a - old
    if reverse:
        a = -a
    av = []
    for name in ("a", "v"):
        if name in T:
            v = scale * T[name] @ B
            a[-1] += v[-1]
            av.append(v[:-1])
    if av:
        av = np.concatenate(av)
    else:
        av = np.zeros((0, r))
    if reverse:
        av = -av
    i1 = []
    i2 = []
    extra = []
    for j in range(r):
        for sign in [1, -1]:
            inp = sign * a[:, j] / rho
            if G is not None:
                inp = inp + G * 8
            i1.append(inp)
            i2.append(sign * V[:, j] * rho / (2 if G is not None else 1))
            extra.append(sign * av[:, j] / rho)
    i1 = np.stack(i1).astype("f4")
    return dict(
        positions=torch.tensor(slots),
        W1=torch.tensor(i1[:, :-1].copy()),
        b1=torch.tensor(i1[:, -1].copy()),
        W2=torch.tensor(np.stack(i2, 1), dtype=torch.float32),
        avRows=torch.tensor(np.stack(extra), dtype=torch.float32),
    )


def score_native(net, ix, h, patch, av):
    I, O, L = modules(net)
    x = as32(h, net)
    y = I(x)
    if av is not None and patch["avRows"].numel():
        y[:, patch["positions"].tolist()] += as32(av, net) @ patch["avRows"].to(y).T
    return lm(net, L(x + O(F.gelu(y))), ix).cpu().numpy()


def variants_n(mm):
    # (ordinal teacher?, AV multiplier, gate?, compensate?, scale, reverse?)
    out = {
        "R": (False, 0, True, True, 4, False),
        "O": (True, 0, True, True, 4, False),
        "Rnogate": (False, 0, False, True, 4, False),
        "Onogate": (True, 0, False, True, 4, False),
        "Rraw": (False, 0, True, False, 4, False),
        "Oraw": (True, 0, True, False, 4, False),
        "Rneg": (False, 0, True, True, 4, True),
        "Oneg": (True, 0, True, True, 4, True),
        "R2": (False, 0, True, True, 2, False),
        "R8": (False, 0, True, True, 8, False),
        "O2": (True, 0, True, True, 2, False),
        "O8": (True, 0, True, True, 8, False),
    }
    if mm:
        for form in ("O", "R"):
            for v in [0.1, 0.25, 0.5, 1.0]:
                out[form + "av" + str(v)] = (form == "O", v, True, True, 4, False)
            for s in ["A", "V"]:
                out[form + s] = (form == "O", 0.25, True, True, 4, False)
    return out


def nativefolder(ds, n, tag):
    return A / "native" / f"{tag}_{ds}{n}"


def calibrate(net, t, ds, n, tag):
    lang = LANG[ds]
    tr = corpus(ds, "train", n)
    ft = getfeat(ds, "train", tr, tag=tag, keys=["pre", "logits"])
    ux = corpus(ds, "train", 3)
    allx = getfeat(ds, "train", ux, tag=tag, keys=["pre", "logits"])
    sub = centerall(ds, len(ux["ix"]))
    B = basis(n)
    x = allx["pre"][sub]
    slots, V, dg = synthesize_axis(net, t, lang, n, x)
    old = matfit(allx["pre"], select(allx["logits"], n) @ B, 0.05)
    G = np.load(A / f"gate_{lang}_{tag}.npy")
    path = nativefolder(ds, n, tag)
    path.mkdir(exist_ok=True, parents=True)
    mat = dict(V=V, old=old, B=B, G=G, slots=slots)
    dump(path / "axis.json", dg)
    for f in [False, True]:
        W = train_channels(ds, n, tr, ft, np.arange(len(tr["y"])), f)
        for k, v in W.items():
            mat[("O" if f else "R") + k] = v
    np.savez(path / "teacher.npz", **mat)
    return mat


def recipe(mat, name, opt):
    f, gav, gate, c, scale, r = opt
    form = "O" if f else "R"
    T = weighted_target(
        {k: mat[form + k] for k in ["t", "a", "v"] if form + k in mat},
        gav,
        ga=0 if name.endswith("V") else None,
        gv=0 if name.endswith("A") else None,
    )
    patch = write(
        mat["slots"],
        mat["V"],
        mat["old"],
        T,
        mat["B"],
        mat["G"] if gate else None,
        scale,
        c,
        r,
    )
    return T, patch


def evaluate_one(net, t, ds, n, tag, split):
    lang = LANG[ds]
    mm = ds in ("sims", "mosi")
    ix = native_ids(t, lang, n)
    va = corpus(ds, split, n)
    ft = getfeat(ds, split, va, tag=tag, keys=["pre", "logits"])
    L = Ledger("native_" + tag, ds, n, split)
    path = nativefolder(ds, n, tag)
    if split == "valid":
        mat = calibrate(net, t, ds, n, tag)
    else:
        with np.load(path / "teacher.npz") as f:
            mat = dict(f)
    z = avmatrix(va) if mm else None
    diag = {}
    L.add("unedited", select(ft["logits"], n))
    for name, opts in variants_n(mm).items():
        T, patch = recipe(mat, name, opts)
        if split == "valid":
            meta = dict(
                dataset=ds,
                classes=n,
                backbone=tag,
                mask_ids=ix,
                template=PROMPTS[lang][0],
                slots=patch["positions"].tolist(),
                variant=name,
                settings=opts,
                a_dim=va["a"].shape[1] if mm else 0,
                v_dim=va["v"].shape[1] if mm else 0,
            )
            savepatch(patch, meta, path, name)
        else:
            persisted = load_file(str(path / (name + ".safetensors")))
            for k in patch:
                assert torch.allclose(patch[k], persisted[k], rtol=1e-5, atol=1e-6)
            patch = persisted
        with written(net, patch):
            logits = score_native(net, ix, ft["pre"], patch, z)
            L.add(name, logits)
            if opts[1] and name in ["Oav0.25", "Rav0.25", "Oav0.5", "Rav0.5"]:
                mu = avmatrix(corpus(ds, "train", n)).mean(0)
                for mode in ("no_a", "no_v", "no_av", "shuffle"):
                    av = z.copy()
                    d = va["a"].shape[1]
                    if mode in ["no_a", "no_av"]:
                        av[:, :d] = mu[:d]
                    if mode in ["no_v", "no_av"]:
                        av[:, d:] = mu[d:]
                    if mode == "shuffle":
                        av = av[np.random.default_rng(637).permutation(len(z))]
                    L.add(
                        name + "_" + mode, score_native(net, ix, ft["pre"], patch, av)
                    )
        tg = target_score(T, va, ft)
        if name in ["R", "O"] or opts[1] > 0:
            L.add("external_" + name, tg)
        a = tg @ mat["B"]
        b = logits @ mat["B"]
        diag[name] = dict(
            agree=float(np.mean(tg.argmax(1) == logits.argmax(1))),
            contrast_corr=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
            centered_mae=float(abs(a * opts[4] - b).mean()),
        )
    s = L.done()
    dump(str(L.stem) + "_diag.json", diag)
    names = ["R", "O", "Rraw", "Oraw", "external_R", "external_O"] + (
        ["Oav0.25", "Rav0.25", "Oav0.5", "Rav0.5"] if mm else []
    )
    print(
        taskname(ds, n),
        tag,
        " ".join(k + "=" + str(round(100 * s[k]["mf"], 1)) for k in names),
        "agree RO",
        round(diag["R"]["agree"], 4),
        round(diag["O"]["agree"], 4),
        "slots",
        list(mat["slots"]),
        flush=True,
    )


if __name__ == "__main__":
    sp = "test" if "--final" in sys.argv else "valid"
    if sp == "test":
        check_lock()
    for lang in ["en", "zh"]:
        net, t = fresh(lang)
        for tag in ["base", "H"]:
            with edited(net, specify(lang)["both_full"] if tag == "H" else []):
                for ds, n in TASKS:
                    if LANG[ds] == lang:
                        evaluate_one(net, t, ds, n, tag, sp)
        del net, t
