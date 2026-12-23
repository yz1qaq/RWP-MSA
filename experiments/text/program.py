"""Compile text and optional audio/visual evidence into two signed GELU cells.
The only change for multimodal input is a pair of opposite pre-activation offsets
at the [MASK] position, corresponding to a shared extra row of acoustic/visual weights.
"""

from gate import *
from contextlib import contextmanager


def variants(mm):
    vals = {
        "erase": (0.0, 0.0, 0.0),
        "text05": (0.5, 0.0, 0.0),
        "text1": (1.0, 0.0, 0.0),
        "text2": (2.0, 0.0, 0.0),
        "text4": (4.0, 0.0, 0.0),
        "text8": (8.0, 0.0, 0.0),
        "opposite": (-2.0, 0.0, 0.0),
    }
    if mm:
        vals.update(
            {
                "A": (2.0, 0.5, 0.0),
                "V": (2.0, 0.0, 0.5),
                "av025": (2.0, 0.25, 0.25),
                "av05": (2.0, 0.5, 0.5),
                "av10": (2.0, 1.0, 1.0),
                "av20": (2.0, 2.0, 2.0),
                "avonlyadd": (0.0, 0.5, 0.5),
                "avneg": (2.0, -0.5, -0.5),
            }
        )
    return vals


def logits1(m, thresholds):
    # Exactly the decision rule for -score vs score and a neutral interval, when present.
    if len(thresholds) == 1:
        z = m - float(thresholds[0])
        return np.stack([-z, z], -1)
    a, b = thresholds
    return np.stack([a - m, np.zeros_like(m), m - b], -1)


def cutoffs(m, y, n):
    s = float(m.std())
    band = (
        [float(m.mean())]
        if n == 2
        else [float(m.mean() - 0.32 * s), float(m.mean() + 0.32 * s)]
    )
    prior = np.quantile(
        m, np.cumsum(np.bincount(y, minlength=n) / len(y))[:-1]
    ).tolist()
    return {"band": band, "prior": prior}


def avmatrix(data):
    return np.hstack([data["a"], data["v"]]) if "a" in data and "v" in data else None


@contextmanager
def written(net, patch):
    I, O, L = modules(net)
    i = patch["positions"].tolist()
    W = I.weight[i].clone()
    b = I.bias[i].clone()
    Z = O.weight[:, i].clone()
    try:
        install(net, patch)
        yield
    finally:
        I.weight[i] = W
        I.bias[i] = b
        O.weight[:, i] = Z


def ideal(prog, gain, z, features):
    m, s = prog["center"]
    y = gap(features["logits"]).copy()
    for k, g in zip("tav", gain):
        if g == 0:
            continue
        h = features["pre"] if k == "t" else z[k]
        y += s * g * lin(h, prog["ch"][k])
    return y


def getprog(net, t, ds, n, tag, idx, tr, ft):
    lang = LANG[ds]
    anchor = anchorof(lang, tag)
    return prep(net, t, lang, ds, n, tag, idx, ft, tr, anchor)


def mkpatch(net, prog, gain, lang, tag, gate):
    p = material(net, prog, gain)
    if gate:
        p = add_gate(p, np.load(A / f"gate_{lang}_{tag}.npy"))
    return p


def folder(ds, n, tag, rep="main"):
    return A / "programs" / (tag + "_" + taskname(ds, n)) / rep


def savepatch(patch, md, target, name):
    target.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in patch.items()},
        str(target / (name + ".safetensors")),
    )
    dump(target / (name + ".json"), md)


def run(net, t, tag, ds, n, split):
    lang = LANG[ds]
    mm = ds in ["mosi", "sims"]
    tm = 0
    ix = labels(t, lang)
    tr = corpus(ds, "train", n)
    va = corpus(ds, split, n)
    idx = np.arange(len(tr["y"]))
    tt = tr["y"]
    ft = getfeat(ds, "train", tr, tm, tag, ["pre", "logits"])
    fv = getfeat(ds, split, va, tm, tag, ["pre", "logits"])
    G = np.load(A / f"gate_{lang}_{tag}.npy")
    Z = Ledger("program_" + tag, ds, n, split)
    av = avmatrix(va) if mm else None
    path = folder(ds, n, tag)
    diag = {}
    if split == "valid":
        pr = getprog(net, t, ds, n, tag, idx, tr, ft)
        path.mkdir(exist_ok=True, parents=True)
        np.savez(
            path / "directions.npz", **pr["ch"], center=pr["center"], write_axis=pr["v"]
        )
    else:
        with np.load(path / "directions.npz") as inputs:
            pr = {
                "ch": {k: inputs[k] for k in ("t", "a", "v") if k in inputs},
                "center": inputs["center"],
            }
    for i, key in enumerate(["t", "a", "v"] if mm else ["t"]):
        x = ft["pre"] if key == "t" else tr[key]
        xt = fv["pre"] if key == "t" else va[key]
        a = lin(x, pr["ch"][key])
        b = lin(xt, pr["ch"][key])
        for name, cuts in cutoffs(a, tt, n).items():
            Z.add("linear_" + key + "_" + name, logits1(b, cuts))
    if mm:
        # Independently useful AV-only controls, same features and labels.
        for modes in ["av", "ta", "tv", "tav"]:

            def combine(f, v):
                return sum(
                    lin(f["pre"] if c == "t" else v[c], pr["ch"][c]) for c in modes
                )

            a = combine(ft, tr)
            b = combine(fv, va)
            for name, cuts in cutoffs(a, tt, n).items():
                Z.add("linear_" + modes + "_" + name, logits1(b, cuts))
    for key, gg in variants(mm).items():
        for use_gate in (True, False):
            nm = ("G_" if use_gate else "P_") + key
            if split == "valid":
                patch = mkpatch(net, pr, gg, lang, tag, use_gate)
                with written(net, patch):
                    trscore = read_patch(
                        net, ix, ft["pre"], patch, avmatrix(tr) if mm else None
                    )
                idealtr = ideal(pr, gg, tr, ft)
                md = dict(
                    ds=ds,
                    n=n,
                    tag=tag,
                    name=nm,
                    gains=gg,
                    gate=use_gate,
                    position=pr["meta"]["pick"],
                    thresholds=cutoffs(trscore, tt, n),
                    external_cutoffs=cutoffs(idealtr, tt, n),
                    audio_dim=tr["a"].shape[1] if mm else 0,
                    vision_dim=tr["v"].shape[1] if mm else 0,
                    words=WORDS[lang],
                    template=PROMPTS[lang][0],
                )
                savepatch(patch, md, path, nm)
            else:
                patch = load_file(str(path / (nm + ".safetensors")))
                md = read(path / (nm + ".json"))
            with written(net, patch):
                m = read_patch(net, ix, fv["pre"], patch, av)
            idealva = ideal(pr, gg, va, fv)
            diag[nm] = dict(
                margin_corr=float(np.corrcoef(m, idealva)[0, 1]),
                mae=float(abs(idealva - m).mean()),
            )
            for mode, cuts in md["thresholds"].items():
                logits = logits1(m, cuts)
                Z.add(nm + "_" + mode, logits)
                ref = logits1(idealva, md["external_cutoffs"][mode])
                if use_gate:
                    Z.add("external_" + key + "_" + mode, ref)
                diag[nm]["agree_" + mode] = float(
                    np.mean(logits.argmax(1) == ref.argmax(1))
                )
            if split == "test" and use_gate and key in ("av05", "av10"):
                with written(net, patch):
                    for tactic in ("zeroA", "zeroV", "zeroAV", "shuffle"):
                        order = np.random.default_rng(381).permutation(len(av))
                        w = av.copy()
                        for mod in ["a", "v"]:
                            lo, hi = (
                                (0, md["audio_dim"])
                                if mod == "a"
                                else (md["audio_dim"], av.shape[1])
                            )
                            if tactic == "shuffle":
                                w[:, lo:hi] = av[order, lo:hi]
                            elif mod.upper() in tactic:
                                w[:, lo:hi] = tr[mod].mean(0)
                        m2 = read_patch(net, ix, fv["pre"], patch, w)
                        for mode, cuts in md["thresholds"].items():
                            Z.add(nm + "_" + mode + "_" + tactic, logits1(m2, cuts))
    s = Z.done()
    dump(str(Z.stem) + "_diag.json", diag)
    keys = [
        "linear_t",
        "G_erase",
        "G_text05",
        "G_text1",
        "G_text2",
        "G_text4",
        "G_text8",
        "G_opposite",
    ]
    if mm:
        keys += ["G_A", "G_V", "G_av025", "G_av05", "G_av10", "G_av20", "linear_av"]
    print(
        ds,
        n,
        tag,
        "band/prior mf%",
        " ".join(
            k.replace("G_", "")
            + "="
            + "/".join(
                str(round(s[k + "_" + c]["mf"] * 100, 1)) for c in ("band", "prior")
            )
            for k in keys
        ),
        "corr",
        round(diag["G_text2"]["margin_corr"], 4),
        flush=True,
    )


if __name__ == "__main__":
    split = "test" if "--final" in sys.argv else "valid"
    if split == "test":
        check_lock()
    for lang in ["en", "zh"]:
        net, t = fresh(lang)
        for tag in ["base", "H"]:
            with edited(net, specify(lang)["both_full"] if tag == "H" else []):
                for ds, n in TASKS:
                    if LANG[ds] == lang:
                        run(net, t, tag, ds, n, split)
        del net, t
