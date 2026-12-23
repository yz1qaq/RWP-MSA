"""Same fixed last-layer R design for the independent, larger English benchmark."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "extensions"))
from ext import *


def mainpath(ds, n):
    assert ds == "mosei"
    return EE / "core" / taskname(ds, n)


import predict


def fit_core(net, t, n, tr, ft):
    p = mainpath("mosei", n)
    p.mkdir(parents=True, exist_ok=True)
    allrows = ext_data("mosei", "train", 3)
    X = getfeat("mosei", "train", allrows, keys=["pre", "logits"])
    ix = centerall("mosei", len(allrows["ix"]))
    B = basis(n)
    slots, V, meta = synthesize_axis(net, t, "en", n, X["pre"][ix])
    old = matfit(X["pre"], select(X["logits"], n) @ B, 0.05)
    G = np.load(A / "gate_en_base.npy")
    mat = dict(slots=slots, V=V, B=B, G=G, old=old)
    for ordinal_mode in [False, True]:
        w = train_channels("mosi", n, tr, ft, np.arange(len(tr["y"])), ordinal_mode)
        for k, z in w.items():
            mat[("O" if ordinal_mode else "R") + k] = z
    np.savez(p / "teacher.npz", **mat)
    dump(p / "axis.json", meta)
    return mat


def exports(net, t, pa, n, k, sp, z, scores):
    leaf = MO / "models" / (f"mosei{n}_" + k)
    mm = "av" in k
    if sp == "valid":
        leaf.mkdir(exist_ok=True, parents=True)
        with written(net, pa):
            net.save_pretrained(leaf, safe_serialization=True)
        t.save_pretrained(leaf)
        meta = dict(
            dataset="mosei",
            classes=n,
            template=PROMPTS["en"][0],
            mask_ids=native_ids(t, "en", n),
            multimodal=mm,
            a_dim=z["a"].shape[1],
            v_dim=z["v"].shape[1],
            class_names=(
                ["negative", "neutral", "positive"]
                if n == 3
                else ["negative", "positive"]
            ),
            variant=k,
        )
        dump(leaf / "sentiment.json", meta)
        if mm:
            save_file(
                {key: pa[key] for key in ["avRows", "positions"]},
                str(leaf / "av.safetensors"),
            )
    chk, tt, md, aux = predict.load(leaf, DEVICE)
    orig = dict(net.named_parameters())
    diff = {
        name: int((q != orig[name]).sum())
        for name, q in chk.named_parameters()
        if not torch.equal(q, orig[name])
    }
    assert sum(diff.values()) == 2 * (n - 1) * 1537
    got = np.zeros_like(scores)
    av = avmatrix(z) if mm else None
    for ii, xx, m, pos in enc(tt, z["text"], "en", 0, bs=48):
        got[ii] = (
            predict.forward(chk, xx, m, pos, md, aux, av[ii] if mm else None)
            .cpu()
            .numpy()
        )
    mx = float(abs(got - scores).max())
    neq = int((got.argmax(1) != scores.argmax(1)).sum())
    assert mx < 0.004 and neq == 0
    return dict(
        n=len(z["y"]),
        max_logit_discrepancy=mx,
        changed_predictions=neq,
        changed=diff,
        extra_av=int(aux["avRows"].numel()) if aux else 0,
        sha256=sha(leaf / "model.safetensors"),
    )


def run(net, t, sp, n):
    mode = "mosei"
    folder = mainpath(mode, n)
    train = ext_data(mode, "train", n)
    ft = getfeat(mode, "train", train, keys=["pre", "logits"])
    L = ExtLedger("replication", mode, n, sp)
    v = L.z
    hold = getfeat(mode, sp, v, keys=["pre", "logits"])
    x = hold["pre"]
    if sp == "valid":
        mat = fit_core(net, t, n, train, ft)
    else:
        mat = dict(np.load(folder / "teacher.npz"))
    ix = native_ids(t, "en", n)
    z = avmatrix(v)
    mu = avmatrix(train).mean(0)
    L.add("unedited", select(hold["logits"], n))
    allz = ext_data(mode, "train", 3)
    u = getfeat(mode, "train", allz, keys=["logits"])["logits"]
    ii = centerall(mode, len(u))
    L.add("ord0", ordinal(standardized(hold["logits"], moment(u, ii)), n))
    L.add("center0", select(hold["logits"] - u[ii].mean(0), n))
    qa = {}
    for name, opt in variants_n(True).items():
        if name not in ("R", "O", "Rav0.5", "Oav0.5", "Rnogate", "Rneg", "Rraw"):
            continue
        T, pa = recipe(mat, name, opt)
        loc = folder / (name + ".safetensors")
        if sp == "valid":
            save_file(pa, str(loc))
        else:
            frozen = load_file(str(loc))
            for f in pa:
                assert torch.allclose(pa[f], frozen[f], rtol=1e-5, atol=1e-6)
            pa = frozen
        with written(net, pa):
            L.add(name, score_native(net, ix, x, pa, z))
            if name == "Rav0.5":
                for how in ["no_a", "no_v", "no_av", "shuffle"]:
                    a = z.copy()
                    d = v["a"].shape[1]
                    if how in ("no_a", "no_av"):
                        a[:, :d] = mu[:d]
                    if how in ("no_v", "no_av"):
                        a[:, d:] = mu[d:]
                    if how == "shuffle":
                        a = a[np.random.default_rng(637).permutation(len(z))]
                    L.add(name + "_" + how, score_native(net, ix, x, pa, a))
        if name in ("R", "O", "Rav0.5", "Oav0.5"):
            L.add("external_" + name, target_score(T, v, hold))
        if name in ("R", "Rav0.5"):
            qa[name] = exports(net, t, pa, n, name, sp, v, L.scores[name])
    s = L.done()
    dump(str(L.stem) + "_qa.json", qa)
    print(
        "mosei",
        n,
        sp,
        [(k, round(v["mf"] * 100, 2), round(v["acc"] * 100, 2)) for k, v in s.items()],
        flush=True,
    )


if __name__ == "__main__":
    sp = "test" if "--final" in sys.argv else "valid"
    gatecheck("mosei", sp)
    net, t = fresh("en")
    for n in [2, 3]:
        run(net, t, sp, n)
