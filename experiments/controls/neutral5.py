"""Separate the pooled cue weight from a two-bias neutral calibration in the original compact model."""

from program5 import *
from sklearn.model_selection import GroupKFold

KW = {"mosi": [0.5, 0.1], "sims": [0.5, 1.0], "mosei": [0.5]}
WANT = {"mosi": [52.54, 52.61], "sims": [63.58, 65.12], "mosei": [60.71]}


def old_data(key):
    net, t, lang, ix = m.pe.prepare(key)
    fingerprint = m.parameter_sha(net)
    n = m.n
    tr, te = [n.corpus(key, s, 3) for s in ("train", "test")]
    for z in (tr, te):
        z["idx"] = z["ix"]
        z["group"] = factor(z["grp"])
    ft, fe = [
        n.getfeat(key, s, z, tag="base", keys=["pre", "logits"])
        for s, z in [("train", tr), ("test", te)]
    ]
    stage = "replication" if key == "mosei" else "native_base"
    old = load(ROOT / "results" / stage / "test" / (key + "3.npz"))
    assert np.array_equal(old["y"], te["y"])
    main = n.nativefolder(key, 3, "base")
    if key == "mosei":
        # The preregistered weight 0.5 is also emitted by the compact solve.
        main = ROOT / "artifacts/extra/core/mosei3"
        p = {0.5: load_file(str(main / "Rav0.5.safetensors"))}
    else:
        p = {
            w: load_file(str(main / ("Rav" + str(w) + ".safetensors"))) for w in KW[key]
        }
    ref = {w: old["scores"][list(old["methods"]).index("Rav" + str(w))] for w in p}

    return SimpleNamespace(
        key=key,
        net=net,
        t=t,
        lang=lang,
        ix=ix,
        state=fingerprint,
        tr=tr,
        te=te,
        ft=ft,
        fe=fe,
        ops=p,
        ref=ref,
    )


def calibration(a):
    tr, ft = a.tr, a.ft
    y, g = tr["y"], tr["group"]
    n = m.n
    classes = np.eye(3)[y]
    cols = dict(t=ft["pre"], a=tr["a"], v=tr["v"])
    cv = {k: np.zeros_like(classes) for k in cols}
    perm = np.full(len(y), -1)
    for f, (ii, jj) in enumerate(GroupKFold(5).split(y, groups=g)):
        assert not set(g[ii]) & set(g[jj])
        perm[jj] = f
        for k, inp in cols.items():
            M = n.matfit(inp[ii], classes[ii], 1.0, k != "t")
            if k != "t":
                M[-1] -= classes[ii].mean(0)
            cv[k][jj] = n.ev(inp[jj], M)
    ref = m.bi.oof(tr, ft, "tav")
    assert np.allclose(
        cv["t"] + 0.5 * (cv["a"] + cv["v"]), ref["external"], atol=1e-10, rtol=0
    )
    assert np.array_equal(perm, ref["fold"])
    save(
        PATCH / "neutral_match" / a.key / "training.npz",
        fold=perm,
        y=y,
        idx=tr["idx"],
        **cv
    )
    return {w: m.bi.qshift(cv["t"] + w * (cv["a"] + cv["v"]), y) for w in a.ops}


def evaluate(a):
    key = a.key
    y = a.te["y"]
    g = a.te["group"]
    offsets = calibration(a)
    values = {}
    rows = []
    pairs = []
    av = m.pe.extra(a.te, "tav")
    by, wt = draw5(g, key + "/neutral")
    bt = {}
    for j, (w, q0) in enumerate(offsets.items()):
        base = a.ops[w]
        for arm, q in [("fixed", 0.0), ("offset", q0)]:
            p = base if not q else m.bi.insert_two(base, 1, q * np.sqrt(2 / 3))
            stem = str(w) + "_" + arm
            store_patch(PATCH / "neutral_match" / key / (stem + ".safetensors"), p)
            # Match the original ledgers and the R1 coefficient recheck, all using a single batch.
            score = m.n.score_native
            with m.n.written(a.net, p):
                lo = score(a.net, a.ix, a.fe["pre"], p, av)
                sel, out = m.pe.direct(a.net, a.t, a.lang, a.ix, a.te, p, av, 32)
            assert abs(lo[sel] - out).max() < 0.005
            if arm == "fixed":
                assert np.array_equal(lo, a.ref[w]), (
                    key,
                    w,
                    np.max(abs(lo - a.ref[w])),
                )
                assert abs(quick(y, lo)["f1"] - WANT[key][j]) < 0.0051
            else:
                oldslots = slice(2, 4)
                reset = m.shallow(p)
                reset["b1"][oldslots] = base["b1"][oldslots]
                assert all(torch.equal(u, base[k]) for k, u in reset.items())
                with m.n.written(a.net, reset):
                    assert np.array_equal(
                        score(a.net, a.ix, a.fe["pre"], reset, av), a.ref[w]
                    )
            values[stem] = lo
            values[stem + "_audit"] = out
            main, d, c = per_metrics(by, wt, y, pred(lo))
            bt[stem] = (main, d)
            rows.append(
                dict(
                    dataset=key,
                    weight=w,
                    arm=arm,
                    q=q,
                    train=len(a.tr["y"]),
                    train_N=np.sum(a.tr["y"] == 1),
                    n=len(y),
                    neutral=np.sum(y == 1),
                    sources=len(set(g)),
                    **quick(y, lo),
                    **{k: v for k, v in main.items() if k in ("U_prec", "U_tp")},
                    n_audit=len(sel),
                    delta=abs(lo[sel] - out).max(),
                    changed=(pred(lo[sel]) != pred(out)).sum()
                )
            )
            print(
                key,
                w,
                arm,
                q,
                round(main["f1"], 2),
                round(main["acc"], 2),
                main["U_tp"],
                main["U_fp"],
                flush=True,
            )
    for k, (m1, b1) in bt.items():
        for b in {"0.5_fixed", k.split("_")[0] + "_fixed"}:
            if k == b:
                continue
            m2, b2 = bt[b]
            u = dict(dataset=key, arm=k, reference=b)
            for name in ("f1", "acc", "U_rec", "U_f1"):
                u.update(bounds(name, m1[name] - m2[name], b1[name] - b2[name]))
            pairs.append(u)
    save(
        OUT / "neutral_match" / key / "scores.npz",
        idx=a.te["idx"],
        y=y,
        group=g,
        audit_idx=sel,
        **values
    )
    assert m.parameter_sha(a.net) == a.state
    return rows, sorted(pairs, key=lambda u: (u["arm"], u["reference"]))


@torch.inference_mode()
def main():
    eg.guards()
    for line in (F5 / "protocol/neutral.lock").read_text().splitlines()[1:]:
        h, f = line.split()
        assert sha(F5 / f) == h
    rows = []
    pairs = []
    for k in KW:
        p, d = evaluate(old_data(k))
        rows += p
        pairs += d
    tab5("neutral_decisions", rows)
    tab5("neutral_changes", pairs)


if __name__ == "__main__":
    main()
