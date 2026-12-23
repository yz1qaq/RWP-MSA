"""Controlled suffix substitution. The three Chinese label words and the entire test set stay fixed."""

from program5 import *
from scipy.linalg import norm

SUFFIXES = {
    "P0": "。总的来说，我觉得很[MASK]。",
    "P2": "。我给的是[MASK]评。",
    "Grade": "。评价等级（差、中、好）：[MASK]。",
}


def compare(a, name, arm, ops):
    out = OUT / "prompts" / name / arm
    y = a.te["y"]
    ok = a.ok
    n = len(y)
    ext = m.external(a)
    raw = a.fe["logits"]
    z = m.all_scores(a, ops, "dedicated")
    if name == "P0":
        prev = load(ofile("sims2", "dedicated_ridge"))
        assert all(np.array_equal(z[k], prev[k]) for k in z)
        assert all(
            np.array_equal(ext[k], load(ofile("sims2", "external"))[k]) for k in ext
        )
    test = rawcheck(a, ops, z, "dedicated", out)
    z = units(z, "dedicated")
    save(out / "scores.npz", **z)
    save(out / "external.npz", **ext)
    r = z["full"][0]
    ideal = {k: r - (ext["full"][0] - ext[k][0]) for k in AX}
    pre = dresp(z["full"])
    before = np.sqrt(np.mean(pre[:, ok] ** 2, axis=(0, 1)))
    identifiable = bool((before > 0).all())
    if identifiable:
        effects = diagnostic(z, y, ok, z["full"], ideal)
    else:
        # A closed gate can make an entire response exactly zero. Do not define 0/0 as success.
        effects = {}
        for j, k in enumerate(AX):
            post = dresp(z[k])
            dif = post - pre
            dif[:, :, j] = post[:, :, j]
            err = np.sqrt(np.mean(dif[:, ok] ** 2, axis=(0, 1)))
            miss = pred(z[k][0]) != pred(ideal[k])
            effects[k] = dict(
                action=k,
                E="",
                target="",
                collateral="",
                disagreements=miss.sum(),
                gap=100 * miss.mean(),
                **{
                    a: 100 * err[i] / before[i] if before[i] > 0 else ""
                    for i, a in enumerate(AX)
                }
            )
    for k in AX:
        post = dresp(z[k])
        effects[k].update(
            {
                "post_rms_" + a: v
                for a, v in zip(AX, np.sqrt(np.mean(post[:, ok] ** 2, axis=(0, 1))))
            }
        )
    gate = a.fe["pre"] @ a.M["G"][:-1] + a.M["G"][-1]
    md = dict(
        suffix=name,
        fit=arm,
        identified=identifiable,
        **{"pre_rms_" + a: v for a, v in zip(AX, before)}
    )
    q = dict(
        **md,
        n=n,
        neutral=int((y == 1).sum()),
        nonpositive=(gate <= 0).sum(),
        below_half=(gate < 0.5).sum(),
        mean_gate=gate.mean(),
        median_gate=np.median(gate),
        q05_gate=np.quantile(gate, 0.05),
        max_E=max(x["E"] for x in effects.values()),
        ideal_diff=sum(x["disagreements"] for x in effects.values()),
        vp_E=effects["VP"]["E"],
        external_diff=(pred(r) != pred(ext["full"][0])).sum(),
        raw_neutral=int((pred(raw) == 1).sum()),
        raw_neutral_score=np.mean(raw[:, 1] - 0.5 * (raw[:, 0] + raw[:, 2]))
    )
    for k, lo in [
        ("raw", raw),
        ("ext", ext["full"][0]),
        ("te", ext["text"]),
        ("text", z["text"]),
        ("full", r),
    ]:
        q.update({k + "_" + fld: v for fld, v in quick(y, lo).items()})
    save(out / "labels.npz", y=y, idx=a.te["idx"], raw=raw, gate=gate)
    print(
        name,
        arm,
        [
            (k, round(float(q[k]), 3) if q[k] != "" else "undefined")
            for k in [
                "raw_f1",
                "raw_U_rec",
                "raw_neutral",
                "nonpositive",
                "mean_gate",
                "ext_f1",
                "full_f1",
                "full_acc",
                "max_E",
                "ideal_diff",
            ]
        ],
        now(),
    )
    return (
        q,
        [dict(**md, **row) for row in effects.values()],
        [dict(**md, **w) for w in test],
    )


@torch.inference_mode()
def main():
    eg.guards()
    a = data("sims2")
    results = []
    res = []
    aud = []
    Y = a.tr["y"]
    assert (
        m.n.PROMPTS["zh"][0] == SUFFIXES["P0"]
        and m.n.PROMPTS["zh"][2] == SUFFIXES["P2"]
    )
    assert m.n.WORDS["zh"] == ["差", "中", "好"]
    ref = P3 / a.key / "dedicated_ridge"
    base = {
        k: load_file(str(ref / (k + ".safetensors")))
        for k in ["full", "A", "V", "text"] + AX
    }
    for name, suffix in SUFFIXES.items():
        m.n.PROMPTS["zh"][0] = suffix
        t = a.t
        assert t.encode(suffix, add_special_tokens=False).count(t.mask_token_id) == 1
        if name == "P0":
            b = a
        else:
            f = {}
            for kind, split in [("ft", a.tr), ("fe", a.te)]:
                g = m.n.feats(a.net, t, "zh", split["text"], temp=0, features=True)
                f[kind] = dict(pre=g["pre"], logits=g["logits"])
                save(
                    CACHE / "prompts" / name / (kind + ".npz"),
                    idx=split["idx"],
                    **f[kind]
                )
            b = SimpleNamespace(**{**vars(a), **f})
        q, d, e = compare(b, name, "original" if name == "P0" else "fixed", base)
        results.append(q)
        res += d
        aud += e
        if name == "P0":
            continue
        folder = PATCH / "prompts" / name
        M, diag = m.pe.fit_components(b.net, t, b.lang, 3, b.tr, b.ft, "tav")
        M = m.ad.routed_mat(M, b.net, b.tr, b.ft, 3, "tav")
        # Parallel linear solvers can differ at the 14th decimal. Reuse the exact archived coefficients.
        for ch in "av":
            miss = float(abs(M[ch] - a.M[ch]).max())
            assert miss < 1e-10 and np.array_equal(
                M[ch].astype("f4"), a.M[ch].astype("f4")
            )
            diag[ch + "_rounding"] = miss
            M[ch] = a.M[ch]
        b.M = M
        save(folder / "rule.npz", **M)
        record(
            folder / "config.json",
            dict(text=suffix, words=m.n.WORDS["zh"], ids=a.ix, probe=diag),
        )
        ops = patchset(b, "dedicated", folder)
        q, d, e = compare(b, name, "refit", ops)
        results.append(q)
        res += d
        aud += e
        assert m.parameter_sha(b.net) == b.state
    m.n.PROMPTS["zh"][0] = SUFFIXES["P0"]
    tab5("prompt_decisions", results)
    tab5("prompt_responses", res)
    tab5("prompt_native", aud)
    by, w = draw5(a.te["group"], "prompt")
    V = {}
    for row in results:
        name, arm = row["suffix"], row["fit"]
        u = OUT / "prompts" / name / arm
        for which, scr in {
            "initial": load(u / "labels.npz")["raw"],
            "internal": load(u / "scores.npz")["full"][0],
            "external": load(u / "external.npz")["full"][0],
        }.items():
            v, b, c = per_metrics(by, w, a.te["y"], pred(scr))
            V[name, arm, which] = v, b
    ci5 = []
    for (name, arm, which), (val, draw) in V.items():
        if name == "P0":
            continue
        for u in [("P0", "original")] + (
            [(name, "fixed")] if arm == "refit" and which != "initial" else []
        ):
            r, e = V[u[0], u[1], which]
            data1 = dict(
                suffix=name, setting=arm, model=which, control=u[0] + "_" + u[1]
            )
            for metric in ("f1", "acc", "U_rec"):
                data1.update(
                    bounds(metric, val[metric] - r[metric], draw[metric] - e[metric])
                )
            ci5.append(data1)
    tab5("prompt_differences", ci5)


if __name__ == "__main__":
    main()
