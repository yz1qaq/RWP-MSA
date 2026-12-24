"""Paired duplicate-group summaries of the native intervention.
A quantity called an 'error' in the JSON is a percentage unless it is a count.
"""

import argparse
from pathlib import Path

import numpy as np
from direction import polarity
from fit import dump
from mathops import B, rms, score

DRAWS = 5000
SEED = 20261224


def classify(c, y, mask):
    j = np.argmax(c @ B.T, axis=1)[mask]
    return measure(j, y[mask] + 1)


def measure(p, t):
    n = np.bincount(t * 3 + p, minlength=9).reshape(3, 3)
    f = 200 * n.diagonal() / np.maximum(n.sum(0) + n.sum(1), 1)
    return dict(
        n=int(n.sum()),
        acc=float((p == t).mean() * 100),
        macro=float(f.mean()),
        cm=n.tolist(),
    )


def axes(A, D):
    return 100 * rms(A) / rms(D)


def parts(full, origin, edited, j):
    t = full.copy()
    t[:, j] = origin[:, j]
    return edited - t


def sign_effect(delta, human, opp):
    # The effect is joint minus reference. Zero is recorded separately.
    s = -np.sign(delta)
    use = opp & (human != 0) & (np.abs(human) <= 1)
    return {
        "n": int(use.sum()),
        "match": int((use & (s == human)).sum()),
        "tie": int((use & (s == 0)).sum()),
    }


def metrics(z, original, ref, full0, P0, N0):
    # Resolve sign ties in label space before any irrational scaling.
    target_p = polarity(ref) - polarity(original)
    edited_p = polarity(full0) - polarity(original)
    orig = original @ B
    ref = ref @ B
    delta = ref - orig
    full, P, N = [a @ B for a in [full0, P0, N0]]
    actual = full - orig
    dp = parts(full, orig, P, 0)
    dn = parts(full, orig, N, 1)
    out = dict(
        fit=100 * score(delta, actual),
        fit_axes=axes(actual - delta, delta),
        fit_corr=[np.corrcoef(delta[:, j], actual[:, j])[0, 1] for j in [0, 1]],
        target_rms=rms(delta),
        change_rms=rms(actual),
        rp=100 * score(np.zeros_like(actual) + actual, actual - dp),
        rn=100 * score(actual, actual - dn),
        rp_axes=axes(dp, actual),
        rn_axes=axes(dn, actual),
        original_to_reference_polarity=sign_effect(
            target_p, z["humanV"], z["opposite"]
        ),
        edited_polarity=sign_effect(edited_p, z["humanV"], z["opposite"]),
    )
    equal = np.sign(target_p) == np.sign(edited_p)
    nz = target_p != 0
    out["same_direction"] = dict(
        n=int(nz.sum()),
        match=int(equal[nz].sum()),
        ref_zero=int((~nz).sum()),
        program_zero=int((edited_p == 0).sum()),
    )
    for label, y in (
        ("base", original),
        ("ref", z["reference_logits"]),
        ("full", full0),
        ("restoreP", P0),
        ("restoreN", N0),
    ):
        # For exact ties the logits in native ordering, not reprojected logits, are authoritative.
        p = y.argmax(1)
        proxy = z["proxy"]
        conflict = z["opposite"]
        out[label] = dict(
            proxy=measure(p[proxy], z["reg"][proxy].astype(int) + 1),
            changed_vs_base=int(np.sum(p != original.argmax(1))),
            conflict_text=int(np.sum(conflict & (p == z["humanT"] + 1))),
            conflict_visual=int(np.sum(conflict & (p == z["humanV"] + 1))),
            conflict_other=int(np.sum(conflict & (p == 1))),
            match_reference=int(np.sum(p == z["reference_logits"].argmax(1))),
            ties=int(((y == y.max(-1, keepdims=True)).sum(1) > 1).sum()),
        )
    # Compare a real held-out hybrid target against the chosen physical operation.
    for j, h in [(0, P), (1, N)]:
        err = parts(ref, orig, h, j)
        out["hybrid_" + str(j)] = 100 * np.sqrt(np.mean((err / rms(delta)) ** 2))
    raw = dict(
        target=delta * delta,
        change=actual * actual,
        err=(actual - delta) ** 2,
        P=dp**2,
        N=dn**2,
    )
    return out, raw


def draws(raw, groups):
    keys = list(raw)
    fields = ["target", "change", "err", "P", "N"]
    a = np.concatenate([raw[k][g] for k in keys for g in fields], axis=1)
    ids, inv = np.unique(groups, return_inverse=True)
    group = np.zeros((len(ids), a.shape[1]))
    np.add.at(group, inv, a)
    rng = np.random.default_rng(SEED)
    blocks = [group.sum(0, keepdims=True)]
    for i in range(0, DRAWS, 100):
        w = rng.multinomial(len(ids), [1 / len(ids)] * len(ids), size=100)
        blocks.append(w.astype(float) @ group)
    moments = np.vstack(blocks).reshape(DRAWS + 1, len(keys), len(fields), 2)

    def metric(x, y):
        return 100 * np.sqrt((x / y).mean(-1))

    res = {}
    for ix, k in enumerate(keys):
        target, change, error, p, n = np.moveaxis(moments[:, ix], 1, 0)
        fp = metric(p, change)
        fn = metric(n, change)
        res[k] = {
            "fit": metric(error, target),
            "rp": fp,
            "rn": fn,
            "worst": np.maximum(fp, fn),
            "leak_p": 100 * np.sqrt(p[:, 1] / change[:, 1]),
            "leak_n": 100 * np.sqrt(n[:, 0] / change[:, 0]),
        }
    if "distinct64" in res and "joint64" in res:
        res["joint_minus_separate"] = {
            m: res["joint64"][m] - res["distinct64"][m] for m in res["joint64"]
        }
    return {
        k: {
            m: [float(v[0]), *np.quantile(v[1:], [0.025, 0.975]).tolist()]
            for m, v in item.items()
        }
        for k, item in res.items()
    }


def main(args):
    for ref in args.references:
        partial = {}
        table = {}
        for arm in args.arms:
            s = Path("caches/suffix") / args.mode / ref / (arm + ".npz")
            z = dict(np.load(s))
            idx = z["idx"]
            meta = {
                k: a[idx]
                for k, a in dict(np.load("data/index.npz")).items()
                if k in {"grp", "split", "proxy", "opposite", "reg", "humanT", "humanV"}
            }
            assert (meta["split"] == "test").all() and len(idx) == 4088
            meta["reference_logits"] = z["target"]
            b = z["base"]
            conditions = [z[q] for q in ("all", "rp", "rn")]
            if args.direct:
                folder = Path("caches/actual") / args.mode
                real = [
                    dict(np.load(v))
                    for v in [folder / "original.npz"]
                    + [
                        folder / ref / arm / (name + ".npz")
                        for name in ("all", "rp", "rn", "restored")
                    ]
                ]
                assert all(np.array_equal(i["idx"], idx) for i in real)
                assert np.array_equal(real[0]["digest"], real[-1]["digest"])
                b = real[0]["y"]
                observed = [r["y"] for r in real[1:-1]]
                diff = [
                    int((y.argmax(1) != r.argmax(1)).sum())
                    for y, r in zip(conditions, observed)
                ]
                conditions = observed
            item, raw = metrics(meta, b, z["target"], *conditions)
            if args.direct:
                item["decision_differences_vs_suffix"] = diff
                item["differences_vs_capture"] = int(np.sum(b != z["reported"]))
                item["top_token_shifts"] = [
                    int(np.sum(real[0]["top"] != x["top"])) for x in real[1:]
                ]
                assert item["differences_vs_capture"] == 0
            target = (z["target"] - b) @ B
            item.update(
                external=100 * score(target, z["ext"]),
                mean=100 * score(target, z["mean"]),
                none=100.0,
                real_fit=100 * score(target, z["real_all"] - z["real"]),
                reference_proxy_gain=[
                    item["ref"]["proxy"][name] - item["base"]["proxy"][name]
                    for name in ("macro", "acc")
                ],
            )
            table[arm] = item
            partial[arm] = raw
            print(
                ref,
                arm,
                *[round(item[k], 3) for k in ("fit", "rp", "rn", "external", "mean")],
                flush=True,
            )
        intervals = draws(partial, meta["grp"])
        for arm, record in table.items():
            for field in ("fit", "rp", "rn"):
                assert np.isclose(intervals[arm][field][0], record[field])
        obj = dict(
            reference=ref,
            question=args.mode,
            direct=args.direct,
            draws=DRAWS,
            groups=len(np.unique(meta["grp"])),
            seed=SEED,
            n=len(idx),
            rows=table,
            intervals=intervals,
        )
        dump(
            "results/effect_"
            + ("direct_" if args.direct else "suffix_")
            + args.mode
            + "_"
            + ref
            + ".json",
            obj,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--direct", action="store_true")
    p.add_argument("--mode", choices=["joint", "rewrite-joint"], default="joint")
    p.add_argument("--references", nargs="+", default=["gray", "noimage"])
    p.add_argument("--arms", nargs="+", default=["distinct64", "joint64"])
    main(p.parse_args())
