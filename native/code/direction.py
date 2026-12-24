"""Diagnostic for the primary question. Only aggregate counts are saved."""

import json
from pathlib import Path

import numpy as np


def polarity(y):
    return y[:, 2].astype(np.float64) - y[:, 0].astype(np.float64)


def counts(mask, human, change):
    pred = np.sign(change)[mask]
    y = human[mask]
    pos = y == 1
    neg = y == -1
    hit = pred == y
    assert (pos | neg).all() and pos.any() and neg.any()
    return dict(
        n=mask.sum(),
        npos=pos.sum(),
        nneg=neg.sum(),
        zeros=(pred == 0).sum(),
        matches=hit.sum(),
        matchpos=hit[pos].sum(),
        matchneg=hit[neg].sum(),
        agreement=100 * hit.mean(),
        balanced=50 * (hit[pos].mean() + hit[neg].mean()),
        positive_control=100 * pos.mean(),
    )


def audit(folder, ref, arm, d, org):
    suffix = np.load(Path("caches/suffix/joint") / ref / (arm + ".npz"))
    path = folder / ref / arm
    full, partial = [np.load(path / (s + ".npz")) for s in ["all", "rp"]]
    idx = org["idx"]
    assert all(np.array_equal(idx, e["idx"]) for e in (full, partial, suffix))
    assert np.array_equal(org["y"], suffix["reported"])
    image = d["humanV"][idx]
    signed = np.abs(image) == 1
    target = polarity(org["y"]) - polarity(suffix["target"])
    fitted = polarity(org["y"]) - polarity(full["y"])
    restored = polarity(partial["y"]) - polarity(full["y"])
    rows = {}
    for domain, use in [("signed", signed), ("opposite", d["opposite"][idx])]:
        rows[domain] = {
            v: counts(use, image, x)
            for v, x in [
                ("original_minus_reference", target),
                ("original_minus_full", fitted),
                ("restoreP_minus_full", restored),
            ]
        }
    for name, a, b in [
        ("fit_reference", fitted, target),
        ("restore_fit", restored, fitted),
        ("restore_reference", restored, target),
    ]:
        sel = b != 0
        rows[name] = dict(
            n=sel.sum(),
            n_zero_target=(~sel).sum(),
            n_zero_predictor=(a == 0).sum(),
            same=((np.sign(a) == np.sign(b)) & sel).sum(),
        )
    return rows


if __name__ == "__main__":
    folder = Path("caches/actual/joint")
    org = np.load(folder / "original.npz")
    data = dict(np.load("data/index.npz"))
    assert np.array_equal(np.flatnonzero(data["split"] == "test"), org["idx"])
    assert len(org["idx"]) == 4088
    out = {
        ref: {a: audit(folder, ref, a, data, org) for a in ["distinct64", "joint64"]}
        for ref in ["gray", "noimage"]
    }
    path = Path("results/direction.json")
    path.write_text(
        json.dumps(out, default=lambda x: x.item(), indent=2, allow_nan=False) + "\n"
    )
    for ref, v in out.items():
        for a, q in v.items():
            print(
                ref,
                a,
                [
                    (k, round(s["agreement"], 2), round(s["balanced"], 2))
                    for k, s in q["signed"].items()
                ],
            )
