"""Reconstruct sign decisions and all 499 null counts for each displayed row.

Uses archived pre-softmax scores and the responses saved after the original
reassignments. No training, new shuffles, or sampling of new observations.
Only aggregate records leave this process.
"""

import json
import os
from pathlib import Path

import numpy as np

F = Path(os.environ["F"])
R = Path(os.environ["R"]) / "outputs"
Z = Path(os.environ["Z"]) / "outputs" / "cv"
checks = F / "checks"
tab = json.loads((checks / "ratings.json").read_text())
report = {"rows": {}, "transitions": {}}


def load(p, *keys):
    with np.load(p, allow_pickle=False) as db:
        return {k: db[k] for k in keys}


def masked(path, cue, *, face=False, fold=False, whole=False):
    keep = ["idx", "group", "human" + cue, "shuffle"]
    meta = load(path / "meta.npz", *keep, "block" if face else "humanT")
    labels = meta["human" + cue]
    include = (np.abs(labels) <= 1.0001) & (labels != 0)
    if not face:
        include &= labels * meta["humanT"] < 0
    target = np.sign(labels[include])
    order = meta["shuffle"]
    assert order.shape == (499, len(labels))
    assert order.min() >= 0 and order.max() < len(labels)
    strata = meta["block" if face else "group"]
    assert (strata[order] == strata[None, :]).all()
    name = "dedicated_initial" if whole else "dedicated_ridge"
    basename = "dedicated" if fold else name
    with np.load(path / (basename + ".npz"), allow_pickle=False) as scores:

        def vec(k):
            x = scores[k]
            return (x[0] if x.ndim == 3 else x).astype(np.float64)

        if whole:
            other = "A" if cue == "V" else "V"
            change = ((vec("full") - vec(other)) + (vec(cue) - vec("text"))) / 2
        else:
            change = vec("full") - vec(cue + "P")
    # Only a sign is needed. Positive scale factors and basis length cancel.
    polarity = np.sign((change[:, 2] - change[:, 0])[include])
    if fold:
        assert not whole
        values = load(path / ("perm_" + cue + ".npz"), "direct")["direct"]
    else:
        kind = "shapley" if whole else "direct"
        perm = load(path / (name + "_perm_" + cue + ".npz"), kind, "order")
        assert np.array_equal(perm["order"], order)
        values = perm[kind][:, :, 0]
    assert np.isfinite(values).all() and values.shape == order.shape
    return dict(
        ids=meta["idx"][include],
        groups=meta["group"][include],
        target=target,
        polarity=polarity,
        null=(np.sign(values[:, include]) == target[None, :]).T,
    )


def measure(key, inputs, reference, full_draws):
    if len(inputs) > 1:
        groups = [set(x["groups"].tolist()) for x in inputs]
        for i, g in enumerate(groups):
            assert all(not g.intersection(h) for h in groups[:i])
    d = {k: np.concatenate([x[k] for x in inputs]) for k in inputs[0]}
    outcome = d["polarity"] == d["target"]
    n, hits = int(len(outcome)), int(outcome.sum())
    count = d["null"].sum(axis=0)
    rates = 100 * count / n
    ng = len(np.unique(d["groups"]))
    assert n == len(np.unique(d["ids"]))
    assert (hits, n, ng) == (reference["hits"], reference["n"], reference["groups"])
    assert count.shape == (499,)
    assert np.allclose(rates, full_draws, rtol=0, atol=1e-10)
    p = (1 + int((count >= hits).sum())) / 500
    assert np.isclose(p, reference["p"], rtol=0, atol=1e-12)
    assert abs(float(rates.mean()) - reference["mean"]) < 1e-10
    r = dict(
        hits=hits,
        n=n,
        groups=ng,
        zero_sign=int((d["polarity"] == 0).sum()),
        permutation_hits=count.tolist(),
        p=p,
    )
    for tag, sign in (("pos", 1), ("neg", -1)):
        use = d["target"] == sign
        r[tag] = dict(count=int(use.sum()), correct=int(outcome[use].sum()))
        if tag in reference:
            assert r[tag] == reference[tag]
    report["rows"][key] = r
    print(key, hits, n, ng, round(rates.mean(), 5), p)


def original(ds, cue, whole, reference, tag):
    path = R / ds
    face = ds == "crema"
    d = masked(path, cue, face=face, whole=whole)
    scope = "nonneutral" if face else "opposite_text"
    effect = "shap_initial" if whole else "direct_ridge"
    key = cue + "_" + effect + "_" + scope
    hist = load(path / "human_effects.npz", key, "perm_" + key)
    assert np.array_equal(d["target"] == d["polarity"], hist[key])
    measure(tag, [d], reference, hist["perm_" + key])
    return d


def main():
    for cue in "VA":
        a = original("sims2", cue, True, tab["figure"][cue], "fig6_" + cue)
        b = original(
            "sims2", cue, False, tab["table"]["standard"][cue], "standard_" + cue
        )
        for k in ("ids", "groups", "target"):
            assert np.array_equal(a[k], b[k])
        x = a["target"] == a["polarity"]
        y = b["target"] == b["polarity"]
        changed = a["polarity"] != b["polarity"]
        report["transitions"][cue] = dict(
            both=int((x & y).sum()),
            neither=int((~x & ~y).sum()),
            whole_only=int((x & ~y).sum()),
            pair_only=int((~x & y).sum()),
            changed_sign=int(changed.sum()),
            positive_changes=int((changed & (a["target"] > 0)).sum()),
            negative_changes=int((changed & (a["target"] < 0)).sum()),
        )
        for task, short in (("sims2_group5", "all"), ("sims2_new5", "new")):
            root = Z / task
            d = [masked(root / str(f), cue, fold=True) for f in range(5)]
            k = cue + "_direct_opposite"
            measure(
                short + "_" + cue,
                d,
                tab["table"][short][cue],
                load(root / "cue_nulls.npz", k)[k],
            )
    original("crema", "V", False, tab["face"], "crema_V")
    assert len(report["rows"]) == 9
    print(report["transitions"])
    dst = checks / "ratings_replay.json"
    new = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if dst.exists():
        assert dst.read_text() == new
    else:
        with dst.open("x", encoding="utf8") as f:
            f.write(new)
    print("PASS. Nine sign tests and 4,491 permutation counts checked.")


if __name__ == "__main__":
    main()
