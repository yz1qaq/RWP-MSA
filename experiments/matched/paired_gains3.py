"""Exploratory paired difference in modality gains, calculated directly from frozen predictions.
Run with the matched outputs directory in the R environment variable.
Includes a leave-one-source-out range with the estimators held fixed. Requires NumPy 1.26.4.
"""

import csv
import hashlib
import io
import os
from pathlib import Path

import numpy as np


def sample_weights(key, g):
    seed = int(
        hashlib.sha256(("R3|boot/" + key + "/classification").encode()).hexdigest()[
            :16
        ],
        16,
    )
    rng = np.random.default_rng(seed)
    bs = rng.multinomial(g, np.full(g, 1 / g), size=5000)
    return np.vstack([np.ones((1, g)), bs, 1 - np.eye(g)])


def eval_batch(y, group, label, weights):
    cm_by_group = np.bincount(
        9 * group + y * 3 + label, minlength=weights.shape[1] * 9
    ).reshape(-1, 9)
    matrices = (weights @ cm_by_group).reshape(-1, 3, 3)
    true_positive = matrices.diagonal(axis1=1, axis2=2)
    fden = matrices.sum(1) + matrices.sum(2)
    mac = np.divide(true_positive * 2, fden, where=fden > 0, out=np.zeros_like(fden))
    return dict(
        acc=100 * true_positive.sum(1) / matrices.sum((1, 2)), f1=100 * mac.mean(1)
    )


def estimates(root, key):
    folder = root / "outputs" / key
    with np.load(folder / "meta.npz", allow_pickle=False) as meta:
        y = meta["y"].astype("int64")
        group = np.unique(meta["group"], return_inverse=True)[1].ravel()
    ng = int(group.max() + 1)
    w = sample_weights(key, ng)
    with (root / "tables" / key / "classification.csv").open(encoding="utf8") as f:
        saved = {row["state"]: row for row in csv.DictReader(f)}
    gain = {}
    for state in (
        "external",
        "dedicated_initial",
        "dedicated_ridge",
        "compact_ridge",
        "parallel_ridge",
    ):
        with np.load(folder / (state + ".npz"), allow_pickle=False) as p:
            full = eval_batch(y, group, p["full"][0].argmax(-1), w)
            text = eval_batch(y, group, p["text"].argmax(-1), w)
        for name in ("f1", "acc"):
            diff = full[name] - text[name]
            gain[state, name] = diff
            v = np.r_[diff[0], np.percentile(diff[1:5001], [2.5, 97.5])]
            ref = [
                float(saved[state]["gain_" + name + suffix])
                for suffix in ("", "_lo", "_hi")
            ]
            np.testing.assert_allclose(v, ref, rtol=0, atol=1e-10)
            if state == "external":
                continue
            control = gain["external", name]
            obs = diff - control
            lo, hi = np.quantile(obs[1:5001], [0.025, 0.975])
            yield dict(
                model=key,
                program=state,
                baseline="external",
                metric=name,
                n=len(y),
                groups=ng,
                full=full[name][0],
                text=text[name][0],
                gain=diff[0],
                external_gain=control[0],
                gain_diff=obs[0],
                paired_lo=lo,
                paired_hi=hi,
                draws=5000,
                min_gain_omit_group=min(diff[5001:]),
                max_gain_omit_group=max(diff[5001:]),
                min_diff_omit_group=min(obs[5001:]),
                max_diff_omit_group=max(obs[5001:]),
            )


if __name__ == "__main__":
    root = Path(os.environ["R"])
    out = root / "tables/paired_gains.csv"
    results = [
        row
        for key in (
            "sims2",
            "meld",
            "crema",
            "meld_distil",
            "meld_electra",
            "crema_distil",
            "crema_electra",
            "crema_transfer",
        )
        for row in estimates(root, key)
    ]
    with io.StringIO(newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
        content = f.getvalue()
    if out.exists():
        if out.read_text(encoding="utf8") != content:
            raise ValueError("Existing paired-gain table differs from this run.")
    else:
        with out.open("x", encoding="utf8", newline="") as f:
            f.write(content)
    print("Saved", len(results), "paired differences of differences")
