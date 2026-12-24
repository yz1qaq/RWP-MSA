"""Pair video bootstrap for the three seeded temporal controls versus the fixed program."""

import json
import sys
from pathlib import Path

import numpy as np

SEEDS = (17, 31, 47)


def load(task, seed, folds):
    records = []
    for f in folds:
        name = f"{task}-{seed}" if f is None else f"cv{f}-{task}-{seed}"
        d = dict(np.load(Path("caches/temporal") / name / "test.npz"))
        records.append(d)
    return {k: np.concatenate([d[k] for d in records]) for k in d}


def evaluate(y, preds, weights):
    codes = y[None] * 3 + preds
    C = np.eye(9)[codes].transpose(1, 0, 2).reshape(len(y), -1)
    cm = (weights @ C).reshape(len(weights), len(preds), 3, 3)
    tp = cm.diagonal(axis1=-2, axis2=-1)
    f1 = (200 * tp / np.maximum(1, cm.sum(-2) + cm.sum(-1))).mean(-1)
    acc = 100 * tp.sum(-1) / cm.sum((-2, -1))
    return np.stack([f1, acc], -1)


def run(root, key):
    cv = key != "sims2"
    folds = range(5) if cv else [None]
    z = load("tav", 17, folds)
    y = z["y"]
    control = []
    for task in ("t", "tav"):
        for seed in SEEDS:
            h = load(task, seed, folds)
            for field in ("idx", "y", "grp"):
                assert np.array_equal(z[field], h[field])
            control.append(h["logits"].argmax(-1))
    ps = []
    for f in folds:
        path = root / key / str(f or 0) / "test"
        j = np.load(path / "test.npz")
        target = np.load(path / "dedicated.npz")
        ps.append(
            (j["idx"], j["y"], target["full"][0].argmax(1), target["text"].argmax(1))
        )
    ids, y0, program, ptext = map(np.concatenate, zip(*ps))
    assert np.array_equal(y, y0) and np.array_equal(ids, z["idx"])
    preds = np.stack(control + [program, ptext])
    grp, idx = np.unique(z["grp"], return_inverse=True)
    rng = np.random.default_rng(20261224)
    batches = [evaluate(y, preds, np.ones((1, len(y))))]
    for _ in range(50):
        m = rng.multinomial(len(grp), [1 / len(grp)] * len(grp), size=100)
        batches.append(evaluate(y, preds, m[:, idx].astype(float)))
    sc = np.concatenate(batches)
    avg = {
        "seqText": sc[:, :3].mean(1),
        "seqFull": sc[:, 3:6].mean(1),
        "program": sc[:, 6],
        "programText": sc[:, 7],
    }
    pairs = {
        "seq_gain": avg["seqFull"] - avg["seqText"],
        "program_gain": avg["program"] - avg["programText"],
        "seq_minus_program": avg["seqFull"] - avg["program"],
    }
    row = {
        "n": len(y),
        "videos": len(grp),
        "rows": sc[0].tolist(),
        "averages": {k: v[0].tolist() for k, v in avg.items()},
        "changes": {
            k: [v[0].tolist(), np.quantile(v[1:], [0.025, 0.975], axis=0).T.tolist()]
            for k, v in pairs.items()
        },
    }
    print(key, row["averages"], row["changes"]["seq_minus_program"], flush=True)
    np.savez("caches/temporal/bootstrap-" + key + ".npz", scores=sc)
    Path("results/sequence-" + key + ".json").write_text(
        json.dumps(row, indent=2) + "\n"
    )


if __name__ == "__main__":
    for k in sys.argv[2:]:
        run(Path(sys.argv[1]), k)
