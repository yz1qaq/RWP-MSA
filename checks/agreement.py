"""Rescore the external and programmed decisions together, preserving the original draw order."""

import numpy as np

from .paired import seed


def measures(counts):
    tp = counts.diagonal(axis1=-2, axis2=-1)
    macro = (200 * tp / np.maximum(1, counts.sum(-1) + counts.sum(-2))).mean(-1)
    acc = 100 * tp.sum(-1) / counts.sum((-2, -1))
    return np.stack([macro, acc], axis=-1)


def bootstrap(y, decisions, group, n, random_seed):
    groups, which = np.unique(group, return_inverse=True)
    count = len(groups)
    cm = np.zeros((count, len(decisions), n * n), dtype="f8")
    for j, pred in enumerate(decisions):
        np.add.at(cm[:, j], (which.reshape(-1), n * y + pred), 1)
    assert np.all(cm.sum((0, 2)) == len(y))
    point = measures(cm.sum(0).reshape(-1, n, n))
    gen = np.random.default_rng(random_seed)
    draws = []
    for start in range(0, 10000, 128):
        w = gen.multinomial(
            count, np.full(count, 1.0 / count), size=min(128, 10000 - start)
        )
        samples = w @ cm.reshape(count, -1)
        draws.append(measures(samples.reshape(len(w), len(decisions), n, n)))
    return point, np.concatenate(draws)


def effects(point, draws):
    assert draws.shape == (10000, 2)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        key + suffix: float(z)
        for i, key in enumerate(("f1", "acc"))
        for suffix, z in (("", point[i]), ("_lo", lo[i]), ("_hi", hi[i]))
    }


def readout(task, y, group, scores):
    """Return paired comparisons, fusion scores and gains for one label space."""
    n = int(task[-1])
    multi = task[:-1] in ("mosi", "sims", "mosei")
    names = ["external_R", "R"]
    if multi:
        names += ["external_Rav0.5", "Rav0.5"]
    z = np.stack([scores[key] for key in names]).astype("f8")
    assert z.shape == (len(names), len(y), n) and np.isfinite(z).all()
    decisions = z.argmax(-1)
    random_seed = seed("WSP_R1|four|" + task)
    base = {
        "task": task,
        "n": len(y),
        "groups": len(np.unique(group)),
        "seed": random_seed,
    }
    point, draws = bootstrap(y, decisions, group, n, random_seed)
    # The programmed logits target four times the external scores on the contrast axes.
    axes = (
        [np.array([-1, 1])]
        if n == 2
        else [np.array([-1, 0, 1]), np.array([-1, 2, -1]) / np.sqrt(3)]
    )
    basis = (np.array(axes) / np.sqrt(2)).T
    comparisons = []
    raw = []
    gains = []
    for j in range(0, len(names), 2):
        error = (z[j + 1] - 4 * z[j]) @ basis
        comparisons.append(
            dict(
                **base,
                mode="T" if j == 0 else "AV",
                external=point[j, 0],
                internal=point[j + 1, 0],
                **effects(point[j + 1] - point[j], draws[:, j + 1] - draws[:, j]),
                agree=100 * np.mean(decisions[j] == decisions[j + 1]),
                mae=np.abs(error).mean()
            )
        )
    if multi:
        for condition, (f1, acc) in zip(("ET", "IT", "EAV", "IAV"), point):
            raw.append(
                {
                    "task": task,
                    "condition": condition,
                    "n": len(y),
                    "f1": f1,
                    "acc": acc,
                }
            )
        # D is the internal fusion gain minus the external fusion gain on the same resample.
        for key, v in (
            ("external", [-1, 0, 1, 0]),
            ("internal", [0, -1, 0, 1]),
            ("D", [1, -1, -1, 1]),
        ):
            gains.append(
                dict(
                    **base,
                    contrast=key,
                    **effects(v @ point, np.einsum("i,bij->bj", v, draws))
                )
            )
    return comparisons, raw, gains
