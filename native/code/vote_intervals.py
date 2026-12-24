"""Paired group intervals for a descriptive image-vote diagnostic on the primary question."""

import json
from pathlib import Path
import numpy as np
from direction import polarity

SEED = 20261224
DRAWS = 5000


def intervals(groups, y, effects):
    names = list(effects)
    signed = np.abs(y) == 1
    classes = np.column_stack([y == -1, y == 1])
    hits = np.column_stack([np.sign(effects[name]) == y for name in names])
    keys, inv = np.unique(groups, return_inverse=True)
    obs = np.concatenate([classes] + [v[:, None] * classes for v in hits.T], axis=1)
    bins = np.zeros((len(keys), obs.shape[1]))
    np.add.at(bins, inv, obs)
    rng = np.random.default_rng(SEED)
    draws = [bins.sum(axis=0, keepdims=True)]
    for i in range(0, DRAWS, 100):
        w = rng.multinomial(len(keys), [1 / len(keys)] * len(keys), size=100)
        draws.append(w.astype(float) @ bins)
    counts = np.concatenate(draws).reshape(DRAWS + 1, 1 + len(names), 2)
    assert counts[:, 0].min() > 0 and counts[0, 0].sum() == signed.sum()
    scores = 100 * (counts[:, 1:] / counts[:, :1]).mean(axis=2)

    def ci(x):
        return [float(x[0]), *np.percentile(x[1:], [2.5, 97.5]).tolist()]

    summary = {k: ci(x) for k, x in zip(names, scores.T)}
    for k in names:
        if k.startswith("gray/"):
            q = k.replace("gray/", "noimage/")
            summary[k.replace("gray/", "gray_minus_noimage/")] = ci(
                scores[:, names.index(k)] - scores[:, names.index(q)]
            )
    return dict(
        groups=len(keys),
        signed_groups=len(np.unique(groups[signed])),
        n=int(signed.sum()),
        draws=DRAWS,
        seed=SEED,
        balanced=summary,
    )


def main():
    base = Path("caches/actual/joint")
    original = np.load(base / "original.npz")
    ix = original["idx"]
    z = np.load("data/index.npz")
    assert np.array_equal(np.flatnonzero(z["split"] == "test"), ix)
    orig = polarity(original["y"])
    effects = {}
    trace = json.loads(Path("results/direction.json").read_text())
    for ref in ["gray", "noimage"]:
        data = np.load(Path("caches/suffix/joint") / ref / "distinct64.npz")
        assert np.array_equal(data["idx"], ix) and np.array_equal(
            data["reported"], original["y"]
        )
        effects[ref + "/reference"] = orig - polarity(data["target"])
        for arm in ["distinct64", "joint64"]:
            full, rp = [
                np.load(base / ref / arm / (name + ".npz")) for name in ("all", "rp")
            ]
            assert np.array_equal(full["idx"], ix) and np.array_equal(rp["idx"], ix)
            effects[ref + "/" + arm + "/full"] = orig - polarity(full["y"])
            effects[ref + "/" + arm + "/restoreP"] = polarity(rp["y"]) - polarity(
                full["y"]
            )
    result = intervals(z["grp"][ix], z["humanV"][ix], effects)
    for k in effects:
        ref, *rest = k.split("/")
        name = dict(
            full="original_minus_full",
            restoreP="restoreP_minus_full",
            reference="original_minus_reference",
        )[rest[-1]]
        arm = rest[0] if len(rest) == 2 else "distinct64"
        x = trace[ref][arm]["signed"][name]
        assert abs(x["balanced"] - result["balanced"][k][0]) < 1e-10
    Path("results/vote_intervals.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["balanced"]["gray_minus_noimage/distinct64/restoreP"])


if __name__ == "__main__":
    main()
