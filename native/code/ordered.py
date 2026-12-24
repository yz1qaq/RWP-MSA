"""Order two photos by votes on their original posts. No label is assigned to a synthetic post."""

import json
from pathlib import Path

import numpy as np
from exchange_stats import ARMS, DRAWS, REFS, SEED, contrasts, interval, mapping


def targets(votes, pairs, condition):
    v = votes[pairs]
    valid = np.isin(v, (-1, 0, 1)).all(axis=1)
    if condition == "opposite":
        valid &= (v[:, 0] * v[:, 1]) == -1
    elif condition == "neutrality":
        v = (v == 0).astype(int)
    elif condition != "polarity":
        raise ValueError(condition)
    ok = valid & (v[:, 0] != v[:, 1])
    order = np.sign(v[ok] - v[ok, ::-1])
    assert np.all(order[:, 0] * order[:, 1] == -1)
    return ok, order


def evaluate(views, order, draws=DRAWS):
    n = len(order)
    assert n > 0 and order.shape == (n, 2)
    named = {}
    counts = {}
    for name, diff in views.items():
        assert diff.shape == order.shape and np.isfinite(diff).all()
        score = (np.sign(diff) == order).sum(axis=1)
        named[name] = score
        counts[name] = dict(
            matches=int(score.sum()),
            both=int((score == 2).sum()),
            neither=int((score == 0).sum()),
            ties=int((diff == 0).sum()),
        )
    rng = np.random.default_rng(SEED)
    x = np.stack(list(named.values()), axis=1)
    values = [x.sum(axis=0, keepdims=True)]
    for start in range(0, draws, 128):
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=min(draws - start, 128))
        values.append(w @ x)
    rates = np.vstack(values) * (50.0 / n)
    scores = dict(zip(named, rates.T))
    for name, items in scores.items():
        counts[name]["rate"] = interval(items)
    return counts, scores


def compare(original, states, votes, ij, condition):
    keep, order = targets(votes, ij, condition)
    j = int(condition == "neutrality")
    views = {"original": original[keep, :, j]}
    for key, row in states.items():
        f = row["all"][keep, :, j]
        r = row[("rp", "rn")[j]][keep, :, j]
        views[key + "/full"] = f
        views[key + "/program"] = views["original"] - f
        views[key + "/restored"] = r - f
    counts, scores = evaluate(views, order)
    diffs = {
        arm: interval(
            scores["gray_" + arm + "/restored"] - scores["noimage_" + arm + "/restored"]
        )
        for arm in ARMS
    }
    versus = {
        key: interval(scores[key + "/restored"] - scores["original"]) for key in states
    }
    return dict(
        pairs=len(order),
        rates=counts,
        gray_minus_noimage=diffs,
        restored_minus_original=versus,
    )


def main():
    data = np.load("data/index.npz")
    idx = np.flatnonzero(data["split"] == "test")
    ij, donor = mapping(data["grp"][idx])
    votes = data["humanV"][idx].astype(int)
    assert np.array_equal(votes, data["humanV"][idx])
    assert len(ij) == 1748 and len(idx) == 4088

    def read(key, relative):
        a = np.load(Path("caches/actual/joint") / (relative + ".npz"))
        z = np.load(Path("caches/exchange") / (key + ".npz"))
        assert np.array_equal(idx, a["idx"]) and np.array_equal(idx, z["idx"])
        assert np.array_equal(z["donor"], idx[donor])
        delta = contrasts(a["y"].astype(float)) - contrasts(z["y"].astype(float))
        return delta[ij]

    base = read("original", "original")
    states = {}
    for ref in REFS:
        for arm in ARMS:
            key = ref + "_" + arm
            states[key] = {
                k: read(key + "_" + k, f"{ref}/{arm}/{k}") for k in ("all", "rp", "rn")
            }
    result = dict(draws=DRAWS, seed=SEED, pairs=len(ij))
    for name in ("polarity", "opposite", "neutrality"):
        z = compare(base, states, votes, ij, name)
        result[name] = z
        keys = ["original", "gray_distinct64/restored", "noimage_distinct64/restored"]
        print(name, z["pairs"], *[round(z["rates"][k]["rate"][0], 2) for k in keys])
    Path("results/image_order.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
