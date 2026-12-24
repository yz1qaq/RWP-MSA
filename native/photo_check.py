"""Independent check of the paired image audit from the raw votes and model outputs.
Checks the original pair order for exact bootstrap replay. Emits no case data.
"""

import argparse
import collections
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np


def paired_gap(a, b, weights):
    """Separate minus joint. One draw preserves both contexts of each pair."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = len(a)
    assert n > 0 and a.shape == b.shape == (n,)
    assert np.isin(a, [0, 1, 2]).all() and np.isin(b, [0, 1, 2]).all()
    assert weights.ndim == 2 and weights.shape[1] == n
    assert weights.dtype.kind in "iu" and (weights >= 0).all()
    assert (weights.sum(axis=1) == n).all()
    delta = a - b
    samples = weights @ delta * (50.0 / n)
    return {
        "gap_pp": float(delta.sum() * (50.0 / n)),
        "interval_pp": np.quantile(samples, [0.025, 0.975]).tolist(),
        "separate_matches": int(a.sum()),
        "joint_matches": int(b.sum()),
        "pairs_favoring_separate": int((delta > 0).sum()),
        "pairs_favoring_joint": int((delta < 0).sum()),
        "pairs_equal_count": int((delta == 0).sum()),
    }


def check(work, archive):
    result = work / "results"
    d = json.loads((result / "exchange.json").read_text())
    t = json.loads((result / "image_order.json").read_text())
    z = np.load(work / "data/index.npz", allow_pickle=False)
    ix = np.where(z["split"] == "test")[0]
    ids = z["ids"][ix].astype(int)
    groups = z["grp"][ix]
    votes = {}
    with (
        zipfile.ZipFile(archive) as source,
        source.open("MVSA/labelResultAll.txt") as raw,
    ):
        lines = csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig"), delimiter="\t")
        next(lines)
        for line in lines:
            if not line:
                continue
            image = [x.rsplit(",", 1)[1].strip() for x in line[1:]]
            assert len(image) == 3
            key, count = collections.Counter(image).most_common(1)[0]
            vote = (
                {"positive": 1, "negative": -1, "neutral": 0}[key] if count >= 2 else -9
            )
            votes[int(line[0])] = vote
    assert len(votes) == 19600
    ratings = np.asarray([votes[i] for i in ids])
    np.testing.assert_array_equal(ratings, z["humanV"][ix])
    original = np.load(work / "caches/exchange/original.npz")
    assert np.array_equal(original["idx"], ix)
    other = np.searchsorted(ix, original["donor"])
    assert np.array_equal(ix[other], original["donor"])
    assert np.array_equal(other[other], np.arange(len(ix)))
    left = np.where(other > np.arange(len(ix)))[0]
    assert len(left) == 1748
    pairs = np.column_stack((left, other[left]))
    assert len(set(groups[pairs.reshape(-1)])) == 3496
    unique = {}
    for i, g in enumerate(groups):
        unique.setdefault(g, i)
    assert all(i == unique[groups[i]] for i in pairs.reshape(-1))
    # Verify the membership and direction independently above. Recreate the documented
    # draw order only for the exact bootstrap check, since resampled positions use it.
    pair_members = {tuple(sorted(x)) for x in pairs}
    representatives = [unique[name] for name in sorted(unique)]
    by_draw = np.random.default_rng(t["seed"]).permutation(len(representatives))
    pairs = np.array([representatives[j] for j in by_draw[:-1]]).reshape(-1, 2)
    assert {tuple(sorted(x)) for x in pairs} == pair_members
    assert np.array_equal(pairs[:, 1], other[pairs[:, 0]])
    B = np.asarray([[-1, -1], [0, 2], [1, -1]], float)

    def diff(key, path):
        with (
            np.load(work / "caches/actual/joint" / (path + ".npz")) as base,
            np.load(work / "caches/exchange" / (key + ".npz")) as changed,
        ):
            assert np.array_equal(base["idx"], ix) and np.array_equal(
                changed["idx"], ix
            )
            assert np.array_equal(original["donor"], changed["donor"])
            actual = base["y"].astype(float) @ B
            alternative = changed["y"].astype(float) @ B
            assert np.array_equal(
                actual[other == np.arange(len(ix))],
                alternative[other == np.arange(len(ix))],
            )
            return actual[pairs] - alternative[pairs]

    def loss(y, b):
        return 100 * np.sqrt(
            np.mean(np.sum(y * y, axis=(0, 1)) / np.sum(b * b, axis=(0, 1)))
        )

    base = diff("original", "original")
    observed = {"original": base}
    for name, row in d["rows"].items():
        ref, arm = name.split("_")
        path = f"{ref}/{arm}/"
        total = diff(name + "_all", path + "all")
        u = diff(name + "_rp", path + "rp")
        v = diff(name + "_rn", path + "rn")
        z1 = base.copy()
        z1[:, :, 1] = total[:, :, 1]
        z2 = base.copy()
        z2[:, :, 0] = total[:, :, 0]
        vals = [loss(total, base), loss(u - z1, base), loss(v - z2, base)]
        np.testing.assert_allclose(
            vals,
            [row[n]["score"][0] for n in ("remaining", "partialP", "partialN")],
            rtol=1e-12,
        )
        a = np.stack((u[:, :, 0], v[:, :, 1]), axis=-1) - total
        for key, arr in [("full", total), ("program", base - total), ("restored", a)]:
            observed[name + "/" + key] = arr
    counts = {}
    for label in ("polarity", "opposite", "neutrality"):
        v = ratings[pairs]
        ok = np.all(v != -9, axis=-1) & (v[:, 0] != v[:, 1])
        if label == "opposite":
            ok &= np.abs(v[:, 0] - v[:, 1]) == 2
        if label == "neutrality":
            ok &= (v[:, 0] == 0) | (v[:, 1] == 0)
            v = (v == 0).astype(int)
        v = v[ok]
        n = len(v)
        assert n == t[label]["pairs"]
        direction = v[:, 0] > v[:, 1]
        stat = {}
        for name, array in observed.items():
            u = array[ok, :, int(label == "neutrality")]
            good = np.column_stack(
                (
                    np.where(direction, u[:, 0] > 0, u[:, 0] < 0),
                    np.where(direction, u[:, 1] < 0, u[:, 1] > 0),
                )
            )
            expected = t[label]["rates"][name]
            assert (
                good.sum() == expected["matches"]
                and good.all(axis=1).sum() == expected["both"]
            )
            assert (~good).all(axis=1).sum() == expected["neither"]
            assert (u == 0).sum() == expected["ties"]
            stat[name] = good.sum(axis=1).astype(float)
        gray = "gray_distinct64/restored"
        omission = "noimage_distinct64/restored"
        for name in (gray, omission):
            assert (
                abs(stat[name].mean() * 50 - t[label]["rates"][name]["rate"][0]) < 1e-10
            )
        weights = np.random.default_rng(t["seed"]).multinomial(
            n, [1 / n] * n, size=5000
        )
        for name in d["rows"]:
            key = name + "/restored"
            changes = weights @ (stat[key] - stat["original"]) * (50 / n)
            ci = np.quantile(changes, [0.025, 0.975])
            np.testing.assert_allclose(
                ci,
                t[label]["restored_minus_original"][name][1:],
                rtol=1e-10,
                atol=1e-10,
            )
        ties = {
            name: t[label]["rates"][name]["ties"]
            for name in ("original", gray, omission)
        }
        half_credit = (
            100
            * (
                stat[gray].sum()
                - stat["original"].sum()
                + 0.5 * (ties[gray] - ties["original"])
            )
            / (2 * n)
        )
        counts[label] = {
            "pairs": n,
            "methods": len(stat),
            "checked_intervals": 4,
            "half_tie_difference_pp": float(half_credit),
            "separate_minus_joint": {
                ref: paired_gap(
                    stat[ref + "_distinct64/restored"],
                    stat[ref + "_joint64/restored"],
                    weights,
                )
                for ref in ("gray", "noimage")
            },
        }
    return {
        "posts": len(ix),
        "pairs": len(pairs),
        "checked_states": len(observed),
        "order": counts,
    }


def main():
    if not __debug__:
        raise ValueError("Enable Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.work, args.archive), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
