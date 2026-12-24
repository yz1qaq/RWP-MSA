"""Recompute the two native response errors directly from local class logits.

Requires a completed native run and NumPy. This implementation uses integer
contrast coefficients, direct differences and group sums. It imports neither
the model nor the fitting and scoring modules. Only aggregate counts and
intervals are printed. Run on the compute host where the arrays are stored.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DRAWS = 5000
SEED = 20261224
MEASURES = ("fit", "rp", "rn", "worst", "leak_p", "leak_n")
PROFILES = ("joint", "rewrite-joint")
REFERENCES = ("gray", "noimage")


def coordinates(scores):
    """Offsets cancel. Separate normalizations also cancel the two axis scales."""
    a = np.asarray(scores, dtype=np.float64)
    assert a.ndim == 2 and a.shape[1] == 3 and np.isfinite(a).all()
    neg, neu, pos = a.T
    return np.stack((pos - neg, 2 * neu - neg - pos), axis=1)


def terms(base, reference, edit, rp, rn):
    assert len({z.shape for z in (base, reference, edit, rp, rn)}) == 1
    target = coordinates(np.subtract(reference, base, dtype=np.float64))
    actual = coordinates(np.subtract(edit, base, dtype=np.float64))
    fit = coordinates(np.subtract(edit, reference, dtype=np.float64))
    # Restoring polarity (P) should return P to baseline and preserve edited N.
    # Restoring neutrality (N) should preserve edited P and return N to baseline.
    p = coordinates(np.subtract(rp, base, dtype=np.float64))
    p[:, 1] -= actual[:, 1]
    n = coordinates(np.subtract(rn, base, dtype=np.float64))
    n[:, 0] -= actual[:, 0]
    return np.column_stack((target, actual, fit, p, n)) ** 2


def scores(totals):
    """Each row gives a point estimate or one group bootstrap replicate."""
    a = np.asarray(totals, dtype=np.float64)
    assert (
        a.ndim == 2 and a.shape[1] == 10 and np.all(np.isfinite(a)) and np.min(a) >= 0
    )
    target, actual, fit, p, n = np.split(a, 5, axis=1)
    if np.any(target <= 0) or np.any(actual <= 0):
        raise ValueError("No signal on one of the required axes")

    def both(x, d):
        return 100 * np.sqrt((x[:, 0] / d[:, 0] + x[:, 1] / d[:, 1]) / 2)

    rp = both(p, actual)
    rn = both(n, actual)
    return np.column_stack(
        (
            both(fit, target),
            rp,
            rn,
            np.maximum(rp, rn),
            100 * np.sqrt(p[:, 1] / actual[:, 1]),
            100 * np.sqrt(n[:, 0] / actual[:, 0]),
        )
    )


def aggregate(squares, group):
    ids, inv = np.unique(group, return_inverse=True)
    inv = inv.reshape(-1)
    assert len(squares) == len(inv) and squares.shape[1] == 10
    return np.column_stack(
        [np.bincount(inv, weights=x, minlength=len(ids)) for x in squares.T]
    )


def intervals(matrix):
    assert matrix.shape == (DRAWS + 1, len(MEASURES))
    return {
        key: [float(v[0]), *np.percentile(v[1:], [2.5, 97.5]).tolist()]
        for key, v in zip(MEASURES, matrix.T)
    }


def captured(work, mode, ids):
    files = sorted((work / "caches" / mode / "test").glob("*.npz"))
    assert len(files) == 256
    data = []
    for batch, path in enumerate(files):
        with np.load(path, allow_pickle=False) as d:
            ix = ids[16 * batch : 16 * (batch + 1)]
            np.testing.assert_array_equal(d["idx"], ix)
            values = d["y"]
            assert values.shape == (len(ix), 3)
            data.append(values)
    return np.concatenate(data)


def load_run(work, folder, key, ids):
    with np.load(
        work / "caches/actual" / folder / (key + ".npz"), allow_pickle=False
    ) as d:
        np.testing.assert_array_equal(d["idx"], ids)
        assert d["y"].shape == (len(ids), 3)
        return {k: d[k] for k in ("y", "top", "digest")}


def arms(mode):
    if mode == "joint":
        return [
            name + str(count)
            for name in ("distinct", "joint", "random")
            for count in (16, 64, 256)
        ]
    return ["distinct64", "joint64"]


def grouped_sums(work):
    with np.load(work / "data/index.npz", allow_pickle=False) as data:
        ids = np.flatnonzero(data["split"] == "test")
        groups = data["grp"][ids]
        assert len(ids) == 4088 and len(np.unique(groups)) == 3497
    sums = {}
    checks = 0
    for mode in PROFILES:
        original = load_run(work, Path(mode), "original", ids)
        np.testing.assert_array_equal(captured(work, mode, ids), original["y"])
        assert len(original["digest"]) == 256
        for reference in REFERENCES:
            ref = captured(
                work, ("" if mode == "joint" else "rewrite-") + reference, ids
            )
            for name in arms(mode):
                folder = Path(mode) / reference / name
                full, p, n, restored = [
                    load_run(work, folder, k, ids)
                    for k in ("all", "rp", "rn", "restored")
                ]
                for field in ("digest", "top", "y"):
                    np.testing.assert_array_equal(restored[field], original[field])
                checks += len(restored["digest"])
                s = terms(original["y"], ref, full["y"], p["y"], n["y"])
                sums[(mode, reference, name)] = aggregate(s, groups)
    return sums, checks


def check(work):
    if not (work / "done/grid").is_file():
        raise ValueError("Complete the native profile first")
    series, checks = grouped_sums(work)
    assert len(series) == 22 and checks == 5632
    total = np.column_stack(list(series.values()))
    rng = np.random.default_rng(SEED)
    n = len(total)
    sampled = [total.sum(axis=0, keepdims=True)]
    for _ in range(DRAWS // 100):
        counts = rng.multinomial(n, np.full(n, 1 / n), size=100)
        sampled.append(counts.astype(np.float64) @ total)
    curves = {
        k: scores(s)
        for k, s in zip(series, np.split(np.vstack(sampled), len(series), axis=1))
    }
    max_error = 0.0
    verified = 0
    paired = {}
    for mode in PROFILES:
        for reference in REFERENCES:
            key = mode + "_" + reference
            saved = json.loads(
                (work / "results" / ("effect_direct_" + key + ".json")).read_text()
            )
            assert saved["direct"] and saved["n"] == 4088 and saved["groups"] == n
            assert saved["draws"] == DRAWS and saved["seed"] == SEED
            assert set(saved["rows"]) == set(arms(mode))
            single = {name: curves[(mode, reference, name)] for name in arms(mode)}
            single["joint_minus_separate"] = single["joint64"] - single["distinct64"]
            assert set(single) == set(saved["intervals"])
            for arm, curve in single.items():
                result = intervals(curve)
                assert set(result) == set(saved["intervals"][arm])
                for measure, row in result.items():
                    ref = saved["intervals"][arm][measure]
                    np.testing.assert_allclose(row, ref, rtol=0, atol=1e-8)
                    max_error = max(
                        max_error, float(np.abs(np.subtract(row, ref)).max())
                    )
                    if arm in saved["rows"] and measure in ("fit", "rp", "rn"):
                        np.testing.assert_allclose(
                            row[0], saved["rows"][arm][measure], rtol=0, atol=1e-8
                        )
                    verified += 1
                if arm == "joint_minus_separate":
                    paired[key] = {k: result[k] for k in ("fit", "worst")}
    assert verified == 156
    return {
        "configurations": len(series),
        "test_posts": 4088,
        "groups": n,
        "draws": DRAWS,
        "aligned_rollback_batches": checks,
        "point_and_interval_checks": verified,
        "max_abs_difference_pp": max_error,
        "paired_joint_minus_separate": paired,
    }


if __name__ == "__main__":
    if not __debug__ or sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10+ with assertions enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    print(
        json.dumps(
            check(args.work.resolve(strict=True)),
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    )
