"""Paired image exchange at fixed text. The swap uses no scores or labels."""

import json
from pathlib import Path

import numpy as np

SEED = 20261224
DRAWS = 5000
ARMS = ["distinct64", "joint64"]
REFS = ["gray", "noimage"]
TAGS = ["all", "rp", "rn"]


def pairs(groups):
    _, reprs = np.unique(groups, return_index=True)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(reprs)
    return order[: (len(order) // 2) * 2].reshape(-1, 2)


def mapping(groups):
    ij = pairs(groups)
    donors = np.arange(len(groups))
    donors[ij] = ij[:, ::-1]
    assert np.array_equal(donors[donors], np.arange(len(groups)))
    assert np.all(groups[ij[:, 0]] != groups[ij[:, 1]])
    return ij, donors


def contrasts(y):
    n, m, p = y.astype(np.float64).T
    # Subtract before scaling, so a tie remains exact.
    return np.column_stack([p - n, 2 * m - p - n])


def changes(y, swapped, ij):
    # Each normalized error, correlation and sign is invariant to the axis scaling.
    return contrasts(y[ij.ravel()] - swapped[ij.ravel()])


def moments(base, full, rp, rn, draws=DRAWS):
    """Compare dF with 0, then each dR with the corresponding axis of dB and the other of dF."""
    assert base.shape == full.shape == rp.shape == rn.shape
    assert base.shape[0] % 2 == 0 and base.shape[1] == 2
    n = len(base) // 2

    def mixed(j):
        c = full.copy()
        c[:, j] = base[:, j]
        return c

    errors = np.stack([base, full, rp - mixed(0), rn - mixed(1)], axis=1) ** 2
    data = errors.reshape(n, 2, 8).sum(axis=1)
    rng = np.random.default_rng(SEED)
    vals = [data.sum(axis=0, keepdims=True)]
    for start in range(0, draws, 100):
        w = rng.multinomial(n, [1 / n] * n, size=min(100, draws - start))
        vals.append(w.astype(float) @ data)
    numer = np.vstack(vals).reshape(-1, 4, 2)
    assert np.all(numer[:, 0] > 0)
    e = numer[:, 1:] / numer[:, :1]
    score = 100 * np.sqrt(e.mean(axis=2))
    return score, 100 * np.sqrt(e[0])


def interval(x):
    return [float(x[0]), *np.percentile(x[1:], [2.5, 97.5]).tolist()]


def compare(base, full, rp, rn):
    scores, axis = moments(base, full, rp, rn)
    result = {
        k: dict(score=interval(scores[:, i]), axes=axis[i].tolist())
        for i, k in enumerate(["remaining", "partialP", "partialN"])
    }
    result["worst"] = interval(scores[:, 1:].max(1))
    for j, label in enumerate(["P", "N"]):
        y = base[:, j]
        nz = y != 0
        v = {}
        for name, x in [
            ("program", (base - full)[:, j]),
            ("partial", ([rp, rn][j] - full)[:, j]),
        ]:
            v[name] = dict(
                n=int(nz.sum()),
                same=int(((np.sign(x) == np.sign(y)) & nz).sum()),
                zeros=int((x == 0).sum()),
                correlation=float(np.corrcoef(x, y)[0, 1]),
            )
        result[label] = v
    return result, scores


def summarize():
    path = Path("caches/exchange")
    orig = Path("caches/actual/joint")
    z = np.load("data/index.npz")
    idx = np.flatnonzero(z["split"] == "test")
    ij, donor = mapping(z["grp"][idx])
    assert len(ij) == 1748 and len(idx) == 4088
    unchanged = donor == np.arange(len(idx))
    checks = {}

    def read(exchange, raw, key):
        a = np.load(path / (exchange + ".npz"))
        b = np.load(orig / (raw + ".npz"))
        assert np.array_equal(a["donor"], idx[donor])
        assert np.array_equal(a["idx"], idx) and np.array_equal(b["idx"], idx)
        matches = np.flatnonzero(unchanged)
        diff = a["y"][matches] != b["y"][matches]
        checks[key] = dict(
            label_logit_gaps=int(diff.sum()),
            decision_gaps=int(
                np.sum(a["y"][matches].argmax(1) != b["y"][matches].argmax(1))
            ),
        )
        return changes(b["y"], a["y"], ij)

    base = read("original", "original", "original")
    a = np.load(path / "original.npz")
    b = np.load(path / "back.npz")
    assert all(np.array_equal(a[k], b[k]) for k in a.files)
    out = dict(
        pairs=len(ij),
        changed_posts=2 * len(ij),
        unchanged=int(unchanged.sum()),
        draws=DRAWS,
        seed=SEED,
        matched_rollback_batches=int(len(a["digest"])),
        control=checks,
        rows={},
        paired={},
    )
    raw = {}
    for ref in REFS:
        for arm in ARMS:
            key = ref + "_" + arm
            states = [
                read(key + "_" + tag, ref + "/" + arm + "/" + tag, key + "_" + tag)
                for tag in TAGS
            ]
            out["rows"][key], raw[key] = compare(base, *states)
        p = raw[ref + "_distinct64"]
        q = raw[ref + "_joint64"]
        out["paired"][ref + "_joint_minus_separate"] = dict(
            remaining=interval(q[:, 0] - p[:, 0]),
            worst=interval(q[:, 1:].max(1) - p[:, 1:].max(1)),
        )
    Path("results/exchange.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for name, result in out["rows"].items():
        print(
            name,
            *(
                round(result[k]["score"][0], 3)
                for k in ("remaining", "partialP", "partialN")
            ),
        )


if __name__ == "__main__":
    summarize()
