"""Locked paired contrasts. Scores and bounds are in percentage points.
Exchange predictions for whole source videos. For independent examples compress identical (label, A, B) triples.
"""

import hashlib
import numpy as np

B = 10000
S = 19999


def mean_f(a, k):
    z = a.reshape((-1, k, k))
    diag = z.diagonal(axis1=1, axis2=2)
    return np.mean(2 * diag / np.maximum(1, z.sum(-1) + z.sum(-2)), axis=1)


def seed(label):
    return int(hashlib.sha256(label.encode()).hexdigest()[:8], 16)


def paired(y, a, b, grp, k, which, nb=B, ns=S):
    # a is the reference and b the alternative.
    rng = np.random.default_rng(seed(which))
    g, ind = np.unique(grp, return_inverse=True)
    if len(g) == len(y):
        cells, count = np.unique(np.column_stack((y, a, b)), axis=0, return_counts=True)
        v, h1, h2 = cells.T
        CA = np.eye(k * k)[v * k + h1]
        CB = np.eye(k * k)[v * k + h2]
    else:
        count = np.ones(len(g), dtype=np.int64)
        CA = np.zeros((len(g), k * k))
        CB = np.zeros_like(CA)
        np.add.at(CA, (ind, y * k + a), 1)
        np.add.at(CB, (ind, y * k + b), 1)
    A0 = count @ CA
    B0 = count @ CB
    f0 = mean_f(A0, k)[0]
    f1 = mean_f(B0, k)[0]
    d = f1 - f0
    cold = sum((a == y) & (b != y))
    hot = sum((b == y) & (a != y))
    # Cluster resampling with replacement equals a multinomial over group indices.
    draws = []
    acc_draws = []
    a0 = np.trace(A0.reshape(k, k)) / len(y)
    a1 = np.trace(B0.reshape(k, k)) / len(y)
    da = a1 - a0
    hits = np.eye(k).ravel()
    acc_effect = (CB - CA) @ hits
    group_size = CA.sum(1)
    for j in range(0, nb, 1000):
        W = rng.multinomial(len(g), count / count.sum(), size=min(1000, nb - j))
        draws.append(mean_f(W @ CB, k) - mean_f(W @ CA, k))
        acc_draws.append((W @ acc_effect) / (W @ group_size))
    draws = np.concatenate(draws)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    # Swap predictions for a random half in expectation. Add one for Monte Carlo uncertainty.
    extreme = 0
    ex_acc = 0
    lo_acc, hi_acc = np.quantile(np.concatenate(acc_draws), [0.025, 0.975])
    for j in range(0, ns, 1000):
        W = rng.binomial(count, 0.5, size=(min(1000, ns - j), len(count)))
        move = W @ (CB - CA)
        z = mean_f(B0 - move, k) - mean_f(A0 + move, k)
        extreme += int((abs(z) >= abs(d) - 1e-12).sum())
        accz = da - 2 * (move @ hits) / len(y)
        ex_acc += int((abs(accz) >= abs(da) - 1e-12).sum())
    return dict(
        n=len(y),
        groups=len(g),
        unit="video" if len(g) < len(y) else "example",
        before=f0 * 100,
        after=f1 * 100,
        acc_before=a0 * 100,
        acc_after=a1 * 100,
        acc_delta_pp=da * 100,
        acc_lo=lo_acc * 100,
        acc_hi=hi_acc * 100,
        p_acc=(1 + ex_acc) / (ns + 1),
        p_joint=(1 + max(extreme, ex_acc)) / (ns + 1),
        dual_gain=bool(d > 0 and da > 0),
        delta_pp=d * 100,
        lower_pp=lo * 100,
        upper_pp=hi * 100,
        p_randomization=(1 + extreme) / (ns + 1),
        n_bootstrap=nb,
        n_exchange=ns,
        disagreement=int((a != b).sum()),
        wrong_to_right=int(hot),
        right_to_wrong=int(cold),
        seed=seed(which),
    )


def holm(rows):
    prev = 0.0
    for j, r in enumerate(sorted(rows, key=lambda z: z["p_randomization"])):
        prev = max(prev, (len(rows) - j) * r["p_randomization"])
        r["p_holm"] = min(1.0, prev)


def joint(rows):
    prev = 0
    for j, r in enumerate(sorted(rows, key=lambda z: z["p_joint"])):
        prev = max(prev, (len(rows) - j) * r["p_joint"])
        r["p_joint_holm"] = min(1.0, prev)
        r["supported"] = bool(
            r["dual_gain"]
            and r["lower_pp"] > 0
            and r["acc_lo"] > 0
            and r["p_joint_holm"] < 0.05
        )
