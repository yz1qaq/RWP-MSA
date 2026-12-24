"""Real-arithmetic calculations. Bound is on the projected linear model only."""

import numpy as np
from scipy.optimize import minimize

B = np.array(
    [
        [-1 / np.sqrt(2), -1 / np.sqrt(6)],
        [0.0, 2 / np.sqrt(6)],
        [1 / np.sqrt(2), -1 / np.sqrt(6)],
    ]
)


def rms(y, axis=0):
    return np.sqrt(np.mean(np.square(y), axis=axis))


def score(y, yhat):
    return float(np.sqrt(np.mean(((y - yhat) / rms(y)) ** 2)))


def change_matrix(X, beta):
    """Columns correspond to single whole-column contributions, axes normalized separately."""
    y = X @ beta
    norms = np.linalg.norm(y, axis=0)
    assert np.min(norms) > 1.0e-12
    a = X * (beta[:, 0] / norms[0])
    b = X * (beta[:, 1] / norms[1])
    C = np.vstack([a, b]) / np.sqrt(2)
    t = np.r_[y[:, 0] / norms[0], np.zeros(len(y))] / np.sqrt(2)
    return C, t


def relax(X, beta, certificate=True):
    """Minimize ||t-Cm|| on the unit box. Any dual vector gives a valid lower bound."""
    C, t = change_matrix(X, beta)
    G = C.T @ C
    d = C.T @ t
    n = len(d)

    def fun(x):
        v = G @ x - d
        return x @ (v - d) + t @ t, 2 * v

    result = minimize(
        fun,
        x0=np.full(n, 0.5),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 1.0)] * n,
        options={"ftol": 1e-15, "maxiter": 5000, "gtol": 1e-11},
    )
    r = t - C @ result.x
    err = np.linalg.norm(r)
    u = r / max(1e-18, err)
    # Distance to the relaxed zonotope is bounded below even for an imprecise optimizer.
    dual = max(0.0, t @ u - np.maximum(0.0, C.T @ u).sum()) if certificate else None
    if certificate:
        assert dual < err + 1e-8
    return dict(lower=dual, box=err, iterations=int(result.nit), fraction=result.x)


def assign(X, beta, seed=20261224):
    """Validation-only, unrestricted subset sizes. Complementary masks serve the two axes."""
    fit = relax(X, beta)
    C, t = change_matrix(X, beta)
    G = C.T @ C
    d = C.T @ t
    diag = G.diagonal()
    n = G.shape[0]
    rng = np.random.default_rng(seed)
    bestloss = np.inf
    f = fit.pop("fraction")
    local = beta / rms(X @ beta)
    starts = [
        np.abs(local[:, 0]) >= np.abs(local[:, 1]),
        np.arange(n) % 2 == 0,
        np.ones(n, bool),
        np.zeros(n, bool),
    ]
    starts.extend(f > x for x in np.arange(1, 20) / 20)
    starts.extend((rng.random(n) < f) for _ in range(20))
    starts.extend(rng.random(n) < 0.5 for _ in range(20))
    for mask in starts:
        a = mask.astype(float)
        v = G @ a - d
        for _ in range(50 * n):
            step = 1 - 2 * a
            dz = diag + 2 * step * v
            j = np.argmin(dz)
            if dz[j] > -1e-14:
                break
            v += step[j] * G[:, j]
            a[j] += step[j]
        loss = np.linalg.norm(t - C @ a)
        if loss < bestloss:
            bestloss = loss
            best = a.astype(bool)
    assert bestloss >= fit["lower"] - 1e-7
    return best, dict(**fit, mask_error=bestloss, kp=int(best.sum()))


def mask_score(X, beta, restore_p):
    C, t = change_matrix(X, beta)
    return float(np.linalg.norm(t - C @ restore_p))


def estimate(X, Y, penalty):
    """Noncentered ridge; pretrained activations and existing output matrix have no free bias."""
    G = X.T @ X
    return np.linalg.solve(G + penalty * len(X) * np.eye(G.shape[0]), X.T @ Y)


def gram_fit(X, Y, use, penalty):
    out = np.zeros((X.shape[1], 2))
    for j in range(2):
        k = np.where(use[:, j])[0]
        out[k, j] = estimate(X[:, k], Y[:, j], penalty)
    return out


def fit_predict(X, Y, V, Z, use):
    scale = rms(X).clip(1e-10)
    tests = {}
    for lam in (1.0e-4, 1.0e-3, 0.01, 0.1, 1.0):
        W = gram_fit(X / scale, Y, use, lam) / scale[:, None]
        tests[lam] = [score(Z, V @ W), W]
    choice = min(tests, key=lambda z: tests[z][0])
    return tests[choice][1], dict(
        lam=choice, valid_scores={k: a[0] for k, a in tests.items()}
    )


def write_columns(D, L, gamma, beta):
    """D=selected original down-projection columns, L=three vocabulary rows."""
    H = gamma[:, None] * (L.T @ B)
    U = H @ np.linalg.inv(H.T @ H)
    assert np.max(np.abs(U.T @ H - np.eye(2))) < 1.0e-9
    wanted = U @ beta.T
    return D + wanted, H


def real_delta(D, updated, H):
    return (updated - D).T @ H
