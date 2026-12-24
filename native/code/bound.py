"""Lower bound for EVERY subset of recorded output columns, with final RMSNorm.
Arithmetic is real with fixed recorded states, not a bound on a rounded BF16 kernel.
"""

import numpy as np
from scipy.optimize import minimize


def data(A, Q, D, H, eps):
    """A: selected activations, Q: pre-norm residuals; D: actual column deltas."""
    h = Q.shape[1]
    s = np.sqrt((Q**2).mean(1) + eps)
    x = A / s[:, None]
    z = Q / s[:, None]
    y = z @ H
    C = D.T @ H
    # Squared divisor ratio is 1 + linear @ m + ||D (x_i * m)||^2/h.
    # Lower bound drops the quadratic, upper bounds it by absolute products.
    linear = 2 * (z @ D) * x / h
    lower = np.sqrt(np.maximum(0.0, 1 + np.minimum(linear, 0.0).sum(1)))
    upper = np.sqrt(
        1
        + np.maximum(linear, 0.0).sum(1)
        + ((np.abs(x) @ np.abs(D.T @ D)) * np.abs(x)).sum(1) / h
    )

    def evaluate(mask):
        change = x * mask[None]
        residual = z + change @ D.T
        ratio = np.sqrt((residual**2).mean(1) + eps / s**2)
        assert np.all(ratio + 1.0e-10 >= lower) and np.all(ratio <= upper + 1.0e-10)
        return (y + change @ C) / ratio[:, None]

    full = evaluate(np.ones(x.shape[1]))
    scale = np.sqrt(2) * np.linalg.norm(full - y, axis=0)
    if np.min(scale) < 1.0e-10:
        raise ValueError("Undefined relative error for vanishing changes")
    return dict(
        x=x, y=y, C=C, full=full, den=scale, evaluate=evaluate, lower=lower, upper=upper
    )


def lower_bound(d, j, mask):
    """Keep the other contrast's entire correction; restore contrast j."""
    t = d["full"].copy()
    t[:, j] = d["y"][:, j]
    C = d["C"]
    x = d["x"]
    den = d["den"]
    # A unit direction from a fit at unit divisor is only a witness; any vector works.
    mat = (x[:, None, :] * (C.T / den[:, None])[None]).reshape(-1, len(C))
    b = ((t - d["y"]) / den).reshape(-1)
    G = mat.T @ mat
    h = mat.T @ b

    def quadratic(m):
        v = G @ m - h
        return m @ (v - h) + b @ b, 2 * v

    fit = minimize(
        quadratic,
        x0=np.full(len(C), 0.5),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 1.0)] * len(C),
        options={"ftol": 1.0e-15, "gtol": 1.0e-11, "maxiter": 5000},
    )
    res = b - mat @ fit.x
    v = res / max(1.0e-18, np.linalg.norm(res))
    u = v.reshape(-1, 2)
    # v dot (ratio * normalized target error) equals a box term plus
    # (ratio-1) times v dot normalized T. Minimize that last term per row.
    box = v @ b - np.maximum(v @ mat, 0.0).sum()
    prod = (u * (t / den)).sum(1)
    shift = np.minimum((d["lower"] - 1) * prod, (d["upper"] - 1) * prod).sum()
    r = np.linalg.norm(d["upper"][:, None] * u)
    lower = max(0.0, float(box + shift)) / max(r, 1.0e-18)
    measured = float(np.linalg.norm((t - d["evaluate"](mask)) / den))
    assert lower <= measured + 1e-8
    return dict(
        bound=lower,
        fixed_bound=float(max(0.0, box)),
        real_error=measured,
        max_ratio=float(d["upper"].max()),
        min_ratio=float(d["lower"].min()),
    )
