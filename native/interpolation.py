"""Check the restoration bound on every ternary setting in small synthetic instances.

Each coefficient multiplies an entire stored column difference. Fractional settings use
real-valued interpolation, evaluated in float64, with the same settings across all inputs.
An exhaustive finite grid checks code. The inequality in the article covers the full box.
"""

import sys
import json
from itertools import product
from pathlib import Path

import numpy as np


def check():
    if not __debug__:
        raise ValueError("Enable assertions")
    sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
    try:
        from bound import data, lower_bound
    finally:
        sys.path.pop(0)
    g = np.random.default_rng(20261224)
    M = np.asarray(list(product((0, 0.5, 1), repeat=7)), dtype=np.float64)
    binary = (M != 0.5).all(axis=1)
    assert binary.sum() == 128 and len(M) == 2187
    count = positive = improved = examples = 0
    for size in (1e-3, 0.01, 0.1, 1.0, 10.0):
        for _ in range(5):
            A = g.normal(size=(17, 7))
            Q = g.normal(size=(17, 37))
            D = g.normal(size=(37, 7)) * size
            L = g.normal(size=(37, 2))
            eps = 1e-6
            d = data(A, Q, D, L, eps)
            # Independent residual-space evaluation, without the normalized expansion.
            z = Q[None, :, :] + (A[None, :, :] * M[:, None, :]) @ D.T
            divisor = np.sqrt(np.mean(z * z, axis=2) + eps)
            ratio = divisor / divisor[0]
            assert np.all(ratio >= d["lower"] - 1e-10)
            assert np.all(ratio <= d["upper"] + 1e-10)
            y = (z @ L) / divisor[:, :, None]
            np.testing.assert_allclose(y[0], d["y"], rtol=0, atol=1e-10)
            np.testing.assert_allclose(y[-1], d["full"], rtol=0, atol=1e-10)
            scale = np.sqrt(2 * np.sum((y[-1] - y[0]) ** 2, axis=0))
            assert np.all(scale > 0)
            for j in (0, 1):
                t = y[-1].copy()
                t[:, j] = y[0, :, j]
                errors = np.sqrt((((y - t) / scale) ** 2).sum(axis=(1, 2)))
                value = lower_bound(d, j, np.arange(7) % 2 == 0)["bound"]
                assert value <= errors.min() + 1e-9
                positive += int(value > 1e-10)
                improved += int(errors.min() < errors[binary].min() - 1e-9)
                count += 1
            examples += 1
    assert count == 50 and positive > 0 and improved > 0
    return dict(
        instances=examples,
        settings_per_instance=len(M),
        binary_settings_per_instance=int(binary.sum()),
        target_bounds=count,
        positive_bounds=positive,
        grid_improves_on_binary=improved,
        violations=0,
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True, indent=2))
