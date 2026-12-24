"""Refit only the gain directions, then exercise the actual BERT-family readout."""

import sys
from pathlib import Path

import bank8
import numpy as np
from common8 import put
from decoder8 import ridge


def run(key, base, out):
    a = bank8.dataset(key)
    path = base / "calibration" / key / "exact"
    with np.load(path / "jac.npz") as f:
        A = f["J"].astype(float)
    with np.load(base / "matrix" / key / "0" / "fit" / "rule.npz") as f:
        V = f["V"].astype(float)
    assert np.allclose(V, a.M["V"], atol=5e-5)
    Q = np.linalg.qr(V)[0]
    choices = {"initial": V, "span": Q @ ridge(A @ Q, Q.T @ V), "full": ridge(A, V)}
    assert np.allclose(choices["full"], np.load(path / "coeff.npz")["V"], atol=1.0e-5)
    results = {}
    for name, W in choices.items():
        Ms = dict(a.M, V=W)
        rec, errs, raw, p, native = bank8.evaluate(a, Ms, do_native=True)
        assert rec["native_changes"] == 0
        bank8.archive(a, out / "private" / key / name, Ms, p, raw, native)
        results[name] = dict(reconstruction=rec, axes=errs)
        print(
            key,
            name,
            round(rec["eplus"], 4),
            round(rec["match"], 4),
            rec["ideal_misses"],
            flush=True,
        )
    with np.load(path / "out.npz") as old:
        assert np.array_equal(raw["full"][0].argmax(1), old["full"][0].argmax(1))
    put(out / "results" / ("span_test_" + key + ".json"), results)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
