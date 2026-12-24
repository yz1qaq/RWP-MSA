"""Small, deterministic tests without a dataset or a model."""

import unittest
from itertools import product

import numpy as np
from mathops import (
    B,
    assign,
    fit_predict,
    mask_score,
    real_delta,
    relax,
    score,
    write_columns,
)


class TestPatch(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(79)
        self.X = self.rng.normal(size=(48, 8))
        self.beta = self.rng.normal(size=(8, 2))

    def test_projection(self):
        np.testing.assert_allclose(B.T @ B, np.eye(2), atol=1.0e-11)
        np.testing.assert_allclose(B.sum(0), 0.0, atol=1.0e-11)
        D = self.rng.normal(size=(24, 8))
        L = self.rng.normal(size=(3, 24))
        gamma = self.rng.normal(size=24)
        D2, H = write_columns(D, L, gamma, self.beta)
        np.testing.assert_allclose(real_delta(D, D2, H), self.beta, atol=1.0e-10)
        # Arbitrary restoration acts by the corresponding sub-sum before normalization changes.
        cols = np.arange(8) % 3 == 0
        D2[:, cols] = D[:, cols]
        np.testing.assert_allclose(
            self.X @ real_delta(D, D2, H),
            self.X[:, ~cols] @ self.beta[~cols],
            atol=1.0e-10,
        )

    def test_box_bound_against_enumeration(self):
        for _ in range(9):
            W = self.rng.normal(size=(8, 2))
            mask, r = assign(self.X, W)
            optimal = min(
                mask_score(self.X, W, np.array(x)) for x in product([0, 1], repeat=8)
            )
            self.assertLessEqual(r["lower"], optimal + 1.0e-9)
            self.assertLessEqual(r["box"], optimal + 1.0e-7)
            self.assertLessEqual(optimal, r["mask_error"] + 1.0e-10)
            self.assertAlmostEqual(r["mask_error"], mask_score(self.X, W, mask))
            self.assertAlmostEqual(
                r["mask_error"], mask_score(self.X, W[:, ::-1], ~mask)
            )

    def test_distinct(self):
        w = self.beta.copy()
        w[::2, 1] = 0
        w[1::2, 0] = 0
        mask, info = assign(self.X, w)
        self.assertLess(info["lower"], 1.0e-8)
        self.assertAlmostEqual(mask_score(self.X, w, mask), 0.0)
        self.assertTrue(np.all(mask == (np.arange(8) % 2 == 0)))
        x = self.X
        fit, _ = fit_predict(x[:33], x[:33] @ w, x[33:], x[33:] @ w, w != 0)
        self.assertEqual(int(np.count_nonzero(fit)), 8)
        self.assertLess(score(x @ w, x @ fit), 0.01)

    def test_complete_sharing(self):
        beta = np.ones((8, 2))
        r = relax(self.X, beta)
        self.assertAlmostEqual(r["lower"], 0.5, places=6)
        self.assertAlmostEqual(r["box"], 0.5, places=6)

    def test_degenerate(self):
        with self.assertRaises(AssertionError):
            relax(self.X, self.beta * 0)


if __name__ == "__main__":
    unittest.main()
