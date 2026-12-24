"""Check the nonlinear bound exhaustively in small randomly generated instances."""

import unittest
from itertools import product

import numpy as np
from bound import data, lower_bound


class NonlinearBound(unittest.TestCase):
    def test_small_boxes(self):
        g = np.random.default_rng(20261224)
        count = 0
        for magnitude in [1.0e-3, 0.01, 0.1, 1.0, 10.0]:
            for run in range(5):
                A = g.normal(size=(17, 7))
                Q = g.normal(size=(17, 37))
                D = g.normal(size=(37, 7)) * magnitude
                H = g.normal(size=(37, 2))
                eps = 1.0e-6
                d = data(A, Q, D, H, eps)
                W = []
                for bits in product([0, 1], repeat=7):
                    m = np.array(bits)
                    real = Q + (A * m) @ D.T
                    y = (real @ H) / np.sqrt((real**2).mean(1, keepdims=True) + eps)
                    np.testing.assert_allclose(y, d["evaluate"](m), atol=1e-10)
                    W.append(y)
                for j in (0, 1):
                    cert = lower_bound(d, j, np.arange(7) % 2 == 0)
                    t = d["full"].copy()
                    t[:, j] = d["y"][:, j]
                    best = min(np.linalg.norm((y - t) / d["den"]) for y in W)
                    self.assertLessEqual(cert["bound"], best + 1.0e-9)
                    count += int(cert["bound"] > 0)
        self.assertGreater(count, 0)


if __name__ == "__main__":
    unittest.main()
