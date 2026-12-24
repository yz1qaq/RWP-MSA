"""Reference-independent checks for image swaps and response metrics."""

import unittest

import numpy as np
from exchange_stats import changes, mapping, moments


class ExchangeChecks(unittest.TestCase):
    def test_duplicate_groups(self):
        groups = np.array(["z", "a", "b", "a", "c", "e", "d", "f", "z", "a"])
        p, d = mapping(groups)
        self.assertEqual(p.shape, (3, 2))
        self.assertEqual(np.unique(groups[p]).size, 6)
        self.assertEqual(int(np.sum(d == np.arange(len(d)))), 4)
        np.testing.assert_array_equal(d[d], np.arange(len(d)))
        np.testing.assert_array_equal(d[[3, 8, 9]], [3, 8, 9])
        np.testing.assert_array_equal(mapping(groups)[1], d)

    def test_text_only_and_cancellation(self):
        rng = np.random.default_rng(10)
        q, _ = mapping(np.arange(80))
        before, after, constant = rng.normal(size=(3, 80, 3))
        base = changes(before, after, q)
        text = changes(before + constant, after + constant, q)
        np.testing.assert_allclose(text, base, atol=1.0e-12)
        values, _ = moments(base, text, text, text, draws=57)
        np.testing.assert_allclose(values[:, 0], 100)
        np.testing.assert_allclose(values[:, 1:], 0, atol=1e-12)
        zero = changes(constant, constant, q)
        values, _ = moments(base, zero, base * [1, 0], base * [0, 1], draws=57)
        np.testing.assert_array_equal(values, np.zeros((58, 3)))
        bad, _ = moments(base, zero, base * [0, 1], base * [1, 0], draws=57)
        np.testing.assert_allclose(bad[:, 1:], 100)


if __name__ == "__main__":
    unittest.main()
