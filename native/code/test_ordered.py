"""Sanity checks for vote eligibility, paired resampling, orientation and exact ties."""

import unittest

import numpy as np
from ordered import evaluate, targets


class TestOrdering(unittest.TestCase):
    def test_axes(self):
        votes = np.array([1, 0, 0, -1, -1, 1, -9, 1, 1, 1, -9, 0])
        pairs = np.arange(len(votes)).reshape(-1, 2)
        for name, ids, signs in [
            ("polarity", [0, 1, 2], [1, 1, -1]),
            ("opposite", [2], [-1]),
            ("neutrality", [0, 1], [-1, 1]),
        ]:
            keep, out = targets(votes, pairs, name)
            np.testing.assert_array_equal(np.flatnonzero(keep), ids)
            np.testing.assert_array_equal(out[:, 0], signs)
            np.testing.assert_array_equal(out[:, 1], -np.array(signs))

    def test_ties_and_contexts(self):
        order = np.array([[1, -1], [-1, 1], [1, -1]])
        views = {
            "right": order,
            "tied": order * 0,
            "affinity": np.ones_like(order),
            "mixed": np.array([[1, -1], [0, 1], [-1, 1]]),
            "inverse": -order,
        }
        c, scores = evaluate(views, order, draws=65)
        self.assertEqual(c["mixed"]["matches"], 3)
        self.assertEqual(c["mixed"]["both"], 1)
        self.assertEqual(c["mixed"]["neither"], 1)
        self.assertEqual(c["mixed"]["ties"], 1)
        self.assertEqual(c["tied"]["ties"], 6)
        self.assertEqual(len(scores["affinity"]), 66)
        np.testing.assert_array_equal(scores["right"], 100.0)
        np.testing.assert_array_equal(scores["affinity"], 50.0)
        np.testing.assert_array_equal(scores["inverse"], 0.0)
        np.testing.assert_array_equal(scores["tied"], 0.0)


if __name__ == "__main__":
    unittest.main()
