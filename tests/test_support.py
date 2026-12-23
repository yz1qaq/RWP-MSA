"""Checks for the linked editions and the early fused-readout controls."""

import unittest

from checks import support, tables


class SupplementTests(unittest.TestCase):
    def test_linked_editions(self):
        for lang in ("en", "zh"):
            output = tables.collect(lang)
            for selected, full in (
                (3, 9),
                (4, 19),
                (5, 40),
                (6, 48),
                (7, 45),
                (8, 58),
                (18, 86),
                (19, 90),
                (21, 52),
                (22, 94),
                (27, 65),
            ):
                self.assertEqual(
                    output[f"selected/S{selected}"], output[f"full/S{full}"]
                )
            self.assertNotIn("selected/S1", output)

    def test_addresses(self):
        rows = support.addresses()
        self.assertEqual(len(rows), 3)
        for name, *pairs in rows:
            slots = [int(z) for x in pairs if x != "--" for z in x.split("/")]
            self.assertEqual(len(set(slots)), 8 if name == "MVSA-M" else 12)
            self.assertTrue(all(1 <= x <= 3072 for x in slots))
        self.assertEqual(rows[0][1], "2095 / 91")

    def test_counts_and_fusion(self):
        counts = support.support()
        self.assertEqual(len(counts), 9)
        for row in counts:
            c = [int(z.replace(",", "")) for z in row[-4:]]
            self.assertEqual(sum(c[:3]), c[-1])
        data = support.agreement(False)
        self.assertEqual(len(data["rev:match"]), 16)
        self.assertEqual(len(data["rev:differences"]), 12)
        self.assertEqual(data["rev:differences"][0][-1], "97.26")

    def test_mae_scope_and_display_precision(self):
        try:
            import score_compact
        except ModuleNotFoundError as e:
            if e.name == "numpy":
                self.skipTest("NumPy is used for local model scoring")
            raise
        from contextlib import redirect_stdout
        import io
        from unittest.mock import patch

        reference = {"mode": "T", "task": "example", "mae": 0.1234, "agree": 80}

        def check(field, value, strict=False):
            with patch(
                "score_compact.claims.one", return_value=reference
            ), redirect_stdout(io.StringIO()):
                score_compact.compare(
                    {"paired": [{**reference, field: value}]}, strict=strict
                )

        check("mae", 0.1234002)
        with self.assertRaises(ValueError):
            check("mae", 0.1234002, True)
        with self.assertRaises(ValueError):
            check("mae", 0.123403)
        with self.assertRaises(ValueError):
            check("agree", 80.0000002)
        reference["mae"] = 0.1234999
        with self.assertRaises(ValueError):
            check("mae", 0.1235001)

    def test_comparisons_share_groups(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("NumPy is used for local model scoring")
        from checks.agreement import readout

        labels = np.array([0, 1, 0, 1])
        g = np.array([101, 101, 202, 202])
        text = np.eye(2)[[0, 0, 1, 1]]
        fused = np.eye(2)[labels]
        p = {
            "external_R": text,
            "R": 4 * text,
            "external_Rav0.5": fused,
            "Rav0.5": 4 * fused,
        }
        comp, raw, contrasts = readout("mosi2", labels, g, p)
        self.assertEqual([r["agree"] for r in comp], [100, 100])
        self.assertEqual([r["mae"] for r in comp], [0, 0])
        self.assertEqual(len(raw), 4)
        self.assertEqual([r["groups"] for r in contrasts], [2, 2, 2])
        self.assertEqual([r["acc"] for r in contrasts], [50, 50, 0])
        self.assertEqual(contrasts[-1]["f1_hi"], 0)
        self.assertEqual(contrasts[-1]["f1_lo"], 0)
