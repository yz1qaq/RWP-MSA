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

        def check(field, value, strict=None):
            with patch(
                "score_compact.claims.one", return_value=reference
            ), redirect_stdout(io.StringIO()):
                score_compact.compare(
                    {"paired": [{**reference, field: value}]},
                    **({} if strict is None else {"strict": strict}),
                )

        check("mae", 0.1234002, False)
        with self.assertRaises(ValueError):
            check("mae", 0.1234002)
        with self.assertRaises(ValueError):
            check("mae", 0.1234002, True)
        with self.assertRaises(ValueError):
            check("mae", 0.123403, False)
        with self.assertRaises(ValueError):
            check("agree", 80.0000002, False)
        reference["mae"] = 0.1234999
        with self.assertRaises(ValueError):
            check("mae", 0.1235001, False)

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


class SupplementProfiles(unittest.TestCase):
    def test_split_and_optional_data(self):
        from pathlib import Path
        from types import SimpleNamespace
        import inputs
        from reproduce import Pipeline

        p = Pipeline(SimpleNamespace(plan=True, work=Path("."), decoder_python=None))
        p.schedule("illustrations")
        self.assertEqual(p.inputs, inputs.groups("sims2"))
        self.assertEqual(
            [step for _, step, _ in p.tasks],
            [
                "prepare_text",
                "datasets_r2",
                "sims2",
                "encoding",
                "program_edit",
                "addresses",
            ],
        )
        self.assertTrue(all(opts[0] == "open" for _, _, opts in p.tasks[-3:]))
        self.assertEqual(inputs.groups("mvsa") - inputs.groups("full"), {"mvsam"})
        self.assertEqual(len(inputs.required(inputs.groups("mvsa"))), 8)
        self.assertEqual(len(inputs.required(inputs.groups("full"))), 59)


class SupportScoring(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("NumPy is used for local model scoring")
        import score_support

        self.np, self.scorer = np, score_support
        self.data = dict(
            y=np.array([2, 2, 0, 0, 1]),
            row=np.array([40, 10, 30, 20, 50]),
            IA=np.array(
                [[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=float
            ),
            IAV=np.array(
                [[0, 0, 1], [0, 0, 3], [0, 0, 5], [0, 0, 7], [0, 0, 1]], dtype=float
            ),
        )

    def test_closest_to_median_then_lowest_source_row(self):
        picked, other = self.scorer.select_examples(self.data)
        self.assertEqual(other, 1)
        self.assertEqual([r["kind"] for r in picked], ["corrected", "introduced"])
        self.assertEqual([r["row"] for r in picked], [10, 20])
        self.assertEqual([r["abs_median"] for r in picked], [3, 7])
        reverse = {k: v[::-1] for k, v in self.data.items()}
        self.assertEqual(self.scorer.select_examples(reverse), (picked, other))

    def test_invalid_validation_arrays(self):
        for field, idx, value in (
            ("IA", (2, 1), float("nan")),
            ("y", 0, 3),
            ("row", 0, 20),
        ):
            data = {k: v.copy() for k, v in self.data.items()}
            data[field][idx] = value
            with self.assertRaises(ValueError):
                self.scorer.select_examples(data)
        with self.assertRaises(ValueError):
            self.scorer.select_examples(dict(self.data, IAV=self.data["IA"]))

    def test_opt_in_private_output(self):
        from contextlib import redirect_stderr
        import io
        from unittest.mock import patch

        for argv in (
            [],
            ["--examples-work", "work"],
            ["--examples-work", "work", "--out", "."],
        ):
            with patch("sys.argv", ["score_support.py", *argv]), redirect_stderr(
                io.StringIO()
            ), self.assertRaises(SystemExit) as err:
                self.scorer.main()
            self.assertEqual(err.exception.code, 2)

    def test_group_resampling(self):
        np = self.np
        example = np.array([1, 1, 1, 2, 2, 3])
        ids, weights = self.scorer.resample(example, "unit")
        self.assertEqual(weights.shape, (2000, 3))
        self.assertTrue(np.array_equal(ids, example - 1))
        self.assertTrue(np.all(weights.sum(axis=1) == 3))
        self.assertTrue(
            np.array_equal(self.scorer.resample(example, "unit")[1], weights)
        )

    def test_reject_changed_address_or_duplicate_key(self):
        from unittest.mock import patch

        one = {
            "task": "mvsam3_standard_test",
            "axis": "TP",
            "first": "1",
            "second": "4",
        }

        def rows(key):
            return [one] if key == "support/addresses" else []

        with patch("score_support.rows", side_effect=rows):
            for values in ([], [one, one], [dict(one, first="1.00000001")]):
                with self.assertRaises(ValueError):
                    self.scorer.check({"addresses": values}, False, True)


class CompactDeviceTests(unittest.TestCase):
    def test_early_calibration_and_evaluation_use_different_devices(self):
        from pathlib import Path
        import runpy
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        class Encoder:
            device = "cuda"

            def parameters(self):
                return iter([self])

            def cpu(self):
                self.device = "cpu"

            def to(self, device):
                self.device = device

        encoder = Encoder()
        observations = []
        extraction = []
        mock = SimpleNamespace(
            fresh=lambda lang: (encoder, None),
            basic=lambda *args: None,
            build_gate=lambda *args: None,
            extract=lambda net, *args, **kwargs: extraction.append(net.device),
            evaluate_one=lambda net, tok, task, k, tag, split: observations.append(
                (task, k, split, net.device)
            ),
        )
        path = Path(__file__).resolve().parents[1] / "experiments/text/compact.py"
        with patch.dict(sys.modules, {"native": mock}):
            module = runpy.run_path(str(path))
            for lang in ("en", "zh"):
                module["run"](lang)
        self.assertEqual(set(extraction), {"cuda"})
        for split, expected in [("valid", "cpu"), ("test", "cuda")]:
            self.assertCountEqual(
                [
                    (task, n, device)
                    for task, n, s, device in observations
                    if s == split
                ],
                [
                    (task, n, expected)
                    for task in ["sst", "mosi", "simt", "sims"]
                    for n in (2, 3)
                ],
            )

    def test_split_timing_matches_original_thread_settings(self):
        from pathlib import Path
        from types import SimpleNamespace
        from reproduce import Pipeline

        run = Pipeline(SimpleNamespace(plan=True, work=Path("."), decoder_python=None))
        run.schedule("timing")
        self.assertEqual(
            [a for b, s, a in run.tasks if s == "build3"],
            [("sims2", "meld"), ("crema",)],
        )
        for ds in ("sims2", "meld"):
            self.assertEqual(
                Pipeline.threads("encoder", "fit_encoder", (ds, "standard")), 2
            )
        self.assertEqual(Pipeline.threads("matched", "matched3", ("crema",)), 1)
        self.assertEqual(Pipeline.threads("matched", "build3", ("crema",)), 1)
        self.assertEqual(Pipeline.threads("matched", "build3", ("sims2", "meld")), 2)
