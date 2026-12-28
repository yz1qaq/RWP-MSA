"""Network-free checks of the two replay profiles and of the aggregate audit."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

FOLDER = Path(__file__).resolve().parents[1] / "native"
with patch.object(sys, "path", [str(FOLDER), *sys.path]):
    import article
    import audit
    import figure_data
    import parallel
    import replay

    import records
    import sequence_repeat


class Driver(unittest.TestCase):
    def test_small_contributions_in_mean(self):
        self.assertEqual(audit.average([1.0, 2.0**-53, 2.0**-53]), (1.0 + 2.0**-52) / 3)

    def test_independent_response_normalizations(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Install NumPy to check response reconstruction")
        with patch.object(sys, "path", [str(FOLDER), *sys.path]):
            from response_check import aggregate, coordinates, scores, terms

        # The two input changes have deliberately different scales.
        p = np.array([1.0, -2.0, -1.0, 3.0])
        n = np.array([-6.0, 4.0, 6.0, -12.0])
        baseline = np.array([3.0, 5.0, -2.0, 0.0])[:, None] + np.array(
            [[3.0, 2.0, 1.0]]
        )

        def make(x, y):
            return baseline + np.column_stack((-x / 2, y / 2, x / 2))

        reference = make(p, n)
        full = make(p / 2, 2 * n)
        drop_p = make(0 * p, 2 * n)
        drop_n = make(p / 2, 0 * n)
        np.testing.assert_array_equal(
            coordinates(reference - baseline), np.column_stack((p, n))
        )
        terms_exact = terms(baseline, reference, full, drop_p, drop_n)
        by_group = aggregate(terms_exact, np.array([7, 9, 7, 5]))
        np.testing.assert_array_equal(by_group[1], terms_exact[0] + terms_exact[2])
        np.testing.assert_array_equal(by_group.sum(axis=0), terms_exact.sum(axis=0))
        fit = 100 * np.sqrt((0.5**2 + 1) / 2)
        np.testing.assert_allclose(
            scores(by_group), np.tile([fit, 0, 0, 0, 0, 0], (3, 1))
        )
        # Whole-row offsets are irrelevant. Dropping both axes loses the retained one.
        other = terms(baseline, reference + 2, full - 3, baseline + 4, baseline - 5)
        paired = scores(other.sum(axis=0, keepdims=True))[0]
        gap = 100 / np.sqrt(2)
        np.testing.assert_allclose(paired, [fit, gap, gap, gap, 100, 100])
        # Exact reproduction of the input effect need not permit selective restoration.
        perfect = scores(
            terms(baseline, reference, reference, baseline, baseline).sum(
                axis=0, keepdims=True
            )
        )
        np.testing.assert_allclose(perfect, [[0, gap, gap, gap, 100, 100]])
        with self.assertRaises(ValueError):
            scores(
                terms(baseline, reference, baseline, baseline, baseline).sum(
                    axis=0, keepdims=True
                )
            )

    def test_paired_agreement_gap(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Install NumPy to check paired intervals")
        with patch.object(sys, "path", [str(FOLDER), *sys.path]):
            from photo_check import paired_gap
        w = np.array([[0, 2], [1, 1], [2, 0]])
        z = paired_gap([2, 0], [0, 1], w)
        self.assertEqual(z["gap_pp"], 25)
        self.assertEqual(z["pairs_favoring_separate"], 1)
        self.assertEqual(z["pairs_favoring_joint"], 1)
        self.assertEqual(z["pairs_equal_count"], 0)
        np.testing.assert_allclose(z["interval_pp"], [-46.25, 96.25])
        rev = paired_gap([0, 1], [2, 0], w)
        np.testing.assert_allclose(rev["interval_pp"], [-96.25, 46.25])
        with self.assertRaises(AssertionError):
            paired_gap([0, 1], [1, 2], w + 1)
        with self.assertRaises(AssertionError):
            paired_gap([3, 0], [1, 2], w)

    def test_lora_disjoint_metrics(self):
        v = records.get(FOLDER / "reference", "replication")["lora_folds"]
        r = audit.check_lora_folds(v)
        self.assertEqual(
            [round(x, 2) for x in r["sims2"]["mean"]["full"]], [60.20, 77.81]
        )
        self.assertEqual(
            [round(x, 2) for x in r["sims2"]["mean"]["refit"]], [56.42, 76.24]
        )
        self.assertEqual(len(r["meld"]["per_seed"]), 3)
        v["sims2"]["epochs"] = 4
        with self.assertRaises(AssertionError):
            audit.check_lora_folds(v)
        v["sims2"]["epochs"] = 5
        c = v["sims2"]["pooled"]["17"]["full"][0]
        self.assertGreater(c[0], 0)
        c[0] -= 1
        c[1] += 1
        with self.assertRaises(AssertionError):
            audit.check_lora_folds(v)

    def test_two_protocols_and_complete_fit_evidence(self):
        extra, controlled = [
            records.get(FOLDER / "reference", name)
            for name in ("replication", "controlled")
        ]
        status = audit.check_stability_set(extra, controlled)
        original, stable, full = [
            status[k]
            for k in ("default_probe", "deterministic_probe", "deterministic_full")
        ]
        self.assertEqual(original["predictions"], 881)
        self.assertEqual(original["changed_predictions"], 8)
        self.assertEqual(stable["identical_logits"], 1)
        self.assertEqual(stable["identical_checkpoints"], 1)
        self.assertEqual(full["predictions"], 32622)
        self.assertEqual(full["files"], 36)
        payload = extra["stability"]["deterministic_full"]
        payload["evidence"]["aligned_rows"] -= 1
        with self.assertRaises(AssertionError):
            audit.check_stability_set(extra, controlled)
        payload["evidence"]["aligned_rows"] += 1
        payload["comparison"]["sims2_tav"]["first"][0] += 0.5
        with self.assertRaises(AssertionError):
            audit.check_stability_set(extra, controlled)
        payload["comparison"]["sims2_tav"]["first"] = payload["runs"][0][
            "sequence-sims2"
        ]["averages"]["seqFull"][:]
        self.assertEqual(audit.check_stability_set(extra, controlled), status)
        payload["runs"][1]["temporal"]["cv1-tav-31"]["test"]["confusion"][2][1] += 1
        with self.assertRaises(AssertionError):
            audit.check_stability_set(extra, controlled)

    def test_followup_reports(self):
        d, c, n = [
            records.get(FOLDER / "reference", k)
            for k in ("replication", "controlled", "native")
        ]
        result = audit.check_replication(d, c, n)
        self.assertEqual(result["first_repeat_changed_fields"], 182)
        self.assertEqual(
            result["first_repeat_changed_predictions"],
            {"sims2": 216, "sims2_group5": 114},
        )
        self.assertAlmostEqual(
            result["polarity_layout_comparison"]["gray"]["gap_pp"], 0.3125
        )
        self.assertTrue(
            audit.training_key(
                "controlled/sequence-sims2_group5/changes/seq_gain/1/0/0"
            )
        )
        for path in [
            "controlled/temporal/cv4-t-31/test/accuracy",
            "controlled/sequence-sims2/changes/program_gain/1",
            "native/temporal/tav-17/test",
            "controlled/sequence-sims2/averages/program",
            "controlled/temporal/tav-47/epochs",
        ]:
            self.assertFalse(audit.training_key(path))
        d["layout_pairs"]["order"]["polarity"]["separate_minus_joint"]["gray"][
            "joint_matches"
        ] -= 1
        with self.assertRaises(AssertionError):
            audit.check_replication(d, c, n)
        d = records.get(FOLDER / "reference", "replication")
        d["sequence_repeat"]["temporal"]["cv0-tav-17"]["test"]["confusion"][1][0] += 1
        with self.assertRaises(AssertionError):
            audit.check_replication(d, c, n)

    def test_literal_prompts_and_labels(self):
        import ast

        packaged = records.get(FOLDER / "protocol", "prompts")
        vl = packaged["Qwen3-VL-8B-Instruct"]
        task = vl["sentiment"]
        desc = vl["description"]
        expected = {
            "native": {
                "PROMPT": task["prefixes"]["Q1"],
                "REWRITE": task["prefixes"]["Q2"],
                "WORDS": tuple(task["readout"]),
                "SIZE": task["side"],
                "BS": task["batch"],
            },
            "captions": {
                "PROMPT": desc["text"],
                "N": desc["images"],
                "LENGTH": desc["max_new_tokens"],
                "SEED": desc["seed_for_group_selection"],
            },
            "qprobe": {"SUFFIXES": packaged["Qwen3-8B"]["Chinese_suffixes"]},
        }
        for module, values in expected.items():
            tree = ast.parse(
                (FOLDER / "code" / (module + ".py")).read_text(encoding="utf8")
            )
            found = {}
            for node in tree.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1:
                    key = getattr(node.targets[0], "id", None)
                    if key in values:
                        found[key] = ast.literal_eval(node.value)
            self.assertEqual(found, values)
        self.assertEqual(list(task["readout"].values()), [42224, 59568, 30487])
        self.assertTrue(all(v.endswith("\nPost: ") for v in task["prefixes"].values()))
        self.assertFalse(desc["append_post"])
        self.assertEqual(len(expected["qprobe"]["SUFFIXES"]), 5)

    def test_fit_check_reads_saved_labels_and_predictions(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is needed to read NPZ files")
        with patch.object(sys, "path", [str(FOLDER), *sys.path]):
            import fit_check
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "caches/temporal/cv0-tav-17/test.npz"
            target.parent.mkdir(parents=True)
            summary = root / "results/temporal-cv0-tav-17.json"
            summary.parent.mkdir()
            rows = dict(idx=[7, 12, 19], grp=[1, 1, 2], y=[0, 1, 2])
            np.savez(target, logits=np.eye(3) * 2, **rows)
            values = [2.0] * 15
            record = dict(
                name="cv0-tav-17",
                epochs=15,
                training_loss=values,
                n=3,
                test=dict(
                    confusion=np.eye(3, dtype=int).tolist(), macro=100, accuracy=100
                ),
            )
            summary.write_text(json.dumps(record))
            self.assertEqual(fit_check.history(root, "cv0-tav-17", rows), values)
            with self.assertRaises(AssertionError):
                fit_check.history(root, "cv0-tav-17", {**rows, "idx": [7, 19, 12]})
            record["test"]["confusion"][0][0] = 0
            summary.write_text(json.dumps(record))
            with self.assertRaises(AssertionError):
                fit_check.history(root, "cv0-tav-17", rows)

    def test_repeated_predictions_require_alignment(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is needed to compare predictions")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a", root / "b"

            def save(folder, logits, idx=(0, 1)):
                file = folder / "caches/temporal/cv0-tav-17/test.npz"
                file.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    file,
                    y=[0, 1],
                    grp=[1, 1],
                    idx=idx,
                    logits=np.array(logits, dtype=float),
                )

            save(a, [[1, 0, 0], [0, 1, 0]])
            save(b, [[1, 0.1, 0], [0, 0, 2]])
            z = sequence_repeat.compare(a, b, probe=True)["sims2_group5_tav"]
            self.assertEqual((z["changed"], z["unequal"], z["bytes_equal"]), (1, 3, 0))
            with self.assertRaises(ValueError):
                sequence_repeat.compare(a, a, True)
            save(b, [[1, 0, 0], [0, 1, 0]], idx=(1, 0))
            with self.assertRaises(AssertionError):
                sequence_repeat.compare(a, b, True)
            save(b, [[1, 0, 0], [0, 1, np.nan]])
            with self.assertRaises(AssertionError):
                sequence_repeat.compare(a, b, True)

    def test_plans_require_no_assets(self):
        for profile, steps in zip(replay.PROFILES, (replay.NATIVE, replay.CONTROLLED)):
            out = io.StringIO()
            args = ["replay.py", profile, "--plan"]
            with contextlib.redirect_stdout(out), patch.object(sys, "argv", args):
                replay.main()
            labels = [row.split()[0] for row in out.getvalue().splitlines()]
            self.assertEqual(labels, [s[0] for s in steps])
            self.assertEqual(len(labels), len(set(labels)))

    def test_main_table_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "article"
            with contextlib.redirect_stdout(io.StringIO()):
                article.export(dest)
            self.assertEqual(len(list(dest.glob("*.csv"))), 12)
            self.assertIn("1.05,8,5,9", (dest / "IV.csv").read_text())
            self.assertIn(
                "Gray,64,53.22,2.49,52.55,19.18,", (dest / "VI.csv").read_text()
            )
            self.assertIn(
                "Gray,Joint,15.61,19.07,15.83,19.08", (dest / "VIII.csv").read_text()
            )
            self.assertEqual((dest / "X.csv").read_text().count(",--,"), 3)
            self.assertIn(
                "Gray,SOMP,54.65,2.44,54.22,3.45,53.72,6.32,51.25,29.33",
                (dest / "VII.csv").read_text(),
            )
            self.assertEqual((dest / "IX.csv").read_text().splitlines()[1:], [
                "Gray,Separate,26.76,46.07",
                "Gray,Joint,31.11,48.60",
                "No image,Separate,46.42,54.95",
                "No image,Joint,47.94,56.71",
            ])
            for bad in (dest, FOLDER / "unexpected"):
                with self.assertRaises(ValueError):
                    article.export(bad)

    def test_mismatch_in_reference_target(self):
        data = json.loads((FOLDER / "reference/native.json").read_text())
        data["effect_direct_joint_gray"]["rows"]["distinct64"]["hybrid_0"] += 1
        with self.assertRaisesRegex(ValueError, "Common target mismatch"):
            article.additional_tables(data)

    def test_native_plot_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "plots"
            with contextlib.redirect_stdout(io.StringIO()):
                figure_data.export(dest)
            for name in ["NativeEdit", "PhotoOrder"]:
                self.assertEqual(
                    len((dest / (name + ".csv")).read_text().splitlines()), 17
                )
            body = (dest / "PhotoOrder.csv").read_text()
            self.assertIn("C,polarity,gray,distinct64,800,2.875,0.625,5.125", body)
            for path in [dest, FOLDER / "unexpected"]:
                with self.assertRaises(ValueError):
                    figure_data.export(path)

    def test_fixed_divisor_is_insufficient(self):
        d = records.get(FOLDER / "reference", "native")
        for reference in records.REFS:
            case = d["bound_joint_" + reference]["distinct64"]["real"][1]
            self.assertGreater(
                case["fixed_bound"] / case["max_ratio"], case["real_error"]
            )
            self.assertEqual(case["bound"], 0.0)

    def test_three_card_plan(self):
        self.assertEqual(parallel.devices("4,2,0"), ["4", "2", "0"])
        for invalid in ("0,2", "0,1,1", "", "1,2,03", "1,-1,3"):
            with self.assertRaises(ValueError):
                parallel.devices(invalid)
        steps = {row[0]: row[2:] for row in replay.NATIVE}
        for lane in range(3):
            for kind, args in zip(("states", "reword"), parallel.capture(lane)):
                self.assertEqual(args[0], steps[kind][0])
                self.assertEqual(args[args.index("--shard") + 1], str(lane))
                self.assertEqual(args[args.index("--workers") + 1], "3")
                self.assertEqual("--params" in args, lane == 0 and kind == "states")
                self.assertEqual(
                    args[1 : args.index("--workers")],
                    [v for v in steps[kind][1:] if v != "--params"],
                )
        self.assertCountEqual(parallel.GRID + records.PRIMARY, records.GRID)

    def test_three_card_driver(self):
        # Mock every external process, but stage the actual files and verify the plan.
        import os
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            work = root / "private"
            cfg = {"ASSETS": str(root / "assets"), "VL_PYTHON": sys.executable}
            replay.stage(work, "native", cfg, replay.NATIVE, False)
            calls = []

            def invoke(cmd, *, env, **kwargs):
                calls.append((cmd, env["CUDA_VISIBLE_DEVICES"], kwargs.get("cwd")))
                return subprocess.CompletedProcess(cmd, 0)

            argv = ["parallel.py", "--work", str(work), "--resume"]
            with (
                patch.object(replay, "configuration", return_value=cfg),
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="4,2,0"),
                patch.object(sys, "argv", argv),
                patch.object(subprocess, "run", side_effect=invoke),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                parallel.main()
            staged = [(cmd, card) for cmd, card, cwd in calls if cwd == work]
            ordered = [(cmd, card) for cmd, card, cwd in calls if cwd is None]
            self.assertEqual(len(staged), 12)
            self.assertEqual([k for _, k in ordered], ["4", "4", "0", "4"])
            self.assertEqual(
                [cmd[cmd.index("--through") + 1] for cmd, _ in ordered[:-1]],
                ["index", "diagnostic2", "image-votes"],
            )
            self.assertNotIn("--through", ordered[-1][0])
            self.assertEqual(
                sorted(card for cmd, card in staged if "code/forward.py" in cmd),
                ["2", "4"],
            )
            self.assertEqual(
                sorted(card for cmd, card in staged if "code/native.py" in cmd),
                ["0", "0", "2", "2", "4", "4"],
            )

    def test_three_card_errors_propagate(self):
        seen = []

        def fail():
            raise RuntimeError("worker error")

        with self.assertRaisesRegex(RuntimeError, "worker error"):
            parallel.wave([(fail,), (seen.append, 5)])
        self.assertEqual(seen, [5])

    def test_staged_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            work = root / "private"
            cfg = {"ASSETS": str(root / "assets"), "VL_PYTHON": sys.executable}
            steps = replay.NATIVE[:2]

            def stage(target, resume=False):
                return replay.stage(target, "native", cfg, steps, resume)

            for path in (FOLDER / "test", root / "assets", Path("relative")):
                with self.assertRaises(ValueError):
                    stage(path)
            original = stage(work)
            self.assertEqual(original, stage(work, True))
            self.assertFalse((work / "reference").exists())
            with self.assertRaises(FileExistsError):
                stage(work)
            with self.assertRaisesRegex(ValueError, "must match"):
                replay.stage(work, "native", cfg, replay.NATIVE[:1], True)
            (work / "code" / "data.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Edited staged code"):
                stage(work, True)


class AggregateChecks(unittest.TestCase):
    def test_profile_totals_and_continuations(self):
        a = records.get(audit.REFERENCE, "controlled")
        summary = audit.check_controlled(a)
        self.assertEqual(summary["disagreements"], 103)
        self.assertEqual(summary["restorations"], 43016)
        a["qgeneration"]["back"]["sequence_changes"] = 1
        with self.assertRaises(AssertionError):
            audit.check_controlled(a)

    def test_temporal_counts(self):
        a = records.get(audit.REFERENCE, "controlled")
        a["temporal"]["cv4-tav-31"]["test"]["confusion"][0][0] += 1
        with self.assertRaises(AssertionError):
            audit.check_controlled(a)

    def test_end_to_end_denominators(self):
        a = records.get(audit.REFERENCE, "native")
        report, rows = audit.check_native(a)
        self.assertEqual(len(rows), 22)
        self.assertEqual(len(report["fits_and_restorations"]), 8)
        self.assertEqual({x["columns"] for x in rows}, {16, 64, 256})
        key = "effect_direct_joint_gray"
        arm = a[key]["rows"]["joint64"]
        arm["rp"], arm["fit"] = arm["fit"], arm["rp"]
        with self.assertRaises(AssertionError):
            audit.check_native(a)

    def test_suffix_cannot_replace_actual_inference(self):
        a = records.get(audit.REFERENCE, "native")
        a["effect_direct_joint_gray"] = a["effect_suffix_joint_gray"]
        with self.assertRaises(AssertionError):
            audit.check_native(a)

    def test_comparison_reports_structural_and_numeric_changes(self):
        reference = json.loads('{"z": 3, "a": [2.0, 1], "n": 5, "s": 0.25}')
        run = {"z": 3.0, "a": [2.01], "n": 6, "s": 0.250000001, "extra": 1}
        self.assertEqual(
            [(v["key"], v["kind"]) for v in audit.differences(reference, run)],
            [
                ("/a", "length"),
                ("/a/0", "numeric"),
                ("/extra", "extra"),
                ("/n", "value"),
                ("/z", "value"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
