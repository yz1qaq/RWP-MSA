"""Network-free tests. Run from the root with python -B -m unittest discover -s tests."""

import ast
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import inputs
from checks import claims, tables
from examples.pairs import pair, forward, gated_pair
from reproduce import Pipeline, PROFILES
import verify
import workspace as w


def pipeline(profile, root=Path("."), assets=None, plan=False):
    args = SimpleNamespace(
        profile=profile,
        plan=plan,
        work=root,
        assets=assets,
        decoder_python="decoder-python",
    )
    p = Pipeline(args)
    p.schedule(profile)
    return p


class Scores(unittest.TestCase):
    def test_binary_counts(self):
        f, a = claims.measures([[4, 1], [2, 3]])
        self.assertAlmostEqual(f, 50 * (8 / 11 + 6 / 9))
        self.assertAlmostEqual(a, 70)

    def test_zero_support_and_invalid_counts(self):
        self.assertAlmostEqual(
            claims.measures([[1, 0, 0], [0, 0, 0], [0, 0, 0]])[0], 100 / 3
        )
        for matrix in ([[1]], [[0, 0], [0, 0]], [[5, -1], [0, 1]], [[4, 0], [1, 0, 1]]):
            with self.assertRaises(ValueError):
                claims.measures(matrix)

    def test_independent_headlines(self):
        with redirect_stdout(io.StringIO()):
            results = claims.validate_reference()
        self.assertEqual(results["withdrawal"], [67, 24380])
        self.assertEqual(results["visual"], (101, 123))
        self.assertEqual(results["disjoint"]["sources"], 145)

    def test_real_table_corruption(self):
        row = dict(claims.one("matched/sims2/classification", state=claims.STATE))
        row["cm00"] = str(int(row["cm00"]) + 1)
        with self.assertRaises(ValueError):
            claims.from_cm(row, "")

    def test_row_tolerance_and_integrality(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = (Path(d) / s for s in ("ref.csv", "run.csv"))
            a.write_text("n,F1,name\n5,1,x\n")
            b.write_text("n,F1,name,extra\n5,1.00000001,x,ignored\n")
            self.assertLess(verify.compare(a, b, 1e-7), 1e-7)
            for body in ("5,nan,x", "5,2,x", "5.00000001,1,x", "5,1,y", "5,1,x\n5,1,x"):
                b.write_text("n,F1,name\n" + body + "\n")
                with self.assertRaises(ValueError):
                    verify.compare(a, b, 1e-7)

    def test_standalone_folds_exclude_only_decoder_references(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = [Path(directory) / p for p in ("ref.csv", "local.csv")]
            header = "first,second,n,acc\n"
            main = "lora,dedicated,100,80.5\n"
            decoder = "lora,qwen_fp32last,100,70.5\n"
            a.write_text(header + main + decoder)
            b.write_text(header + main)
            self.assertEqual(verify.compare(a, b, 0, exclude_qwen=True), 0)
            with self.assertRaises(ValueError):
                verify.compare(a, b, 0)
            for altered in (
                main + decoder,
                main.replace("80.5", "80.55"),
                main.replace("lora", "other"),
                "",
            ):
                b.write_text(header + altered)
                with self.assertRaises(ValueError):
                    verify.compare(a, b, 1e-7, exclude_qwen=True)

    def test_extended_coverage(self):
        controls, trained, full = (
            set(verify.supplemental(s)) for s in ("controls", "trained", "full")
        )
        self.assertTrue(controls < trained < full)
        self.assertEqual(tuple(map(len, (controls, trained, full))), (9, 33, 326))
        self.assertIn(("matched", "paired_gains"), full)
        self.assertIn(("controls", "sims2/withdrawal"), trained)
        self.assertNotIn(("matched", "meld/latency"), full)
        self.assertNotIn(("controls", "sims2/neural_costs"), full)
        measurements = set(verify.supplemental("measurements"))
        self.assertEqual(len(measurements), 21)
        self.assertFalse(measurements & full)
        self.assertEqual(len(measurements | full), 347)
        self.assertIn(("controls", "mosei/erasure"), measurements)
        self.assertIn(("matched", "crema/latency"), measurements)

    def test_table_ids_and_real_rows(self):
        ids = w.read(w.SOURCE / "protocol/table_ids.json")
        self.assertEqual(len(ids), 88)
        self.assertEqual(
            {value for tag, value in ids.items() if tag.startswith("selected/")},
            {f"S{n}" for n in range(2, 29)},
        )
        self.assertEqual(sum(k.startswith("full/") for k in ids), 51)
        for lang in ("en", "zh"):
            got = tables.collect(lang)
            self.assertEqual(
                set(got), {tag.split("/")[0] + "/" + k for tag, k in ids.items()}
            )
            self.assertEqual(len([k for k in got if k.startswith("main/")]), 10)
            with tempfile.TemporaryDirectory() as d:
                tables.write_rows(d, lang)
                for key, rows in got.items():
                    with (Path(d) / (key + ".csv")).open(encoding="utf-8") as file:
                        self.assertEqual(len(list(csv.reader(file))), len(rows))

    def test_evidence_map(self):
        # A routing test with local fixtures, separate from neural-network reproduction.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for stage in ("matched", "withdrawal", "controls", "decoder"):
                (root / stage).mkdir()
                (root / stage / "tables").symlink_to(
                    claims.REF / stage, target_is_directory=True
                )
            for ds in claims.DOMAINS:
                w.write(
                    root / "matched/outputs" / ds / "matched.json",
                    {"original_restored": True},
                )
            with redirect_stdout(io.StringIO()):
                for key in (
                    *claims.DOMAINS,
                    "folds",
                    "abstract",
                    "disjoint",
                    "budgets",
                    "controls",
                    "trained",
                    "measurements",
                    "full",
                    "qwen",
                    "decoder",
                ):
                    verify.compare_run(root, key, 0.0)
                (root / "matched/outputs/sims2/matched.json").write_text(
                    '{"original_restored":false}'
                )
                with self.assertRaises(AssertionError):
                    verify.compare_run(root, "sims2", 0.0)

    def test_synthetic_withdrawal(self):
        for x in (-100, -0.8, -0.1, 0.0, 0.3, 1, 40):
            self.assertAlmostEqual(pair(x), x)
        self.assertAlmostEqual(gated_pair(0.8), 0.8)
        self.assertAlmostEqual(gated_pair(0.8, -1), 0.0)
        self.assertAlmostEqual(forward("dedicated"), forward("mixed"))
        wanted = forward("dedicated", vision=(0, 0))
        self.assertAlmostEqual(forward("dedicated", 1), wanted)
        self.assertTrue(all(abs(forward("mixed", i) - wanted) > 0.09 for i in (0, 1)))


class Protocol(unittest.TestCase):
    def test_pinned_inventory(self):
        db = inputs.sources()
        core = w.read(w.SOURCE / "protocol/core.json")
        for name, digest in w.inventory().items():
            self.assertRegex(digest, r"^(?:[a-f0-9]{40}|[a-f0-9]{64})$")
            if name == "mosei.pkl":
                continue
            rec = db[name]
            self.assertRegex(rec["commit"], r"^[a-f0-9]{40}$")
            self.assertGreater(rec["size"], 0)
            self.assertNotIn("..", Path(name).parts)
            self.assertFalse(Path(name).is_absolute())
            if len(rec["digest"]) == len(digest):
                self.assertEqual(rec["digest"], digest)
        self.assertEqual(len([k for k in db if k.startswith("mosei/")]), 13)
        self.assertEqual(
            sum(rec["size"] for k, rec in db.items() if k.startswith("mosei/")),
            13652131313,
        )
        self.assertIn("Qwen3-8B/tokenizer_config.json", core)
        self.assertIn("1658cd342dff", inputs.tree_url())

    def test_all_paths_and_procedures(self):
        for p in (w.SOURCE / "experiments").glob("*/*.py"):
            ast.parse(p.read_text(encoding="utf-8"), filename=p.name)
        for profile in PROFILES:
            p = pipeline(profile)
            self.assertGreater(len(p.tasks), 0)
            self.assertTrue(w.required(p.inputs))
            keys = []
            for b, step, opts in p.tasks:
                self.assertTrue(
                    (w.SOURCE / "experiments" / b / (step + ".py")).is_file(), step
                )
                keys.append("-".join((b, step, *opts)).replace("/", "_"))
                if b == "decoder" or step.startswith("qwen"):
                    self.assertEqual(p.cmd(b, step, opts)[0], "decoder-python")
            self.assertEqual(len(keys), len(set(keys)))
            with redirect_stdout(io.StringIO()):
                inputs.list_inputs(profile)

    def test_dependency_order(self):
        plan = pipeline("full").tasks

        def pos(a, b, *c):
            return plan.index((a, b, c))

        for name in ("sims2", "crema"):
            first = pos("matched", "stats3", name)
            last = pos("matched", "human3", name)
            for mode in ("dedicated_ridge", "dedicated_initial"):
                i = pos("matched", "shuffles3", name, mode)
                self.assertTrue(first < i < last)
        self.assertLess(pos("matched", "human3", "crema"), pos("matched", "primary3"))
        self.assertLess(pos("controls", "geometry5"), pos("controls", "residual5"))
        self.assertLess(
            pos("matched", "stats3", "crema_transfer"), pos("matched", "paired_gains3")
        )
        self.assertLess(
            pos("controls", "qwen_program5"), pos("controls", "qwen_diagnostics5")
        )
        self.assertLess(pos("text", "fetch_preserve"), pos("decoder", "inputs6"))
        self.assertLess(pos("decoder", "inputs6"), pos("decoder", "audit6"))
        for profile in (
            "sims2",
            "folds",
            "meld",
            "crema",
            "abstract",
            "disjoint",
            "compact",
            "interpretability",
            "budgets",
            "timing",
            "controls",
            "qwen",
        ):
            self.assertFalse(
                any(
                    s in ("supervised_control", "neural5", "lora_folds5")
                    for b, s, v in pipeline(profile).tasks
                )
            )

    def test_no_write_plan_and_missing_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "run"
            assets = Path(d) / "assets"
            assets.mkdir()
            with redirect_stdout(io.StringIO()):
                pipeline("full", root, assets, plan=True).run()
                self.assertFalse(root.exists())
                with self.assertRaises(FileNotFoundError):
                    pipeline("sims2", root, assets).run()
            self.assertFalse(root.exists())

    def test_atomic_no_replace(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out"
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with inputs.staged(p) as stage:
                    stage.write_text("partial")
                    raise RuntimeError("interrupted")
            self.assertFalse(p.exists())
            with inputs.staged(p) as stage:
                stage.write_text("complete")
            with self.assertRaises(FileExistsError):
                with inputs.staged(p):
                    self.fail()
            self.assertEqual(p.read_text(), "complete")

    def test_sealed_work_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve() / "run"
            files = root.parent / "inputs"
            files.mkdir()
            with self.assertRaises(ValueError):
                w.initialize(files / "run", files)
            w.initialize(root, files)
            self.assertEqual(w.namespace(root), files)
            with self.assertRaises(FileExistsError):
                w.initialize(root, files)
            p = pipeline("sims2", root, files)
            p.assets = files
            with patch(
                "reproduce.subprocess.call", return_value=0
            ) as start, redirect_stdout(io.StringIO()):
                p.execute(*p.tasks[0])
                p.execute(*p.tasks[0])
                self.assertEqual(start.call_count, 1)
                next((root / "logs").glob("*.log")).write_text("changed")
                with self.assertRaises(ValueError):
                    p.execute(*p.tasks[0])
            (root / "base/src/native.py").write_text("changed")
            with self.assertRaises(ValueError):
                w.namespace(root)


if __name__ == "__main__":
    unittest.main()
