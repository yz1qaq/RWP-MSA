"""Aggregate and guardrail tests for the two selectors. No model files required."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from sharing import audit, replay, tables

ROOT = Path(__file__).resolve().parents[1]


class SharingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {
            k: audit.keyed(k, audit.read(ROOT / "sharing" / "data" / (k + ".csv")))
            for k in audit.SCHEMAS
        }
        cls.original = json.loads((ROOT / "native/reference/native.json").read_text())

    def validate(self, data):
        with contextlib.redirect_stdout(io.StringIO()):
            audit.check(data, self.original)

    def test_all_combinations(self):
        self.assertEqual(sum(map(len, self.data.values())), 2560)
        self.validate(self.data)
        self.assertEqual(
            sum(int(r["n"]) for r in self.data["validation"].values()), 54720
        )

    def test_label_and_choice_guardrails(self):
        for table, key, field, value in [
            ("paths", ("gray", "alt", "penalty_3.0"), "prompt", "Q2"),
            ("policies", ("0", "gray", "alt", "5"), "kind", "joint"),
            ("pairs", ("gray", "alt", "64"), "d_fit", "-0.67"),
            (
                "validation",
                ("0", "noimage", "somp", "joint", "test", "rn"),
                "entries",
                "1",
            ),
        ]:
            with self.subTest(table=table):
                mutated = copy.deepcopy(self.data)
                mutated[table][key][field] = value
                with self.assertRaises(ValueError):
                    self.validate(mutated)

    def test_rejects_duplicate_and_nonfinite(self):
        one = next(iter(self.data["policies"].values()))
        with self.assertRaises(ValueError):
            audit.keyed("policies", [one, one.copy()])
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "bad.csv"
            p.write_text("field\nNaN\n")
            with self.assertRaises(ValueError):
                audit.read(p)

    def test_same_numbers_in_both_languages(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / lang for lang in ("en", "zh")]
            for d in roots:
                tables.export(d, d.name)
                self.assertEqual(len(list(d.glob("*.tex"))), 5)
            for p in roots[0].glob("*.tex"):

                def payload(f):
                    return [
                        line.split(" & ")[2:]
                        for line in f.read_text(encoding="utf-8").splitlines()
                        if " & " in line
                    ]

                self.assertEqual(payload(p), payload(roots[1] / p.name))
            vals = (roots[0] / "selection-rows.tex").read_text()
            self.assertIn("53.22 & 52.55 & 2.49 & 19.18", vals)
            self.assertIn("-0.66", vals)
            self.assertIn("-3.67", vals)

    def test_plan_and_resume_protect_existing_inputs(self):
        for _, script, *args in replay.STEPS:
            p = replay.HERE / "code" / script
            compile(p.read_text(), p.name, "exec")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            src = path / "base"
            (src / "data").mkdir(parents=True)
            (src / "run.json").write_text("{}")
            (src / "data/index.npz").write_bytes(b"index")
            cfg = {"ASSETS": str(path / "assets"), "VL_MODEL": str(path / "model")}
            with self.assertRaises(ValueError):
                replay.stage(src, src / "nested", cfg, False)
            out = path / "second"
            replay.stage(src, out, cfg, False)
            with self.assertRaises(FileExistsError):
                replay.stage(src, out, cfg, False)
            replay.stage(src, out, cfg, True)
            (src / "data/index.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                replay.stage(src, out, cfg, True)


if __name__ == "__main__":
    unittest.main()
