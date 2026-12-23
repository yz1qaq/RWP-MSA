"""End-to-end and negative checks for the analytic experiments. No data or GPU."""

import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import paper


ROOT = Path(__file__).resolve().parents[1]
PY = [sys.executable, "-B"]
RUN = ["bash", "followup/replay_all.sh"]


def command(*args, ok=True, **kwargs):
    p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, **kwargs)
    if (p.returncode == 0) != ok:
        raise AssertionError((args, p.returncode, p.stdout, p.stderr))
    return p


class Followup(unittest.TestCase):
    def test_cli_and_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "audit"
            command(*PY, "paper.py", "--out", out)
            d = json.loads((out / "headline.json").read_text(encoding="utf-8"))
            result = json.loads((out / "followup.json").read_text(encoding="utf-8"))
            self.assertEqual(result["base_extension_aggregates"], 121)
            self.assertEqual(d["standard_clips"], 10754)
            self.assertEqual(d["deletion_comparisons"], 43016)
            self.assertEqual([r["disagreements"] for r in d["standard"]], [9, 35, 21, 38])
            self.assertEqual([round(r["dedicated_vp_percent"], 2) for r in d["standard"]],
                             [1.05, 1.68, 1.05, 0.80])
            self.assertEqual([round(r["mixed_vp_median_percent"], 2) for r in d["standard"]],
                             [50.01, 50.05, 50.06, 50.13])
            v = d["v2_video_folds"]
            self.assertEqual((v["clips"], v["sources"]), (4403, 145))
            self.assertEqual(tuple(round(v["gains_in_points"][k], 2) for k in ("F1", "acc")),
                             (2.96, 3.32))
            self.assertEqual((v["conflicts"], v["agrees_with_rule"], v["agrees_with_visual_rating"]),
                             (478, 476, 358))
            with (out / "figures/figure6.csv").open(encoding="utf-8", newline="") as f:
                grid = list(csv.DictReader(f))
            self.assertEqual([int(r["transfer_pct"]) for r in grid], [0, 10, 25, 50, 75, 100])
            self.assertEqual(grid[0]["reciprocal_rule_count"], "283")
            with (out / "figures/figure8.tsv").open(encoding="utf-8", newline="") as f:
                values = list(csv.reader(f, delimiter="\t"))
            self.assertEqual([r[0] for r in values], ["v2", "MOSEI", "MELD"])
            self.assertEqual(values[1][1:], ["94.67", "99.21", "65.18", "65.05"])
            p = command(*PY, "paper.py", "--out", out, ok=False)
            self.assertIn("new path", p.stderr)

    def test_mutated_response(self):
        read = paper.rows
        for table, field, expected in [("matrix_summary_sims2", "full_differences", "Class mismatch"),
                                       ("matrix_axes_sims2", "TP", "Inconsistent VP")]:
            def altered(name, folder):
                data = read(name, folder)
                if name == table:
                    test = {"layout": "mix5"}
                    if field == "TP":
                        test["axis"] = "VP"
                    paper.unique(data, **test)[field] = "999999"
                return data
            with patch.object(paper, "rows", altered):
                with self.assertRaisesRegex(ValueError, expected):
                    paper.standard("sims2")

    def test_incomplete_replay_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "matrix-comparison"):
                paper.check_replay(Path(tmp))
            Path(tmp, "matrix-comparison.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "comparison.json"):
                paper.check_replay(Path(tmp))

    def test_digest_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            clone = Path(tmp) / "followup"
            shutil.copytree(ROOT / "followup", clone)
            table = clone / "addon/reference/cross_sign.csv"
            with table.open("a", encoding="utf-8") as f:
                f.write("unexpected\n")
            self.assertIn("cross_sign.csv", command(*PY, clone / "verify.py", ok=False).stderr)

    def test_fresh_paths(self):
        self.assertIn("outside", command(*PY, "paper.py", "--out",
                                        ROOT / "should-never-be-created", ok=False).stderr)
        self.assertIn("without -O", command(*PY, "-O", "paper.py", ok=False).stderr)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("python3"), "needs Bash and python3")
    def test_model_plan_and_guards(self):
        s = command(*RUN, "--plan").stdout
        plan, end = json.JSONDecoder().raw_decode(s.strip())
        self.assertEqual(len(plan["jobs"]), 51)
        self.assertTrue({"matr-mosei", "qfull", "prompt8b"} <= plan["jobs"].keys())
        self.assertIn("17 transfer", s.strip()[end:])
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, ENCODER_PYTHON=sys.executable, DECODER_PYTHON=sys.executable,
                       PAIR_PYTHON=sys.executable, GPUS="0", BASE_RUN=tmp, CREMA_RUN=tmp,
                       TRAINED_PATCH_ROOT=tmp, ASSETS=tmp, OUT=tmp)
            self.assertIn("OUT must be new", command(*RUN, env=env, ok=False).stderr)
            env["OUT"] = str(Path(tmp) / "nested")
            self.assertIn("outside", command(*RUN, env=env, ok=False).stderr)
            env["GPUS"] = "1,1"
            self.assertIn("distinct", command(*RUN, env=env, ok=False).stderr)
            self.assertFalse(Path(env["OUT"]).exists())

    def test_followup_links(self):
        for doc in (ROOT / "followup").rglob("README.md"):
            for link in re.findall(r"\[[^\]]+\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
                if not link.startswith("https://"):
                    p = (doc.parent / link.split("#")[0]).resolve()
                    self.assertTrue(p.is_relative_to(ROOT) and p.exists(), (doc.name, link))


if __name__ == "__main__":
    unittest.main()
