"""Exercise numerical diagnostics independently of the model environment."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import verify


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reference = self.root / "reference"
        self.work = self.root / "work"
        self.report = self.root / "report.json"
        self.tables = [("withdrawal", "crema/gate"), ("controls", "neutral_decisions")]
        self.data = [
            (
                "n,E,E_hi,decision\n250,53.10,53.22,41.00\n",
                "n,E,E_hi,decision\n250,53.1000002,53.22,41.00\n",
            ),
            (
                "n_audit,changed,delta,acc\n32,0,0.000030,77.4\n",
                "n_audit,changed,delta,acc\n32,0,0.000032,77.4\n",
            ),
        ]
        for j, (_, actual) in enumerate(self.data):
            ref, generated = self.paths(j)
            for path, text in ((ref, self.data[j][0]), (generated, actual)):
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(text, encoding="utf8")

    def paths(self, j):
        stage, name = self.tables[j]
        name += ".csv"
        return self.reference / stage / name, self.work / stage / "tables" / name

    def check(self, permit):
        with patch.object(verify, "REFERENCE", self.reference), redirect_stdout(
            io.StringIO()
        ):
            verify.score_tables(
                self.work, self.tables, "full", 1e-7, report=self.report, fp32=permit
            )

    def read(self):
        return json.loads(self.report.read_text(encoding="utf8"))

    def test_strict_failure_and_non_overwrite(self):
        with self.assertRaises(ValueError):
            self.check(False)
        log = self.read()
        self.assertEqual(log["failed_tables"], 2)
        self.assertEqual(log["other_fields_outside_tolerance"], 2)
        self.assertFalse(log["strict_at_requested_tolerance"])
        with self.assertRaises(FileExistsError):
            self.check(True)
        self.assertEqual(log, self.read())

    def test_diagnostic_has_table_row_and_bounds(self):
        self.check(True)
        log = self.read()
        self.assertEqual(log["diagnostic_fields"], 2)
        self.assertFalse(log["strict_at_requested_tolerance"])
        self.assertEqual(log["status"], "diagnostic")
        issue = log["tables"][0]["diagnostics"][0]
        self.assertEqual(
            (issue["csv_row"], issue["field"], issue["reason"]),
            (2, "E", "gate_response"),
        )
        self.assertNotIn(str(self.root), self.report.read_text(encoding="utf8"))

    def test_changes_never_hidden(self):
        for j, src, dst in [
            (0, "250", "250.00000001"),
            (0, "41.00", "41.0000002"),
            (0, "53.1000002", "53.10002"),
            (0, "53.1000002", "inf"),
            (1, "77.4", "77.4000002"),
            (1, ",0,", ",1,"),
            (1, "32,", "31,"),
            (1, "0.000032", "0.00019"),
        ]:
            with self.subTest(before=src, after=dst):
                path = self.paths(j)[1]
                path.write_text(self.data[j][1].replace(src, dst))
                with self.assertRaises(ValueError):
                    self.check(True)
                self.assertEqual(self.read()["status"], "failed")
                self.report.unlink()
                path.write_text(self.data[j][1])

    def test_display_precision_and_table_identity(self):
        for name, key, x, y in [
            ("withdrawal/meld/gate", "E", 21.2349999, 21.2350001),
            ("withdrawal/meld/budget", "E", 21.23, 21.2300002),
            ("withdrawal/meld/gate", "decision", 21.23, 21.2300002),
            ("controls/neutral_decisions", "delta", 0.005, 0.005001),
        ]:
            self.assertIsNone(
                verify.field_diagnostic(
                    name,
                    key,
                    x,
                    y,
                    {"changed": "0", "n_audit": "32"},
                    {"changed": "0", "n_audit": "32"},
                )
            )

    def test_missing_run_table(self):
        self.paths(1)[1].unlink()
        with self.assertRaises(ValueError):
            self.check(True)
        log = self.read()
        self.assertEqual(log["tables"][1]["error_type"], "FileNotFoundError")
        self.assertEqual(log["failed_tables"], 1)


class MeasurementChecks(unittest.TestCase):
    def test_latency_integrity_without_speed_targets(self):
        from checks.resources import host_fields, invalid_readings

        ref = dict(
            method="dedicated",
            n="24",
            batch="2",
            q1="1",
            ms="2",
            q3="4",
            ms_per_clip="1",
        )
        fields = host_fields("matched/meld/latency", ref)
        self.assertEqual(set(fields), {"q1", "ms", "q3", "ms_per_clip"})
        alt = dict(ref, q1="4", ms="6", q3="8", ms_per_clip="3")
        self.assertFalse(list(invalid_readings(fields, ref, alt)))
        for change in [
            dict(ms="nan"),
            dict(q1="-1"),
            dict(ms_per_clip="4"),
            dict(q3="3"),
            dict(ms=""),
            dict(q1="not measured"),
        ]:
            self.assertTrue(list(invalid_readings(fields, ref, {**alt, **change})))

    def test_stable_values_and_cost(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a", Path(folder) / "b"
            a.write_text(
                "seed,params,fit_s,peak_MiB,test_acc,forward_changes\n17,1024,2.1,400,75,0\n"
            )

            def compare(values):
                b.write_text(a.read_text().splitlines()[0] + "\n" + values + "\n")
                return verify.compare(
                    a, b, 1.0e-7, table="controls/meld/neural_seeds", measurements=True
                )

            good = "17,1024,1.7,180,75,0"
            self.assertEqual(compare(good), 0.0)
            for old, new in [
                ("1024", "2048"),
                ("1.7", "nan"),
                ("180", "-1"),
                ("75", "75.1"),
                ("75,0", "75,1"),
            ]:
                with self.assertRaises(ValueError):
                    compare(good.replace(old, new))
