"""Audit the reference release and optionally a local reproduction. Python 3.10+."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from checks import claims, decoder_rows, resources, tables

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"
COUNT_FIELDS = {
    "n",
    "ng",
    "groups",
    "movable",
    "sources",
    "disagreements",
    "ideal_errors",
    "correct",
    "wrong",
    "wrong_to_right",
    "right_to_wrong",
    "resolved",
    "new",
    "mismatch_count",
    "before",
    "after",
    "seed",
    "test",
    "held_out_sources",
    "steps",
    "epochs",
    "best_epoch",
    "training_examples",
    "validation_examples",
    "forward_changes",
    "argmax_changes",
    "params",
    "total_params",
    "runs",
    "backprop",
    "optimizer_steps",
    "probes",
    "storage_B",
    "tensor_B",
    "checkpoint_B",
}


def check_files():
    expected = {}
    for item in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        h, k = item.split("  ", 1)
        if k in expected or ".." in Path(k).parts or Path(k).is_absolute():
            raise ValueError(k)
        expected[k] = h
    for k, h in expected.items():
        f = ROOT / k
        if f.is_symlink() or hashlib.sha256(f.read_bytes()).hexdigest() != h:
            raise ValueError("File digest mismatch: " + k)
    sets = list(REFERENCE.rglob("*.csv"))
    assert {p.relative_to(ROOT).as_posix() for p in sets} == {
        k for k in expected if k.startswith("reference/") and k.endswith(".csv")
    }
    total = 0
    for path in sets:
        data = claims.read(path)
        assert data and all(
            None not in r and None not in r.values() for r in data
        ), path
        total += len(data)
    print(
        f"Checked {len(expected)} files. {total:,} aggregate rows across {len(sets)} CSVs."
    )


def field_diagnostic(name, column, x, y, left, right):
    """Classify possible diagnostic drift. Never apply these rules to performance metrics."""
    if name == "controls/neutral_decisions" and column == "delta":
        # This is the maximum logit deviation of the native model from cached replay
        # on 32 inputs. The original forward check bounds each maximum by 0.005.
        if (
            0 <= x < 0.005
            and 0 <= y < 0.005
            and abs(x - y) <= 1e-5
            and left.get("changed") == right.get("changed") == "0"
            and left.get("n_audit") == right.get("n_audit") == "32"
        ):
            return "native_score_maximum"
    if (
        name
        in {
            f"withdrawal/{k}/{t}"
            for k in claims.DOMAINS
            for t in ("gate", "gate_differences")
        }
        and column in {"E", "target", "E_lo", "E_hi", "target_lo", "target_hi"}
        and abs(x - y) <= 1e-6
        and f"{x:.2f}" == f"{y:.2f}"
    ):
        return "gate_response"
    return None


def compare(
    a,
    b,
    tolerance,
    *,
    exclude_qwen=False,
    table="",
    entry=None,
    fp32=False,
    measurements=False,
):
    """Compare released columns in order. Generated private columns stay out of reports."""
    x, y = claims.read(a), claims.read(b)
    if exclude_qwen:
        x = [
            r
            for r in x
            if not any(
                r.get(field, "").startswith("qwen_")
                for field in ("model", "first", "second")
            )
        ]
    if (
        len(x) != len(y)
        or not x
        or not set(x[0]) <= set(y[0])
        or any(None in row or None in row.values() for row in y)
    ):
        raise ValueError(f"Unexpected shape in {b}")
    if entry is None:
        entry = {}
    entry.update(
        rows=len(x),
        columns=len(x[0]),
        maximum=0.0,
        issues=[],
        issues_total=0,
        diagnostics=[],
        diagnostics_total=0,
    )

    def record(category, row, key, reason, left=None, right=None):
        entry[category + "_total"] += 1
        if len(entry[category]) >= 200:
            return
        detail = {"csv_row": row, "field": key, "reason": reason}
        if left is not None:
            detail.update(
                reference=left, observed=right, absolute_error=abs(left - right)
            )
        entry[category].append(detail)

    variable = resources.host_fields(table, x[0]) if measurements else []
    if measurements:
        if not variable or len(variable) == len(x[0]):
            raise ValueError("Invalid set of variable fields")
        entry["host_columns"] = variable
        entry["compared_columns"] = len(x[0]) - len(variable)
    for i, (left, right) in enumerate(zip(x, y), start=2):
        if measurements:
            for key, reason in resources.invalid_readings(variable, left, right):
                record("issues", i, key, reason)
        for name, v in left.items():
            if name in variable:
                continue
            u = right[name]
            if u == v:
                continue
            try:
                m, n = float(v), float(u)
            except (ValueError, TypeError):
                record("issues", i, name, "label_or_type")
                continue
            d = abs(m - n)
            if not math.isfinite(d):
                record("issues", i, name, "nonfinite")
                continue
            entry["maximum"] = max(entry["maximum"], d)
            is_count = (
                name in COUNT_FIELDS
                or name
                in {"changed", "n_audit", "flips", "seeds", "f1_valid", "acc_valid"}
                or (name.startswith("cm") and name[2:].isdigit())
                or (name.startswith("text_cm") and name[7:].isdigit())
            )
            if d <= tolerance and not (is_count and d):
                continue
            reason = field_diagnostic(table, name, m, n, left, right)
            if fp32 and reason:
                record("diagnostics", i, name, reason, m, n)
            else:
                record(
                    "issues",
                    i,
                    name,
                    reason or ("count" if is_count else "value"),
                    m,
                    n,
                )
    if entry["issues_total"]:
        sample = [(r["csv_row"], r["field"]) for r in entry["issues"][:4]]
        raise ValueError(
            f"{b} has {entry['issues_total']} mismatches. First differing rows and columns: {sample}"
        )
    return entry["maximum"]


def compare_run(work, scope, tol, *, report=None, fp32=False):
    inventory = []
    targets = (
        claims.DOMAINS if scope in ("abstract", "disjoint", "budgets") else [scope]
    )
    if scope in ("controls", "trained", "full", "measurements"):
        if scope == "full":
            for key in claims.DOMAINS:
                receipt = json.loads(
                    (work / "matched/outputs" / key / "matched.json").read_text()
                )
                if receipt.get("original_restored") is not True:
                    raise ValueError(f"Restoration check failed for {key}")
        return score_tables(
            work, list(supplemental(scope)), scope, tol, report=report, fp32=fp32
        )
    if scope not in ("folds", "decoder", "qwen"):
        for k in targets:
            model = claims.corpus(k, work)
            original = claims.corpus(k)
            for key in model:
                claims.close(model[key], original[key], tol)
            if k == "sims2":
                assert claims.cue(work) == claims.cue()
            state = json.loads(
                (work / "matched/outputs" / k / "matched.json").read_text()
            )
            assert state["original_restored"] is True
            for part, name in [
                (
                    "matched",
                    "classification responses fixed paired_E paired_scores tails",
                ),
                ("withdrawal", "decisions margins decision_pairs actions_pooled"),
            ]:
                inventory.extend((part, k + "/" + stem) for stem in name.split())
            if k != "meld":
                inventory.extend(
                    ("matched", k + "/" + stem)
                    for stem in "human conditional swapped permutation".split()
                )
            if k == "crema":
                inventory.append(("matched", "crema/primary"))
            print("Verified", claims.DISPLAY[k], model)
    if scope in ("abstract", "folds", "disjoint", "budgets"):
        a = claims.folds(work)
        for k, v in claims.folds().items():
            claims.close(a[k], v, tol)
        inventory.extend(
            ("withdrawal", "sims2_group5/cv_" + k)
            for k in ["summary", "pairs", "splits", "cues", "folds"]
        )
        print("Verified source-disjoint folds", a)
    if scope in ("disjoint", "budgets"):
        for name in ("sims2_new5", "meld_group5"):
            for key in ("folds", "pairs", "splits", "summary"):
                inventory.append(("withdrawal", name + "/cv_" + key))
            split = claims.rows("withdrawal/" + name + "/cv_splits", work)
            assert len(split) == 5 and all(int(r["overlap"]) == 0 for r in split)
        inventory.append(("withdrawal", "sims2_new5/cv_cues"))
        inventory.extend(
            [
                ("controls", "matched/score_agreement"),
                ("controls", "matched/response_and_gap"),
            ]
        )
        for name in ("sims2_group5", "sims2_new5", "meld_group5"):
            reference = claims.one(
                "withdrawal/" + name + "/cv_summary", work, model="dedicated"
            )
            print(
                "Verified held-out sources",
                name,
                "examples",
                reference["n"],
                "groups",
                reference["ng"],
            )
    if scope == "budgets":
        for name in claims.DOMAINS:
            for key in (
                "balance",
                "budget",
                "budget_changes",
                "gate",
                "gate_differences",
                "protected",
                "selected_sets",
                "visible_actions",
                "visible_flags",
                "visible_pairs",
            ):
                inventory.append(("withdrawal", name + "/" + key))
            for key in (
                "search",
                "best_gap",
                "mixed",
                "mechanism_prediction",
                "mechanism_components",
                "mechanism_strata",
            ):
                inventory.append(("matched", name + "/" + key))
    if scope == "qwen":
        for pattern in (
            "qwen_*.csv",
            "centering_*.csv",
            "centering/*.csv",
            "readout/*.csv",
            "sims2/decoder_fold_*.csv",
            "fold_qwen.csv",
        ):
            for p in sorted((REFERENCE / "controls").glob(pattern)):
                inventory.append(
                    (
                        "controls",
                        p.relative_to(REFERENCE / "controls")
                        .with_suffix("")
                        .as_posix(),
                    )
                )
    if scope == "decoder":
        inventory.extend(
            ("decoder", p.stem) for p in sorted((REFERENCE / "decoder").glob("*.csv"))
        )
    return score_tables(work, inventory, scope, tol, report=report, fp32=fp32)


def supplemental(scope):
    """Map additional run profiles to the deterministic tables produced by each."""
    if scope in ("full", "measurements"):
        # Check stable fields of the mixed timing tables in their own scope.
        for stage, mixed in resources.MIXED.items():
            folder = REFERENCE / stage
            for file in sorted(folder.rglob("*.csv")):
                if (file.stem in mixed) == (scope == "measurements"):
                    yield stage, file.relative_to(folder).with_suffix("").as_posix()
        return
    # Do not read target values from a generated directory when defining the scope.
    for key in (
        "inputs",
        "fold_inputs",
        "prompt_decisions",
        "prompt_differences",
        "prompt_native",
        "prompt_responses",
    ):
        yield "controls", key
    for dataset in ("sims2", "meld", "mosei"):
        yield "controls", dataset + "/programs"
        if scope == "trained":
            for table in (
                "pred_seeds",
                "decisions",
                "differences",
                "withdrawal",
                "withdrawal_seeds",
                "response_rms",
            ):
                yield "controls", dataset + "/" + table
            if dataset != "mosei":
                for table in ("fold_decisions", "fold_seeds", "fold_paired"):
                    yield "controls", dataset + "/" + table


def score_tables(work, inventory, scope, tol, *, report=None, fp32=False):
    if not inventory or len(inventory) != len(set(inventory)):
        raise ValueError("Missing or duplicate verification targets")
    errors = []
    checked = []
    for stage, rel in inventory:
        src = REFERENCE / stage / (rel + ".csv")
        dst = work / stage / "tables" / (rel + ".csv")
        standalone = False
        if scope == "trained" and rel.startswith("sims2/fold_"):
            single = dst.with_name("trained_" + dst.name)
            if single.exists():
                dst = single
                standalone = True
        key = stage + "/" + rel
        entry = {"table": key, "encoder_only_folds": standalone}
        checked.append(entry)
        try:
            compare(
                src,
                dst,
                tol,
                exclude_qwen=standalone,
                table=key,
                entry=entry,
                fp32=fp32,
                measurements=scope == "measurements",
            )
            entry["status"] = "diagnostic" if entry["diagnostics_total"] else "ok"
        except (OSError, ValueError) as exc:
            entry["status"] = "failed"
            entry["error_type"] = type(exc).__name__
            errors.append(str(exc))
    n = sum(t.get("diagnostics_total", 0) for t in checked)
    issues = sum(t.get("issues_total", 0) for t in checked)
    high = max(t.get("maximum", 0.0) for t in checked)
    if report:
        data = {
            "scope": scope,
            "host_measurements_compared_for_equality": False,
            "atol": tol,
            "fp32_diagnostics": fp32,
            "checksums_sha256": hashlib.sha256(
                (ROOT / "SHA256SUMS").read_bytes()
            ).hexdigest(),
            "table_count": len(inventory),
            "failed_tables": len(errors),
            "status": "failed" if errors else ("diagnostic" if n else "ok"),
            "diagnostic_fields": n,
            "other_fields_outside_tolerance": issues,
            "strict_at_requested_tolerance": not errors and not n,
            "max_details_per_category_and_table": 200,
            "tables": checked,
        }
        with Path(report).open("x", encoding="utf8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
        print("Wrote comparison report", report)
    if n:
        print(f"{n} FP32 diagnostic fields exceed the strict tolerance.")
        for item in checked:
            if item.get("diagnostics_total", 0):
                print(
                    "  ",
                    item["table"],
                    item["diagnostics_total"],
                    "fields, maximum table difference",
                    item["maximum"],
                )
    if errors:
        raise ValueError(
            f"{len(errors)} of {len(inventory)} tables failed.\n" + "\n".join(errors)
        )
    if scope == "measurements":
        print(
            "Compared stable columns. Device, elapsed time and peak memory have no equality target."
        )
    print(f"Compared {len(inventory)} tables. Maximum absolute discrepancy {high:.3g}.")
    return checked


def main():
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument(
        "--tables",
        type=Path,
        help="Write CSV bodies for the mapped tables under a new directory",
    )
    a.add_argument(
        "--work", type=Path, help="Compare a GPU run to the archived aggregates"
    )
    a.add_argument(
        "--scope",
        choices=[
            "sims2",
            "meld",
            "crema",
            "folds",
            "abstract",
            "disjoint",
            "budgets",
            "controls",
            "trained",
            "full",
            "measurements",
            "qwen",
            "decoder",
        ],
        default="abstract",
    )
    a.add_argument(
        "--atol",
        type=float,
        default=1.0e-7,
        help="Absolute tolerance for comparisons, default 1e-7",
    )
    a.add_argument(
        "--report",
        type=Path,
        help="Write a new JSON file with comparison results and differing aggregate fields",
    )
    a.add_argument(
        "--fp32-diagnostics",
        action="store_true",
        help="Flag minor FP32 diagnostic drift separately. Keep exact decisions and the default score tolerance.",
    )
    args = a.parse_args()
    if (args.report or args.fp32_diagnostics) and not args.work:
        a.error("--report and --fp32-diagnostics need --work")
    if args.report and (
        args.report.exists()
        or args.report.is_symlink()
        or not args.report.parent.is_dir()
    ):
        a.error("Give a new report filename inside an existing directory")
    if args.fp32_diagnostics and args.atol != 1e-7:
        a.error("Use the default --atol with --fp32-diagnostics")
    if not math.isfinite(args.atol) or not 0 <= args.atol < 1:
        a.error("Use 0 <= --atol < 1")
    check_files()
    out = claims.validate_reference()
    decoder_rows.scores()
    if args.tables:
        args.tables.mkdir(parents=True, exist_ok=False)
    for lang in ["en", "zh"]:
        data = tables.collect(lang)
        if args.tables:
            tables.write_rows(args.tables / lang, lang)
        print(
            lang,
            len(data),
            "numbered tables,",
            sum(len(v) for v in data.values()),
            "rows reconstructed",
        )
    if args.tables:
        (args.tables / "claims.json").write_text(
            json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    print("Aggregate checks passed. No neural network was run by this check.")
    if args.work:
        compare_run(
            args.work.expanduser().resolve(),
            args.scope,
            args.atol,
            report=args.report,
            fp32=args.fp32_diagnostics,
        )


if __name__ == "__main__":
    main()
