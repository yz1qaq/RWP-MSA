"""Audit the reference release and optionally a local reproduction. Python 3.10+."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from checks import claims, decoder_rows, tables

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


def compare(a, b, tolerance, *, exclude_qwen=False):
    """Test the released columns in file order. Generated private columns are ignored."""
    x, y = claims.read(a), claims.read(b)
    if exclude_qwen:
        # Only the source contains the decoder rows in the encoder-only profile.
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
    offset = 0.0
    problems = []
    for i, (left, right) in enumerate(zip(x, y), start=2):
        for name, v in left.items():
            u = right[name]
            if u == v:
                continue
            try:
                m, n = float(v), float(u)
            except (ValueError, TypeError):
                problems.append((i, name))
                continue
            d = abs(m - n)
            offset = max(offset, d)
            if not math.isfinite(d) or d > tolerance or name in COUNT_FIELDS and d != 0:
                problems.append((i, name))
    if problems:
        raise ValueError(
            f"{b} has {len(problems)} mismatches. First differing rows and columns: {problems[:4]}"
        )
    return offset


def compare_run(work, scope, tol):
    inventory = []
    targets = (
        claims.DOMAINS if scope in ("abstract", "disjoint", "budgets") else [scope]
    )
    if scope in ("controls", "trained", "full"):
        if scope == "full":
            for key in claims.DOMAINS:
                receipt = json.loads(
                    (work / "matched/outputs" / key / "matched.json").read_text()
                )
                if receipt.get("original_restored") is not True:
                    raise ValueError(f"Restoration check failed for {key}")
        return score_tables(work, list(supplemental(scope)), scope, tol)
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
    score_tables(work, inventory, scope, tol)


def supplemental(scope):
    """Map additional run profiles to the deterministic tables produced by each."""
    if scope == "full":
        # The compact tables have a separate raw array scorer. Cost records include
        # host measurements. Run times and memory use are not equality targets.
        excluded = {
            "matched": {"build", "latency"},
            "withdrawal": set(),
            "controls": {
                "cost",
                "text_cost",
                "neural_costs",
                "neural_seeds",
                "erasure",
            },
            "decoder": set(),
        }
        for stage, omit in excluded.items():
            folder = REFERENCE / stage
            for file in sorted(folder.rglob("*.csv")):
                if file.stem not in omit:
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


def score_tables(work, inventory, scope, tol):
    if not inventory or len(inventory) != len(set(inventory)):
        raise ValueError("Missing or duplicate verification targets")
    high = 0.0
    errors = []
    for stage, rel in inventory:
        src = REFERENCE / stage / (rel + ".csv")
        dst = work / stage / "tables" / (rel + ".csv")
        standalone = False
        if scope == "trained" and rel.startswith("sims2/fold_"):
            single = dst.with_name("trained_" + dst.name)
            if single.exists():
                dst = single
                standalone = True
        try:
            high = max(high, compare(src, dst, tol, exclude_qwen=standalone))
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError(
            f"{len(errors)} of {len(inventory)} tables failed. "
            + "\n"
            + "\n".join(errors)
        )
    print(f"Compared {len(inventory)} tables. Maximum absolute discrepancy {high:.3g}.")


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
    args = a.parse_args()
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
        compare_run(args.work.expanduser().resolve(), args.scope, args.atol)


if __name__ == "__main__":
    main()
