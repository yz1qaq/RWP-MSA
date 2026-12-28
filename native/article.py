"""Export the rounded evidence in the article's eleven tables. Offline, standard library only."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

import audit

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
DATA = ROOT / "followup/addon/reference"
NAMES = {"sims2": "v2", "mosei": "MOSEI", "meld": "MELD", "crema": "CREMA-D"}


def table(key):
    with (ROOT / "followup/tables" / (key + ".csv")).open(
        encoding="utf-8-sig", newline=""
    ) as src:
        return list(csv.reader(src))


def read(csv_name):
    with (DATA / (csv_name + ".csv")).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def f2(x):
    return f"{float(x):.2f}"


def performance(c):
    """Recalculate I, III and IV from per-layout and per-axis summaries."""
    scores, layouts, span = [], [], []
    for task, short in NAMES.items():
        rows = {r["layout"]: r for r in read("matrix_summary_" + task)}
        d = rows["dedicated"]
        ci = {
            r["measure"]: r
            for r in read("matrix_intervals_" + task)
            if r["layout"] == "dedicated"
        }

        def interval(k):
            a = ci[k]
            assert int(a["draws"]) == 5000 and math.isclose(
                float(a["point"]), float(d[k])
            )
            return f"{f2(a['point'])} [{f2(a['lower'])},{f2(a['upper'])}]"

        n = int(d["n"])
        scores.append(
            [
                short,
                f"{n:,}/{int(d['eligible']):,}",
                f2(d["text_F1"]) + "/" + f2(d["text_acc"]),
                f2(d["F1"]) + "/" + f2(d["acc"]),
                interval("delta_F1"),
                interval("delta_acc"),
                f2(d["match"]),
                f"{int(d['deletion_misses']):,}/{4 * n:,}",
            ]
        )
        mix = statistics.median(float(rows[f"mix{i}"]["VP_E6"]) for i in range(10))
        axes = ("AP", "AN", "VP", "VN")
        layouts.append(
            [
                short,
                *(f2(d[tag + "_E6"]) for tag in axes),
                f2(mix),
                f2(rows["compact"]["VP_E6"]),
            ]
        )
        series = [
            c["span_test_" + task][k]["axes"] for k in ("initial", "span", "full")
        ]
        assert all(
            {a["action"] for a in s} == set(axes) and len(s) == 4 for s in series
        )
        for a in series[-1]:
            assert math.isclose(a["E"], float(d[a["action"] + "_E6"]), abs_tol=1e-8)
        span.append(
            [
                short,
                *(f2(max(a["E"] for a in s)) for s in series),
                *(str(sum(a["disagreements"] for a in s)) for s in series),
            ]
        )
        assert int(span[-1][-1]) == int(d["deletion_misses"])
    return {
        "I": (
            [
                "corpus",
                "n/eligible",
                "text_f1/acc",
                "full_f1/acc",
                "gain_f1 [ci]",
                "gain_acc [ci]",
                "match",
                "gaps/decisions",
            ],
            scores,
        ),
        "III": (["corpus", *axes, "VP_mixed", "VP_compact"], layouts),
        "IV": (
            [
                "corpus",
                "initial_E",
                "span_E",
                "full_E",
                "initial_gaps",
                "span_gaps",
                "full_gaps",
            ],
            span,
        ),
    }


def prior_tables():
    """Keep published rounding. Separate the two panels of II and mark inapplicable cells in X."""
    folds = table("IX")
    assert folds[3][:3] == ["VP", "D", "M"]
    layout = folds[4:]
    for r in layout:
        v = re.findall(r"-?\d+\.\d+", r[-1])
        assert len(v) == 3
        r[-1] = f"{v[0]} [{v[1]},{v[2]}]"
    methods = table("XI")
    assert methods[-1][0] == "Pooled MAG"
    for j in (2, 5, 8):
        methods[-1][j] = "--"
    votes = table("X")
    for i, row in enumerate(votes):
        if not row[0]:
            assert i > 0
            row[0] = votes[i - 1][0]
    return {
        "IIa": (
            ["data", "text_f1/acc", "full_f1/acc", "gain_f1", "gain_acc"],
            folds[:3],
        ),
        "IIb": (["data", "dedicated", "mixed", "mixed_minus_dedicated [ci]"], layout),
        "V": (["split", "pair", "hits/n", "rate", "permutation", "p"], votes),
        "X": (
            [
                "method",
                *(
                    f"{ds}_{q}"
                    for ds in ("v2", "mosei", "meld")
                    for q in ("f1/acc", "E", "time")
                ),
            ],
            methods,
        ),
        "XI": (
            ["data", "fp32_f1/acc", "fp32_E12", "bf16_f1/acc", "bf16_E12", "bf16_E14"],
            table("XII"),
        ),
    }


def vision(d):
    """Full-model BF16 results for VI. Real-arithmetic, fixed-state bounds for VIII."""
    budget, bounds = [], []
    for key, name in (("gray", "Gray"), ("noimage", "No image")):
        a = d["effect_direct_joint_" + key]
        assert a["direct"] and a["n"] == 4088
        for k in (16, 64, 256):
            fields = [name, str(k)]
            for variant in ("distinct", "joint", "random"):
                r = a["rows"][variant + str(k)]
                fields.extend((f2(r["fit"]), f2(max(r["rp"], r["rn"]))))
            budget.append(fields)
        for label, z in (("Separate", "distinct64"), ("Joint", "joint64")):
            fields = [name, label]
            r = d["bound_joint_" + key][z]["real"]
            assert len(r) == 2
            for v in r:
                # Never round the lower bound up.
                fields.extend(
                    [
                        f2(math.floor(v["bound"] * 10000) / 100),
                        f2(v["real_error"] * 100),
                    ]
                )
            bounds.append(fields)
    return {
        "VI": (
            [
                "reference",
                "k",
                *(
                    f"{z}_{p}"
                    for z in ("separate", "joint", "shuffled")
                    for p in ("fit", "worst")
                ),
            ],
            budget,
        ),
        "VIII": (["reference", "fit", "bound_P", "mask_P", "bound_N", "mask_N"], bounds),
    }


def additional_tables(d):
    """VII pools five refits. IX instead uses the original split and reference changes."""
    sys.path.insert(0, str(ROOT))
    try:
        from sharing.tables import article_rows
    finally:
        sys.path.pop(0)
    refits, hybrids = article_rows()
    for (ref, arm), pair in hybrids.items():
        key = "distinct64" if arm == "separate" else "joint64"
        record = d["effect_direct_joint_" + ref]["rows"][key]
        if pair != [f2(record["hybrid_0"]), f2(record["hybrid_1"])]:
            raise ValueError(f"Common target mismatch for {ref} {arm}")
    names = {"gray": "Gray", "noimage": "No image"}
    selectors = {"alt": "Alt.", "somp": "SOMP"}
    columns = [
        f"{arm}_{metric}" for arm in ("separate", "cap5", "cap10", "joint")
        for metric in ("fit", "worst")
    ]
    return {
        "VII": (
            ["reference", "selection", *columns],
            [[names[ref], selectors[sel], *v] for (ref, sel), v in refits.items()],
        ),
        "IX": (
            ["reference", "program", "hybrid_P", "hybrid_N"],
            [[names[ref], arm.capitalize(), *v] for (ref, arm), v in hybrids.items()],
        ),
    }


def export(dest):
    if dest.is_symlink() or dest.exists() or dest.resolve().is_relative_to(ROOT):
        raise ValueError("Choose a new directory outside the repository")
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        path = ROOT / name
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(ROOT)
            or hashlib.sha256(path.read_bytes()).hexdigest() != h
        ):
            raise ValueError("Release digest mismatch for " + name)
    audit.check_manifest()
    ref = HOME / "reference"
    c, d = (
        json.loads((ref / (k + ".json")).read_text(encoding="utf8"))
        for k in ("controlled", "native")
    )
    audit.check_controlled(c)
    audit.check_native(d)
    tables = {**performance(c), **prior_tables(), **vision(d), **additional_tables(d)}
    expected = {
        "I": 4,
        "IIa": 3,
        "IIb": 3,
        "III": 4,
        "IV": 4,
        "V": 6,
        "VI": 6,
        "VII": 4,
        "VIII": 4,
        "IX": 4,
        "X": 8,
        "XI": 4,
    }
    assert set(tables) == set(expected)
    dest.mkdir(mode=0o700)
    for name, count in expected.items():
        header, rows = tables[name]
        assert len(rows) == count and all(len(r) == len(header) for r in rows), name
        path = dest / (name + ".csv")
        with path.open("x", encoding="utf-8", newline="") as file:
            csv.writer(file, lineterminator="\n").writerows([header, *rows])
        print(name, count, "rows", hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    if sys.version_info < (3, 10) or not __debug__:
        raise SystemExit("Use ordinary Python 3.10+ with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, required=True, help="New directory outside the repository"
    )
    export(p.parse_args().out)


if __name__ == "__main__":
    main()
