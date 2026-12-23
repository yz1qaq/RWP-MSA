"""Recompute the reported headline metrics with the standard library."""

import csv
import math
import statistics
from pathlib import Path

REF = Path(__file__).resolve().parents[1] / "reference"
AXES = ("AP", "AN", "VP", "VN")
STATE = "dedicated_ridge"
DOMAINS = ("sims2", "meld", "crema")
DISPLAY = {"sims2": "CH-SIMS v2", "meld": "MELD", "crema": "CREMA-D"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rows(name, work=None, **filters):
    root = REF
    if work:
        stage, key = name.split("/", 1)
        root = Path(work) / stage / "tables"
        name = key
    items = read(root / (name + ".csv"))
    return [r for r in items if all(r[k] == str(v) for k, v in filters.items())]


def one(name, work=None, **filters):
    hit = rows(name, work, **filters)
    if len(hit) != 1:
        raise ValueError((name, filters, len(hit)))
    return hit[0]


def close(x, y, tol=1.0e-8):
    if not math.isclose(float(x), float(y), abs_tol=tol, rel_tol=0):
        raise ValueError(f"Discrepant numbers {x} and {y}")


def measures(cm):
    """Macro-F1, accuracy in percent. Each row is a true class."""
    n = len(cm)
    if n not in (2, 3) or any(len(r) != n for r in cm):
        raise ValueError("Expected a 2x2 or 3x3 matrix")
    vals = [x for row in cm for x in row]
    if not all(isinstance(x, int) and x >= 0 for x in vals) or not sum(vals):
        raise ValueError("Bad counts")
    f = []
    for k in range(n):
        den = sum(cm[k]) + sum(r[k] for r in cm)
        f.append(2 * cm[k][k] / den if den else 0.0)
    return 100 * sum(f) / n, 100 * sum(cm[i][i] for i in range(n)) / sum(vals)


def from_cm(row, prefix):
    cm = [[int(row[f"{prefix}cm{i}{j}"]) for j in range(3)] for i in range(3)]
    close(sum(map(sum, cm)), row["n"])
    f, acc = measures(cm)
    close(f, row[prefix + "f1"])
    close(acc, row[prefix + "acc"])
    return f, acc


def corpus(key, work=None):
    table = rows("matched/" + key + "/classification", work)
    for r in table:
        f, a = from_cm(r, "")
        t, b = from_cm(r, "text_")
        close(f - t, r["gain_f1"])
        close(a - b, r["gain_acc"])
        close(a - b, 100 * (int(r["corrected"]) - int(r["spoiled"])) / int(r["n"]))
    s = one("matched/" + key + "/classification", work, state=STATE)
    err = rows("matched/" + key + "/responses", work)
    for item in err:
        # The two columns are already root mean squares.
        for axis in AXES:
            close(
                100 * float(item["err_" + axis]) / float(item["den_" + axis]),
                item[axis],
            )
        close(max(float(item[x]) for x in AXES), item["E"])
    trials = losses = 0
    for u in AXES:
        r = one("withdrawal/" + key + "/decisions", work, state=STATE, action=u)
        close(r["n"], s["n"])
        close(float(r["after"]), int(r["before"]) + int(r["new"]) - int(r["resolved"]))
        close(r["ideal_pct"], 100 * int(r["ideal_errors"]) / int(r["n"]))
        trials += int(r["n"])
        losses += int(r["ideal_errors"])
    return dict(
        n=int(s["n"]),
        text_f1=float(s["text_f1"]),
        text_acc=float(s["text_acc"]),
        f1=float(s["f1"]),
        acc=float(s["acc"]),
        gain_f1=float(s["gain_f1"]),
        gain_acc=float(s["gain_acc"]),
        mismatches=losses,
        withdrawals=trials,
    )


def folds(work=None):
    path = "withdrawal/sims2_group5/"
    split = rows(path + "cv_splits", work)
    assert len(split) == 5 and all(int(r["overlap"]) == 0 for r in split)
    summary = rows(path + "cv_summary", work)
    q = {r["model"]: r for r in summary}
    d = q["dedicated"]
    close(sum(int(r["ntest"]) for r in split), d["n"])
    close(sum(int(r["ngtest"]) for r in split), d["ng"])
    for row in summary:
        if row["model"] == "mixed_median":
            continue
        for axis in AXES:
            close(row[axis + "_E"], max(float(row[axis + "_" + k]) for k in AXES))
        for m in ["f1", "acc"]:
            close(float(row[m]) - float(row["text_" + m]), row["gain_" + m])
    mixture = [q["mix" + str(k)] for k in range(10)]
    val = statistics.median(float(m["VP_E"]) for m in mixture)
    close(val, q["mixed_median"]["VP_E"])
    return dict(
        f1_gain=float(d["gain_f1"]),
        acc_gain=float(d["gain_acc"]),
        dedicated=float(d["VP_E"]),
        mixed_median=val,
        n=int(d["n"]),
        sources=int(d["ng"]),
    )


def cue(work=None):
    a = one(
        "matched/sims2/human",
        work,
        cue="V",
        scope="opposite_text",
        effect="direct_ridge",
    )
    close(100 * int(a["correct"]) / int(a["n"]), a["obs"])
    return int(a["correct"]), int(a["n"])


def validate_reference():
    results = {ds: corpus(ds) for ds in DOMAINS}
    v = results["sims2"]
    assert [
        round(v[k], 2)
        for k in ("text_f1", "text_acc", "f1", "acc", "gain_f1", "gain_acc")
    ] == [52.73, 73.89, 57.86, 78.43, 5.13, 4.55]
    got = sum(x["mismatches"] for x in results.values())
    n = sum(x["withdrawals"] for x in results.values())
    assert (got, n) == (67, 24380)
    f = folds()
    assert [
        round(f[k], 2) for k in ("f1_gain", "acc_gain", "dedicated", "mixed_median")
    ] == [2.80, 3.29, 1.14, 50.02]
    assert cue() == (101, 123)
    o = one("controls/inputs", dataset="sims2", split="test")
    assert (int(o["overlap"]), int(o["sources"])) == (127, 142)
    mixed = rows("controls/matched/score_agreement", series="sims2_group5")
    runs = [r for r in mixed if r["arm"].startswith("mix")]
    assert len(runs) == 10 and all(
        int(r["full_mismatch"]) == 0 and int(r["n"]) == f["n"] for r in runs
    )
    for ds, m in results.items():
        print(
            f"{DISPLAY[ds]:12} F1 {m['text_f1']:.2f} -> {m['f1']:.2f} ({m['gain_f1']:+.2f})   "
            f"Acc {m['text_acc']:.2f} -> {m['acc']:.2f} ({m['gain_acc']:+.2f})   "
            f"withdrawal disagreements {m['mismatches']}/{m['withdrawals']}"
        )
    print(
        f"Standard CH-SIMS v2: {o['overlap']}/{o['sources']} test videos also in train. Visual direction {cue()[0]}/{cue()[1]}."
    )
    print(
        f"Disjoint videos: F1 {f['f1_gain']:+.2f}, Acc {f['acc_gain']:+.2f} points. VP joint error {f['dedicated']:.2f}% vs {f['mixed_median']:.2f}% (median of ten)."
    )
    print(f"Ideal deletion vs restoration: {got}/{n} decisions disagree.")
    return dict(standard=results, disjoint=f, visual=cue(), withdrawal=[got, n])
