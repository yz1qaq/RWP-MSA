"""Export the four sets of numeric table rows in the R17 addendum."""

import argparse
import csv
from pathlib import Path

BASE = Path(__file__).resolve().parent / "data"


def read(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(name, *keys):
    data = read(name)
    result = {tuple(row[k] for k in keys): row for row in data}
    if len(data) != len(result):
        raise ValueError(f"Duplicate key in {name}")
    return result


def export(out, lang="en"):
    out.mkdir(exist_ok=True, parents=True)
    zh = lang == "zh"
    names = ["灰图", "无图"] if zh else ["Gray", "No image"]
    alt = "交替" if zh else "Alt."
    pairs = keyed("pairs", "ref", "selection")
    pooled = keyed("pooled", "ref", "selection", "arm")
    early = keyed("early", "ref", "selection", "arm")
    prec = keyed("precision", "ref", "arm", "method")
    rows = {key: [] for key in ("selection", "refit", "earlier", "precision")}

    def pair_vals(d, k):
        return r"$%.2f\ [%.2f, %.2f]$" % tuple(
            float(d[k + s]) for s in ("", "_lo", "_hi")
        )

    for j, ref in enumerate(["gray", "noimage"]):
        if j:
            for key in rows:
                rows[key].append(r"\midrule")
        for sel in ["alt", "somp"]:
            r = pairs[ref, sel]
            label = [names[j] if sel == "alt" else "", alt if sel == "alt" else "SOMP"]
            values = [label, label, label]
            for k in ("sep_fit", "joint_fit", "sep_worst", "joint_worst"):
                values[0] = values[0] + [f"{float(r[k]):.2f}"]
            values[0] += [pair_vals(r, "d_fit"), pair_vals(r, "d_worst")]
            for arm in ("separate", "cap5", "cap10", "joint"):
                z = pooled[ref, sel, arm]
                values[1] = values[1] + [f"{float(z[k]):.2f}" for k in ("fit", "worst")]
            for arm in ("separate", "joint"):
                z = early[ref, sel, arm]
                values[2] = values[2] + [f"{float(z[k]):.2f}" for k in ("fit", "worst")]
            for k, line in zip(("selection", "refit", "earlier"), values):
                rows[k].append(" & ".join(line) + r" \\")
        for arm in ("separate", "joint"):
            label = [
                names[j] if arm == "separate" else "",
                ("分列" if zh else "Sep.")
                if arm == "separate"
                else ("联合" if zh else "Joint"),
            ]
            v = [
                float(prec[ref, arm, m]["E_undo_worst"])
                for m in ("bf16", "head32", "norm32", "down32")
            ]
            rows["precision"].append(
                " & ".join(label + [f"{x:.3f}" for x in v]) + r" \\"
            )
    for key, lines in rows.items():
        (out / (key + "-rows.tex")).write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--lang", choices=("en", "zh"), default="en")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Use a new directory for the exports")
    export(args.out, args.lang)
