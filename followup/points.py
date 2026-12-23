"""Write the data plotted in Figures 6 and 8 using standard Python."""

import argparse
import csv
from pathlib import Path

from verify import only, read


ROOT = Path(__file__).resolve().parent


def points(out, replay=None):
    transfer = replay / "transfer" if replay else ROOT / "transfer"
    tables = replay / "matrix/tables" if replay else ROOT / "addon/reference"
    own = dict(key="sims2_group5", method="intact")
    errors = read(transfer / "first/transfer.csv")
    signs = read(transfer / "extra0/signs.csv")
    grid = []
    for pc in [0, 10, 25, 50, 75, 100]:
        a = f"V{pc:03d}"
        b = f"B{pc:03d}" if pc else a
        x, y = only(errors, arm=a, **own), only(errors, arm=b, **own)
        s = only(signs, arm=b, **own)
        assert x["eligible"] == y["eligible"] == "4402"
        assert s["conflicts"] == "283" and s["sources"] == "106"
        grid.append([pc, x["worst"], y["worst"], s["both_external"], s["joint"]])
    gate = []
    for k, label in [("standard", "v2"), ("mosei", "MOSEI"), ("meld", "MELD")]:
        g = only(read(tables / f"qoff_{k}.csv"), arm="triggerbase14", split="all")
        task = read(tables / f"qtask_{k}.csv")
        values = [g["top_before"], g["top_after"]]
        values.extend(only(task, prec="bf16", arm=a)["F1"] for a in ["base14", "triggerbase14"])
        gate.append([label] + [format(float(v), ".2f") for v in values])

    out.mkdir(exist_ok=False)
    with (out / "figure6.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["transfer_pct", "one_way_worst_pct", "reciprocal_worst_pct",
                         "reciprocal_rule_count", "reciprocal_human_count"])
        writer.writerows(grid)
    with (out / "figure8.tsv").open("x", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerows(gate)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use ordinary Python without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New directory")
    parser.add_argument("--replay", type=Path, help="Use tables from replay_all.sh")
    args = parser.parse_args()
    points(args.out, args.replay)
