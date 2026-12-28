"""Fixed-patch cluster percentile intervals. Sign convention Joint minus Separate."""

import csv

import numpy as np
from output_paths import DR, OUT, load, table

FIELDS = [
    "fit",
    "undoP",
    "undoN",
    "worst",
    "hybridP",
    "hybridN",
    "fitP",
    "fitN",
    "energyP",
    "energyN",
]


def run(name):
    rows = list(csv.DictReader(open(OUT / f"native_{name}.csv")))
    lookup = {(a["ref"], a["selection"], int(a["k"]), a["kind"]): a for a in rows}
    d = []
    for r in rows:
        ref = r["ref"]
        s = r["selection"]
        k = int(r["k"])
        targets = [(ref, s, k, "separate")]
        if r["kind"] == "joint" and k == 64:
            if (ref, s, 128, "separate") in lookup:
                targets.append((ref, s, 128, "separate"))
        if s != "alt" and (ref, "alt", k, r["kind"]) in lookup:
            targets.append((ref, "alt", k, r["kind"]))
        for code in targets:
            z = lookup[code]
            if r["file"] == z["file"]:
                continue
            boot = []
            for a in [r, z]:
                f = DR / "grid_draws" / ref / a["file"]
                if f.exists():
                    boot.append(load(f)["draws"])
            if len(boot) < 2:
                continue
            line = dict(ref=ref, left=r["file"][:-4], right=z["file"][:-4])
            for j, field in enumerate(FIELDS):
                line[field] = float(r[field]) - float(z[field])
                line[field + "_lo"], line[field + "_hi"] = np.quantile(
                    boot[0][:, j] - boot[1][:, j], [0.025, 0.975]
                )
            d.append(line)
    table(OUT / f"grid_contrasts_{name}.csv", d)
    for a in d:
        if a["left"].endswith("64_joint") and a["right"].endswith("64_separate"):
            print(
                a["ref"],
                a["left"],
                *(
                    np.round([a[k], a[k + "_lo"], a[k + "_hi"]], 3)
                    for k in ["fit", "worst"]
                ),
            )


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
