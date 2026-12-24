"""Export full precision points and paired intervals in the two image–text plots.
Standard library only. Accepts the bundled summaries or a complete private native run.
"""

import argparse
import csv
import sys
from pathlib import Path

import audit

import records


def fitted(d):
    """Each point and its endpoints come from one full-model run with a frozen program."""
    for task in records.TASKS:
        for ref in records.REFS:
            data = d[f"effect_direct_{task}_{ref}"]
            assert data["direct"] and data["n"] == 4088 and data["groups"] == 3497
            assert data["draws"] == 5000
            for arm in records.PRIMARY:
                for field in ("fit", "worst"):
                    yield [task, ref, arm, field, *data["intervals"][arm][field]]


def paired(d):
    """Panel B uses the unedited exchange as scale. C compares agreement in points."""
    swap = d["exchange"]
    order = d["image_order"]
    assert swap["draws"] == order["draws"] == 5000
    assert swap["pairs"] == order["pairs"] == 1748
    for metric in ("remaining", "worst", "polarity", "neutrality"):
        for ref in records.REFS:
            for arm in records.PRIMARY:
                name = ref + "_" + arm
                if metric in ("remaining", "worst"):
                    row = swap["rows"][name]
                    values = (
                        row["remaining"]["score"]
                        if metric == "remaining"
                        else row["worst"]
                    )
                    yield ["B", metric, ref, arm, swap["pairs"], *values]
                else:
                    group = order[metric]
                    yield [
                        "C",
                        metric,
                        ref,
                        arm,
                        group["pairs"],
                        *group["restored_minus_original"][name],
                    ]


def export(dest, run=None):
    if (
        dest.exists()
        or dest.is_symlink()
        or dest.resolve().is_relative_to(audit.HOME.parent)
    ):
        raise ValueError("Choose a new directory outside the checkout")
    audit.check_manifest()
    source = (
        records.get(audit.REFERENCE, "native")
        if run is None
        else records.native(run / "results")
    )
    audit.check_native(source)
    panels = [
        ("NativeEdit", ["prompt", "reference", "arm", "measure"], list(fitted(source))),
        (
            "PhotoOrder",
            ["panel", "measure", "reference", "arm", "pairs"],
            list(paired(source)),
        ),
    ]
    dest.mkdir(mode=0o700)
    for name, header, body in panels:
        assert len(body) == len({tuple(row[:-3]) for row in body}) == 16
        assert all(len(row) == len(header) + 3 for row in body)
        with (dest / (name + ".csv")).open("x", encoding="utf8", newline="") as f:
            w = csv.writer(f)
            w.writerow([*header, "estimate", "low95", "high95"])
            w.writerows(body)
        print(name, len(body), "points")
    print("Source", "private replay" if run is not None else "released aggregates")


def main():
    if sys.version_info < (3, 10) or not __debug__:
        raise SystemExit("Run with Python 3.10+ and assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory outside this repository"
    )
    parser.add_argument(
        "--native-run", type=Path, help="Optional path used as native --work"
    )
    args = parser.parse_args()
    export(args.out, args.native_run)


if __name__ == "__main__":
    main()
