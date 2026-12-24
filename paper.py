"""Offline paper audit and plot inputs. Only Python's standard library is used."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FOLLOW = ROOT / "followup"
REFERENCE = FOLLOW / "addon" / "reference"
STANDARD = ("sims2", "mosei", "meld", "crema")


def rows(name, folder=REFERENCE):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(records, **terms):
    found = [row for row in records if all(row[k] == v for k, v in terms.items())]
    check(len(found) == 1, f"Expected exactly one row matching {terms}, got {len(found)}")
    return found[0]


def standard(key, folder=REFERENCE):
    """Rebuild the four standard-split comparisons from six separate axes."""
    summary = rows("matrix_summary_" + key, folder)
    axes = rows("matrix_axes_" + key, folder)
    errors = []
    for layout in ["dedicated", *[f"mix{i}" for i in range(10)]]:
        result = unique(summary, layout=layout)
        check(int(result["full_differences"]) == 0, f"Class mismatch for {key} {layout}")
        cells = unique(axes, layout=layout, axis="VP")
        values = [float(cells[col]) for col in ("AP", "AN", "VP", "VN", "TP", "TN")]
        check(all(math.isfinite(x) and x >= 0 for x in values), "Bad response error")
        err = max(values)
        check(math.isclose(err, float(result["VP_E6"])), f"Inconsistent VP error in {key}")
        errors.append(err)
    d = unique(summary, layout="dedicated")
    misses = sum(int(unique(axes, layout="dedicated", axis=k)["misses"])
                 for k in ("AP", "AN", "VP", "VN"))
    check(misses == int(d["deletion_misses"]), f"Inconsistent deletion count for {key}")
    return dict(dataset=key, clips=int(d["n"]), eligible=int(d["eligible"]),
                dedicated_vp_percent=errors[0], mixed_vp_median_percent=statistics.median(errors[1:]),
                disagreements=misses)


def headline(folder=REFERENCE):
    data = [standard(k, folder) for k in STANDARD]
    counts = sum(r["clips"] for r in data)
    differences = sum(r["disagreements"] for r in data)
    check((counts, differences) == (10754, 103), "Unexpected standard totals")
    d = unique(rows("matrix_summary_sims2_group5", folder), layout="dedicated")
    gains = {}
    for metric in ("F1", "acc"):
        value = float(d[metric]) - float(d["text_" + metric])
        check(math.isclose(value, float(d["delta_" + metric])), "Paired gain mismatch")
        gains[metric] = value
    signs = [r for r in rows("cross_sign", folder) if r["key"] == "sims2_group5" and r["cue"] == "V"]
    check(sorted(int(r["fold"]) for r in signs) == list(range(5)), "Expected five folds")
    n = sum(int(r["n"]) for r in signs)
    check(sum(int(r["ties"]) for r in signs) == 0, "Handle score ties before counting")
    rule = n - sum(int(r["sign_diff"]) for r in signs)
    ratings = sum(int(r["program"]) for r in signs)
    check((n, rule, ratings) == (478, 476, 358), "Unexpected visual conflict counts")
    return dict(standard=data, standard_clips=counts, class_changes_across_mixtures=0,
                deletion_comparisons=4 * counts, deletion_disagreements=differences,
                v2_video_folds=dict(clips=int(d["n"]), sources=int(d["groups"]),
                                    gains_in_points=gains, conflicts=n,
                                    agrees_with_rule=rule, agrees_with_visual_rating=ratings))


def run(*args, capture=False):
    return subprocess.run([sys.executable, "-B", *map(str, args)], cwd=ROOT, check=True,
                          text=True, stdout=subprocess.PIPE if capture else None).stdout


def check_replay(folder):
    """Compare every scientific output before using any local summary."""
    matrix = folder / "matrix"
    extra = folder / "assignments"
    transfer = folder / "transfer"
    for receipt in (folder / "matrix-comparison.json", transfer / "comparison.json"):
        check(receipt.is_file(), f"Missing {receipt.name}. Finish replay_all.sh first.")
    regenerated = json.loads(run(
        FOLLOW / "addon/verify_reference.py", "--work", matrix,
        "--joined", extra / "joined", "--extra", extra, "--bounds", folder / "bounds",
        capture=True,
    ))
    saved = json.loads((folder / "matrix-comparison.json").read_text(encoding="utf-8"))
    for key in ("comparison", "extra_byte_differences"):
        check(regenerated[key] == saved[key], f"Saved matrix report changed at {key}")
    check(regenerated["comparison"]["tables"] == 114, "Expected 114 matrix tables")
    check(not regenerated["extra_byte_differences"], "Extra diagnostics differ")
    run(FOLLOW / "compare.py", transfer, capture=True)
    other = json.loads((transfer / "comparison.json").read_text(encoding="utf-8"))
    check(other["comparable_files"] == 23 and not other["tolerance_failures"],
          "Check the transfer comparison")
    return dict(matrix=regenerated["comparison"], extra_matches=7,
                transfer={k: v for k, v in other.items() if k != "details"})


def main():
    if sys.version_info < (3, 10) or not __debug__:
        raise SystemExit("Use ordinary Python 3.10+ without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory outside this checkout for JSON and plot data")
    parser.add_argument("--replay", type=Path, help="Recheck the completed output of followup/replay_all.sh")
    args = parser.parse_args()
    replay = args.replay.resolve() if args.replay else None
    dest = None
    if args.out is not None:
        if args.out.is_symlink() or args.out.exists():
            parser.error("--out must be a new path")
        dest = args.out.resolve()
        if not dest.parent.is_dir():
            parser.error("The output parent directory must exist")
        if replay and (dest == replay or replay in dest.parents):
            parser.error("Keep reports outside the model workspace")
        if ROOT in dest.parents or dest == ROOT:
            parser.error("Choose an output directory outside this checkout")
    base = run(ROOT / "verify.py", capture=True)
    print("Base audit passed.", base.splitlines()[0])
    followup = json.loads(run(FOLLOW / "verify.py", capture=True))
    reports = [("followup", followup)]
    if replay:
        reports.append(("replay", check_replay(replay)))
        result = headline(replay / "matrix/tables")
        print("Rechecked 114 + 7 + 23 files. Headline and plot data use the local replay.")
    else:
        result = headline()
        print("Using the released aggregates.")
    check(result["standard_clips"] == followup["performance"]["standard_clips"], "Inconsistent samples")
    print("\nControlled programs · standard splits · VP error (%)")
    print("Dataset     Clips Eligible  Dedicated Mixed median")
    for r in result["standard"]:
        print(f"{r['dataset']:<10} {r['clips']:>6} {r['eligible']:>8} "
              f"{r['dedicated_vp_percent']:>10.2f} {r['mixed_vp_median_percent']:>12.2f}")
    print(f"Ten mixtures, {result['standard_clips']:,} clips, zero class changes.")
    print(f"Dedicated vs ideal deletion: {result['deletion_disagreements']}"
          f"/{result['deletion_comparisons']:,} decisions differ.")
    group = result["v2_video_folds"]
    gains = group["gains_in_points"]
    print(f"CH-SIMS v2, five video folds: macro-F1 {gains['F1']:+.2f}, accuracy {gains['acc']:+.2f} points.")
    print(f"Visual polarity on {group['conflicts']} text–vision conflicts: "
          f"{group['agrees_with_rule']} agree with the rule, "
          f"{group['agrees_with_visual_rating']} with human visual ratings.")
    print("Offline checks use aggregates. No inference, training or resampling was run.")
    if dest:
        dest.mkdir(mode=0o700)
        for name, obj in [("headline", result), *reports]:
            with (dest / f"{name}.json").open("x", encoding="utf-8") as file:
                json.dump(obj, file, indent=2, sort_keys=True, allow_nan=False)
                file.write("\n")
        run(FOLLOW / "points.py", dest / "figures", *(["--replay", replay] if replay else []))
        print("Wrote JSON reports and the original plot data (v1.2.0 Figures 6 and 8) to", dest)


if __name__ == "__main__":
    main()
