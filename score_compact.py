"""Independently rescore Tables II–IV and paired controls S3–S4 from a local text or compact run. Requires NumPy only."""

import argparse
import csv
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

from checks import agreement, claims
from checks.paired import holm, joint, paired
from workspace import read


def predictions(work, stage, key, return_scores=False):
    path = work / "base/results" / stage / "test" / (key + ".npz")
    with np.load(path, allow_pickle=False) as data:
        logits = data["scores"]
        names = data["methods"].tolist()
        assert (
            len(set(names)) == len(names) == len(logits) and np.isfinite(logits).all()
        )
        pred = dict(zip(names, logits.argmax(axis=-1)))
        record = (data["y"], data["group"], data["ids"], pred)
        return (*record, dict(zip(names, logits))) if return_scores else record


def stats(y, prediction, n):
    counts = np.bincount(y * n + prediction, minlength=n * n).reshape(n, n)
    return claims.measures(counts.tolist())


def collect(work, with_mosei, trained):
    output = {
        "II": [],
        "III": [],
        "IV": [],
        "paired": [],
        "fusion_raw": [],
        "fusion_delta": [],
    }
    datasets = ["sst", "mosi", "simt", "sims"] + (["mosei"] if with_mosei else [])
    for ds in datasets:
        source = "sims" if ds == "simt" else ds
        row = {"dataset": ds}
        for split in ("train", "valid", "test"):
            with np.load(
                work / "base/cache" / (source + "_" + split + ".npz"),
                allow_pickle=False,
            ) as cache:
                row[split] = len(cache["reg"])
        stage = "replication" if ds == "mosei" else "native_base"
        for n in (2, 3):
            task = ds + str(n)
            y, g, i, p, scores = predictions(work, stage, task, return_scores=True)
            assert len(y) == len(g) == len(i) == len(np.unique(i))
            for kind, items in zip(
                ("paired", "fusion_raw", "fusion_delta"),
                agreement.readout(task, y, g, scores),
            ):
                output[kind].extend(items)
            row[f"n{n}"] = len(y)
            for c, v in enumerate(np.bincount(y, minlength=n)):
                row[f"c{n}_{c}"] = int(v)
            if ds != "mosei":
                item = {"task": task, "n": len(y)}
                yh, gh, ih, h = predictions(work, "heads_base", task)
                assert (
                    np.array_equal(i, ih)
                    and np.array_equal(y, yh)
                    and np.array_equal(g, gh)
                )
                for key, source_scores in [("ord0", h), ("external_R", p), ("R", p)]:
                    item[key + "_F1"], item[key + "_ACC"] = stats(
                        y, source_scores[key], n
                    )
                item["agreement_pct"] = float((p["R"] == p["external_R"]).mean() * 100)
                if trained:
                    for mode in ("ft", "lora"):
                        yt, gt, it, t = predictions(work, "gradient_" + mode, task)
                        assert (
                            np.array_equal(i, it)
                            and np.array_equal(y, yt)
                            and np.array_equal(g, gt)
                        )
                        scores = [
                            stats(y, t["best_" + str(seed)], n) for seed in (17, 31, 47)
                        ]
                        item[mode + "_F1"], item[mode + "_ACC"] = map(
                            float, np.mean(scores, axis=0)
                        )
                output["III"].append(item)
            if ds in ("sims", "mosi", "mosei"):
                labels = ["TAV-T", task, "test", stage, "R", stage, "Rav0.5"]
                if ds == "mosei":
                    labels.insert(0, "replication")
                values = paired(y, p["R"], p["Rav0.5"], g, n, "|".join(labels))
                output["IV"].append({"dataset": task, **values})
        output["II"].append(row)
    # The replication and the original four multimodal tasks are separate testing families.
    for part in (output["IV"][:4], output["IV"][4:]):
        joint(part)
        holm(part)
    return output


def compare(output, strict=True):
    high = 0
    mae_high = 0
    total = 0
    split = read(claims.REF / "text/splits.json")
    for name, rows in output.items():
        for r in rows:
            ds = r.get("dataset", r.get("task"))
            if name == "II":
                saved = {**claims.one("text/class_counts", dataset=ds), **split[ds]}
            elif name == "III":
                saved = claims.one("text/main", task=ds)
                saved["agreement_pct"] = claims.one(
                    "text/teacher_agreement", task=ds, inputs="T"
                )["agreement_pct"]
            elif name in ("paired", "fusion_raw", "fusion_delta"):
                field = {
                    "paired": "mode",
                    "fusion_raw": "condition",
                    "fusion_delta": "contrast",
                }[name]
                saved = claims.one("support/" + name, task=ds, **{field: r[field]})
            else:
                key = "extension_pairs" if ds.startswith("mosei") else "primary"
                saved = claims.one("text/" + key, dataset=ds, comparison="TAV-T")
            for k, value in r.items():
                if isinstance(value, (str, bool)):
                    if str(value) != str(saved[k]):
                        raise ValueError((name, ds, k, value, saved[k]))
                else:
                    error = abs(float(value) - float(saved[k]))
                    if name == "paired" and k == "mae":
                        # S3 MAE uses continuous FP32 label scores, before argmax.
                        # Require the displayed value as well as an absolute bound.
                        within = (
                            error <= (1e-7 if strict else 1e-6)
                            and f"{float(value):.3f}" == f"{float(saved[k]):.3f}"
                        )
                        mae_high = max(mae_high, error)
                    else:
                        within = error <= 1e-7
                        high = max(high, error)
                    if not np.isfinite(error) or not within:
                        raise ValueError((name, ds, k, value, saved[k]))
                total += 1
    if mae_high > 1e-7:
        print("FP32 diagnostic only. The strict comparison of S3 score MAE failed.")
    print(f"Compared {total} fields. Maximum absolute differences by field type")
    print(
        f"S3 score MAE {mae_high:.5g} (all displayed values match), other fields {high:.5g}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--mosei",
        action="store_true",
        help="Include the additional compact replication",
    )
    parser.add_argument(
        "--trained",
        action="store_true",
        help="Also score the three-seed gradient baselines",
    )
    parser.add_argument(
        "--out", type=Path, help="Write the reconstructed numbers before comparing"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--strict",
        dest="strict",
        action="store_true",
        default=True,
        help="Use an absolute tolerance of 1e-7 for every numerical field (default).",
    )
    mode.add_argument(
        "--fp32-diagnostics",
        dest="strict",
        action="store_false",
        help="Report S3 score MAE differences up to 1e-6 separately when they round identically to three decimals.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O")
    output = collect(args.work.expanduser().resolve(), args.mosei, args.trained)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, rows in output.items():
            with (args.out / (name + ".csv")).open(
                "x", encoding="utf8", newline=""
            ) as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(rows[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)
    for name, rows in output.items():
        print(name, len(rows), "rows")
    print("MOSEI included:", args.mosei, "Gradient baselines included:", args.trained)
    compare(output, strict=args.strict)


if __name__ == "__main__":
    main()
