"""Independently rescore Tables II–IV from a local text or compact run. Requires NumPy only."""

import argparse
import csv
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from checks import claims
from checks.paired import paired, joint, holm
from workspace import read


def predictions(work, stage, key):
    path = work / "base/results" / stage / "test" / (key + ".npz")
    with np.load(path, allow_pickle=False) as data:
        pred = dict(zip(data["methods"].tolist(), data["scores"].argmax(axis=-1)))
        return data["y"], data["group"], data["ids"], pred


def stats(y, prediction, n):
    counts = np.bincount(y * n + prediction, minlength=n * n).reshape(n, n)
    return claims.measures(counts.tolist())


def collect(work, with_mosei, trained):
    output = {"II": [], "III": [], "IV": []}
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
            y, g, i, p = predictions(work, stage, task)
            assert len(y) == len(g) == len(i) == len(np.unique(i))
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


def compare(output):
    high = 0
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
            else:
                key = "extension_pairs" if ds.startswith("mosei") else "primary"
                saved = claims.one("text/" + key, dataset=ds, comparison="TAV-T")
            for k, value in r.items():
                if isinstance(value, (str, bool)):
                    if str(value) != str(saved[k]):
                        raise ValueError((name, ds, k, value, saved[k]))
                else:
                    error = abs(float(value) - float(saved[k]))
                    if not np.isfinite(error) or error > 1e-7:
                        raise ValueError((name, ds, k, value, saved[k]))
                    high = max(high, error)
                total += 1
    print(f"Compared {total} fields. Maximum absolute discrepancy {high:.3g}.")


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
    compare(output)


if __name__ == "__main__":
    main()
