"""Repeat only the trained sequence control or compare two prediction archives.

The main numbers use the first run. A repeat never modifies either original run.
The command 'train' reads private arrays and requires the encoder environment.
The command 'compare' uses only NumPy. It prints aggregate data, never row IDs.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import replay

BASE = Path(__file__).resolve().parent
SEEDS = (17, 31, 47)
SPLITS = ("sims2", "sims2_group5")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def train(a):
    src, out = a.source.resolve(strict=True), a.out.resolve()
    receipt = read(src / "run.json")
    if receipt["profile"] != "controlled" or not (src / "done" / "sequences").is_file():
        raise ValueError("Complete the controlled profile through sequences first")
    matrix = Path(receipt["config"]["MATRIX"]) / "runs/matrix"
    if not matrix.is_absolute() or not (matrix / "sims2_group5").is_dir():
        raise ValueError("Keep the earlier calibration run in place")
    if (
        out.is_relative_to(BASE.parent)
        or out.is_relative_to(src)
        or out.is_relative_to(matrix.parent.parent)
    ):
        raise ValueError("Choose a new directory outside the code and source runs")
    for f in ("temporal.py", "temporal_cv.py", "temporal_stats.py"):
        name = "code/" + f
        assert (
            replay.sha(BASE / name) == receipt["files"][name] == replay.sha(src / name)
        )
    for f in ("train", "valid", "test"):
        assert (src / "data" / f"seq_{f}.npz").is_file()
    if "torch" in sys.modules:
        raise RuntimeError("Use a fresh process before CUDA initialization")
    os.environ.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    if a.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Expose one CUDA device")
    sys.path.insert(0, str(BASE / "code"))
    import temporal
    import temporal_cv
    import temporal_stats

    for m in (temporal, temporal_cv, temporal_stats):
        assert Path(m.__file__).resolve().parent == BASE / "code"
    assert temporal.SEEDS == SEEDS == temporal_cv.SEEDS == temporal_stats.SEEDS
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(a.deterministic, warn_only=False)
    out.mkdir(mode=0o700)
    (out / "data").symlink_to(src / "data", target_is_directory=True)
    (out / "results").mkdir()
    (out / "caches/temporal").mkdir(parents=True)
    info = {
        "probe": a.probe,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "gpu": torch.cuda.get_device_name(0),
        "version": str(torch.__version__),
        "source": replay.sha(src / "run.json"),
        "script": replay.sha(Path(__file__)),
    }
    (out / "protocol.json").write_text(json.dumps(info, indent=2) + "\n")
    os.chdir(out)
    if not a.probe:
        for seed in SEEDS:
            for keys in ("t", "tav"):
                temporal.run(keys, seed, temporal.EPOCHS)
    arrays, folds = temporal_cv.combine(matrix)
    if a.probe:
        temporal_cv.fitcv("tav", SEEDS[0], 0, arrays, *folds[0])
    else:
        for i, (tr, te) in enumerate(folds):
            for seed in SEEDS:
                for keys in ("t", "tav"):
                    temporal_cv.fitcv(keys, seed, i, arrays, tr, te)
        for split in SPLITS:
            temporal_stats.run(matrix, split)
    (out / "complete").write_text("done\n")


def compare_pair(first, second):
    import numpy as np

    with (
        np.load(first, allow_pickle=False) as left,
        np.load(second, allow_pickle=False) as right,
    ):
        assert set(left.files) == set(right.files) == {"idx", "grp", "y", "logits"}
        for key in ("idx", "grp", "y"):
            np.testing.assert_array_equal(left[key], right[key])
        y = left["y"]
        assert y.ndim == 1 and len(y) > 0 and np.isin(y, [0, 1, 2]).all()
        assert left["idx"].shape == left["grp"].shape == y.shape
        assert np.unique(left["idx"]).size == len(y)
        x, z = left["logits"], right["logits"]
        assert x.shape == z.shape == (len(y), 3) and x.dtype == z.dtype
        assert np.isfinite(x).all() and np.isfinite(z).all()
        return {
            "n": len(y),
            "changed": int((x.argmax(1) != z.argmax(1)).sum()),
            "bytes_equal": x.tobytes() == z.tobytes(),
            "unequal": int((x != z).sum()),
            "max_abs": float(np.abs(x.astype(float) - z.astype(float)).max()),
        }


def compare(first, second, probe=False):
    a, b = first.resolve(), second.resolve()
    if a == b:
        raise ValueError("Use two distinct run directories")
    report = {}
    for stream in ["tav"] if probe else ["t", "tav"]:
        for group in ["sims2_group5"] if probe else SPLITS:
            prefix = (
                ["cv0-"]
                if probe
                else ([f"cv{i}-" for i in range(5)] if group.endswith("5") else [""])
            )
            rows = []
            for seed in SEEDS[:1] if probe else SEEDS:
                for stem in prefix:
                    file = (
                        Path("caches/temporal")
                        / (stem + stream + "-" + str(seed))
                        / "test.npz"
                    )
                    if (a / file).samefile(b / file):
                        raise ValueError("Same prediction file")
                    rows.append(compare_pair(a / file, b / file))
            v = {
                key: sum(row[key] for row in rows)
                for key in ("n", "changed", "bytes_equal", "unequal")
            }
            v["files"] = len(rows)
            v["max_abs"] = max(row["max_abs"] for row in rows)
            if not probe:
                assert v["n"] == 3 * (4403 if group.endswith("5") else 1034)
                for name, run in (("first", a), ("second", b)):
                    scores = read(run / "results" / f"sequence-{group}.json")
                    v[name] = scores["averages"][
                        "seqText" if stream == "t" else "seqFull"
                    ]
                    if stream == "tav":
                        v[name + "_minus_program"] = scores["changes"][
                            "seq_minus_program"
                        ]
            report[group + "_" + stream] = v
    return report


def main():
    if sys.version_info < (3, 10) or not __debug__:
        raise RuntimeError("Use Python 3.10+ with assertions")
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="method", required=True)
    run = cmd.add_parser("train")
    run.add_argument("--source", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--deterministic", action="store_true")
    cmp = cmd.add_parser("compare")
    cmp.add_argument("first", type=Path)
    cmp.add_argument("second", type=Path)
    cmp.add_argument(
        "--strict",
        action="store_true",
        help="Return nonzero if any logits differ in bytes",
    )
    for p in (run, cmp):
        p.add_argument(
            "--probe",
            action="store_true",
            help="Only the first disjoint fold and first seed, all three streams",
        )
    a = parser.parse_args()
    if a.method == "train":
        train(a)
    else:
        r = compare(a.first, a.second, a.probe)
        print(json.dumps(r, allow_nan=False, sort_keys=True, indent=2))
        if a.strict and any(v["bytes_equal"] != v["files"] for v in r.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
