"""Compare two sequence_repeat.py fits using your own checkpoints.

On CPU, compare aligned logits, checkpoint tensors and training histories.
Recompute each confusion matrix and score from the saved predictions.
Use 'sequence_repeat.py compare --strict' for an exit code on unequal logits.
"""

import argparse
import json
import sys
from pathlib import Path

import sequence_repeat as repeat
from replay import sha

import records

HOME = Path(__file__).resolve().parent


def metadata(folder, source, probe):
    if not (folder / "complete").is_file():
        raise ValueError("Complete both fits in separate directories")
    if not (folder / "data").samefile(source / "data"):
        raise ValueError("Different source directory")
    m = repeat.read(folder / "protocol.json")
    assert m["probe"] is probe and sha(source / "run.json") == m["source"]
    assert m["script"] == sha(Path(repeat.__file__).resolve())
    return m


def history(folder, key, targets):
    import numpy as np

    cv = key.startswith("cv")
    report = repeat.read(folder / "results" / ("temporal-" + key + ".json"))
    assert report["name"] == key and report["epochs"] == (15 if cv else 25)
    values = report["training_loss"] if cv else report["dev"]
    assert len(values) == report["epochs"]
    with np.load(
        folder / "caches/temporal" / key / "test.npz", allow_pickle=False
    ) as h:
        for k, t in targets.items():
            np.testing.assert_array_equal(h[k], t)
        assert len(h["y"]) == report["n"]
        pred = h["logits"].argmax(axis=1)
        cm = np.bincount(h["y"] * 3 + pred, minlength=9).reshape(3, 3)
    assert cm.tolist() == report["test"]["confusion"]
    f1 = (200 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).mean()
    acc = 100 * cm.trace() / cm.sum()
    np.testing.assert_allclose(
        [f1, acc],
        [report["test"]["macro"], report["test"]["accuracy"]],
        rtol=0,
        atol=1e-10,
    )
    return values


def equal_tensors(a, b):
    import torch

    if a.samefile(b):
        raise ValueError("The two paths point to the same checkpoint")
    left, right = [torch.load(f, weights_only=True, map_location="cpu") for f in (a, b)]
    assert set(left) == set(right) and left
    matches = []
    for k, v in left.items():
        w = right[k]
        assert v.shape == w.shape and v.dtype == w.dtype
        assert torch.isfinite(v).all() and torch.isfinite(w).all()
        matches.append(
            torch.equal(
                v.contiguous().reshape(-1).view(torch.uint8),
                w.contiguous().reshape(-1).view(torch.uint8),
            )
        )
    return matches


def verify(source, left, right, probe):
    import numpy as np

    if left.resolve() == right.resolve():
        raise ValueError("Provide two independent fits")
    meta = metadata(left, source, probe)
    if meta != metadata(right, source, probe):
        raise ValueError("Mismatched fit protocols")
    for key in ("temporal.py", "temporal_cv.py", "temporal_stats.py"):
        assert sha(HOME / "code" / key) == sha(source / "code" / key)
    assert (source / "done/sequences").is_file()
    result = repeat.compare(left, right, probe)
    keys = (
        ["cv0-tav-17"]
        if probe
        else [
            (f"cv{fold}-" if fold >= 0 else "") + stream + "-" + str(seed)
            for fold in range(-1, 5)
            for stream in ("t", "tav")
            for seed in records.SEEDS
        ]
    )
    p = {
        "checkpoints": 0,
        "equal_checkpoints": 0,
        "tensors": 0,
        "equal_tensors": 0,
        "fit_histories_equal": 0,
        "checked_confusions": 0,
        "aligned_rows": 0,
    }
    for key in keys:
        path = Path("caches/temporal") / key
        with np.load(source / path / "test.npz", allow_pickle=False) as src:
            targets = {k: src[k] for k in ["y", "idx", "grp"]}
        h1, h2 = [history(folder, key, targets) for folder in (left, right)]
        p["checked_confusions"] += 2
        p["aligned_rows"] += len(targets["y"])
        file = path / ("last.pt" if key.startswith("cv") else "best.pt")
        matches = equal_tensors(left / file, right / file)
        p["checkpoints"] += 1
        p["equal_checkpoints"] += int(all(matches))
        p["tensors"] += len(matches)
        p["equal_tensors"] += sum(matches)
        p["fit_histories_equal"] += int(h1 == h2)
    obj = {
        "probe": meta["probe"],
        "deterministic": meta["deterministic"],
        "comparison": result,
        "evidence": p,
    }
    if not probe:
        obj["runs"] = [records.sequence(r / "results") for r in (left, right)]
    return obj


def main():
    if not __debug__ or sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10+ with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Completed controlled run"
    )
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    a = parser.parse_args()
    report = verify(a.source, a.left, a.right, a.probe)
    print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
