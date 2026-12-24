"""Check fixed-epoch LoRA baselines from a completed base run.

No model is executed. The optional matrix directory checks that the paired
analytic program used the same examples. Only pooled counts leave this script.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

SEEDS = (17, 31, 47)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def totals(y, logits):
    assert logits.shape == (len(y), 3) and np.isfinite(logits).all()
    assert y.ndim == 1 and np.isin(y, [0, 1, 2]).all()
    return np.bincount(3 * y.astype(np.int64) + logits.argmax(1), minlength=9).reshape(
        3, 3
    )


def collect(base, dataset, matrix=None):
    counts = {
        s: {k: np.zeros((3, 3), np.int64) for k in ("full", "off", "refit")}
        for s in SEEDS
    }
    n, groups = {"sims2": (4403, 145), "meld": (13704, 190)}[dataset]
    all_clips = set()
    all_groups = set()
    ids = []
    outer = []
    for fold in range(5):
        cv = Path(dataset + "_group5") / str(fold)
        h = base / "withdrawal" / "patches" / "cv" / cv
        u = base / "withdrawal" / "outputs" / "cv" / cv
        assert sha(h / "locked.json") == read(u / "complete.json")["lock"]
        assert (
            sha(h / "train_idx.npz")
            == read(h / "locked.json")["hashes"]["train_idx.npz"]
        )
        with (
            np.load(h / "train_idx.npz", allow_pickle=False) as tr,
            np.load(u / "meta.npz", allow_pickle=False) as ev,
        ):
            train, validation = tr["idx"], ev["idx"]
            tg, vg = set(tr["group"]), set(ev["group"])
            test_ids = set(validation)
            assert not tg & vg and not set(train) & test_ids
            assert (
                len(tg | vg) == groups
                and len(train) + len(validation) == len(set(train) | test_ids) == n
            )
            assert not all_groups & vg and not all_clips & test_ids
            all_groups.update(vg)
            all_clips.update(test_ids)
            ids.append((set(train), tg))
            outer.append([len(train), len(validation), len(tg), len(vg)])
            if matrix is not None:
                with np.load(
                    matrix / cv / "test" / "test.npz", allow_pickle=False
                ) as a:
                    for key in ("idx", "y"):
                        np.testing.assert_array_equal(a[key], ev[key])
                with np.load(
                    matrix / cv / "fit" / "input.npz", allow_pickle=False
                ) as a:
                    assert set(a["train_ids"]) == set(train)
            sub = Path("folds") / dataset / str(fold)
            p = base / "controls" / "patches" / sub
            q = base / "controls" / "outputs" / sub
            with np.load(p / "features.npz", allow_pickle=False) as x:
                np.testing.assert_array_equal(x["idx"], train)
            for s in SEEDS:
                for arm in ("lora", "lora_text"):
                    d = p / arm / str(s)
                    o = q / arm / str(s)
                    v = read(d / "locked.json")
                    score = read(o / "complete.json")
                    for key, ref in (
                        ("method", arm),
                        ("dataset", dataset),
                        ("seed", s),
                        ("fold", fold),
                    ):
                        assert v[key] == score[key] == ref
                    assert (
                        v["epochs"] == 5
                        and v["n"] == len(train)
                        and score["n"] == len(validation)
                    )
                    assert (
                        v["train"]
                        == hashlib.sha256(
                            np.ascontiguousarray(train).tobytes()
                        ).hexdigest()
                    )
                    assert sha(d / "model.safetensors") == v["checkpoint"]
                    assert (
                        sha(d / "locked.json") == score["locked"]
                        and sha(o / "scores.npz") == score["scores"]
                    )
                    assert len(v["trace"]) == 5
                    for i, line in enumerate(v["trace"], 1):
                        assert (
                            line["epoch"] == i
                            and line["steps"] == math.ceil(len(train) / 32) * i
                        )
                        assert math.isfinite(line["train_loss"])
                    assert v["steps"] == v["trace"][-1]["steps"]
                    with np.load(o / "scores.npz", allow_pickle=False) as data:
                        for key in ("idx", "y", "group"):
                            np.testing.assert_array_equal(data[key], ev[key])
                        cm = totals(ev["y"], data["pred"])
                        np.testing.assert_array_equal(
                            cm,
                            [[score[f"cm{i}{j}"] for j in range(3)] for i in range(3)],
                        )
                        if arm == "lora":
                            counts[s]["full"] += cm
                            counts[s]["off"] += totals(ev["y"], data["text"])
                        else:
                            counts[s]["refit"] += cm
    assert len(all_clips) == n and len(all_groups) == groups
    assert all(x <= all_clips and y <= all_groups for x, y in ids)
    return {
        "n": n,
        "groups": groups,
        "epochs": 5,
        "folds": outer,
        "fits": 5 * 2 * len(SEEDS),
        "matrix_verified": matrix is not None,
        "pooled": {
            str(s): {k: f.tolist() for k, f in scores.items()}
            for s, scores in counts.items()
        },
    }


def main():
    if sys.version_info < (3, 10) or not __debug__:
        raise SystemExit("Use Python 3.10+ with assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-run", type=Path, required=True)
    p.add_argument("--matrix", type=Path, help="Path ending in matrix/runs/matrix")
    args = p.parse_args()
    results = {ds: collect(args.base_run, ds, args.matrix) for ds in ("sims2", "meld")}
    print(json.dumps(results, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
