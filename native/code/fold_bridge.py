"""Join fold-level analytic and finite difference outputs by split and case index."""

import argparse
import json
from pathlib import Path

import numpy as np


def score(pred, y):
    f = [
        2 * np.sum((pred == i) & (y == i)) / np.sum((pred == i).astype(int) + (y == i))
        for i in range(3)
    ]
    return np.array([100 * np.mean(f), 100 * np.mean(pred == y)])


def check(a, b):
    results = {}
    for key in ["sims2_group5", "sims2_new5", "meld_group5"]:
        result = {}
        labels = []
        pairs = {q: [] for q in ("text", "full", "AP", "AN", "VP", "VN")}
        for i in range(5):
            p = a / key / str(i) / "test"
            q = b / key / str(i)
            with np.load(p / "test.npz") as t, np.load(q / "meta.npz") as u:
                for k in ["y", "idx", "order", "movable"]:
                    assert np.array_equal(t[k], u[k]), (key, i, k)
                labels.append(t["y"])
            with np.load(p / "dedicated.npz") as t, np.load(q / "dedicated.npz") as u:
                for k in pairs:
                    pairs[k].append([h[k] if k == "text" else h[k][0] for h in (t, u)])
        y = np.concatenate(labels)
        assert np.array_equal(np.unique(y), [0, 1, 2])
        for k in pairs:
            x, z = np.concatenate(pairs[k], axis=1)
            switched = x.argmax(1) != z.argmax(1)
            margins = np.sort(z, 1)[:, -1] - np.sort(z, 1)[:, -2]
            result[k] = dict(
                analytic=score(x.argmax(1), y).tolist(),
                fd=score(z.argmax(1), y).tolist(),
                changes=int(switched.sum()),
                n=len(y),
                max_abs=float(abs(x - z).max()),
                max_changed_fd_margin=float(margins[switched].max(initial=0)),
            )
        full = np.concatenate(pairs["full"], axis=1)
        result["polarity_sign_differences"] = {}
        for k in ("AP", "VP"):
            diff = full - np.concatenate(pairs[k], axis=1)
            signs = np.sign(diff[:, :, 2] - diff[:, :, 0])
            result["polarity_sign_differences"][k] = int((signs[0] != signs[1]).sum())
        for col in ["analytic", "fd"]:
            result[col + "_gain"] = (
                np.array(result["full"][col]) - result["text"][col]
            ).tolist()
        results[key] = result
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("matrix", type=Path)
    p.add_argument("cv", type=Path)
    args = p.parse_args()
    table = check(args.matrix, args.cv)
    Path("results/fold_bridge.json").write_text(json.dumps(table, indent=2) + "\n")
    for name, d in table.items():
        print(
            name,
            d["text"],
            "full changes",
            d["full"]["changes"],
            "withdrawal changes",
            sum(d[k]["changes"] for k in ["AP", "AN", "VP", "VN"]),
        )
