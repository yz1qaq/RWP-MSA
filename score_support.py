"""Rescore historical addresses, response matrices, partitions and cue effects locally.

Use --work after the disjoint profile. Use --mvsa-work after mvsa. The two
directories can be supplied together. Only the explicit --examples-work option
creates local example records. Keep that output private.
"""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from checks.claims import AXES, rows
from checks.paired import seed

BOOTSTRAPS = 2000
BASIS = np.array([[-1.0, 0.0, 1.0], [-1.0, 2.0, -1.0]]).T / np.sqrt([2.0, 6.0])
INDEX = {
    "addresses": ("task", "axis"),
    "column_accuracy": ("model", "variant"),
    "column_isolation": ("model", "axis", "restore", "perturb"),
    "column_oracle": ("model", "variant", "axis", "channel"),
    "joint_matrix": ("model", "variant", "restore"),
    "human": ("task", "system", "cue", "scope"),
    "cue_randomization": ("task", "cue", "scope"),
    "mvsa_counts": ("cls",),
}


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def resample(groups, tag):
    unique, idx = np.unique(groups, return_inverse=True)
    size = len(unique)
    rng = np.random.default_rng(seed("BERT-R2|clusters/" + tag))
    chunks = []
    for start in range(0, BOOTSTRAPS, 100):
        ids = rng.integers(0, size, size=(min(100, BOOTSTRAPS - start), size))
        bins = ids + np.arange(len(ids))[:, None] * size
        chunks.append(
            np.bincount(bins.ravel(), minlength=len(ids) * size)
            .reshape(-1, size)
            .astype("i2")
        )
    draws = np.concatenate(chunks)
    assert np.all(draws.sum(1) == size)
    return idx.reshape(-1), draws


def response(scores, key, mask):
    return np.concatenate(
        [
            (
                scores[key][None, mask].astype("f8")
                - scores[key + "__" + m][:, mask].astype("f8")
            )
            @ BASIS
            for m in "AV"
        ],
        axis=-1,
    )


def joint(full, off, idx, weights, target):
    # Mean squared response over donors, then sum within each independent group.
    columns = np.stack([np.square(v).mean(0) for v in (full, off, off - full)], axis=-1)
    ng = weights.shape[1]
    totals = np.zeros((ng, len(AXES), 3))
    np.add.at(totals, idx, columns)

    def err(z):
        assert np.all(z[..., 0] > 0)
        sq = z[..., 2].copy()
        sq[..., target] = z[..., target, 1]
        return 100 * np.sqrt(np.maximum(0, sq) / z[..., 0])

    errors = err(totals.sum(0))
    draws = err(
        (weights.astype(float) @ totals.reshape(ng, -1)).reshape(
            len(weights), len(AXES), 3
        )
    )
    lo, hi = np.quantile(draws.max(1), [0.025, 0.975])
    return {**dict(zip(AXES, errors)), "E": max(errors), "E_l": lo, "E_u": hi}


def partitions(root, task, fused, output):
    model = task.split("3_standard")[0] + "_original"
    folder = root / "columns" / model
    selected = fused["eligible"]
    with np.load(
        root / "isolation" / task / "responses_0.npz", allow_pickle=False
    ) as data:
        assert np.array_equal(selected, data["eligible"]) and np.array_equal(
            fused["group"], data["group"]
        )
        mask = selected & data["movable"]
    idx, w = resample(fused["group"][mask], task + "|isolation")
    baseline = None
    for name in ["original", "ridge"] + ["mix" + str(j) for j in range(10)]:
        scores = arrays(folder / (name + ".npz"))
        assert abs(scores["full"][scores["index"]] - scores["raw"]).max() < 0.005
        decision = scores["full"][selected].argmax(-1)
        if name == "original":
            baseline = decision
        if name.startswith("mix"):
            output["column_accuracy"].append(
                {
                    "model": model,
                    "variant": name,
                    "flips": int(np.sum(decision != baseline)),
                }
            )
        f = response(scores, "full", mask)
        ratios = {}
        for j, axis in enumerate(AXES):
            cut = response(scores, axis, mask)
            if name in ("original", "ridge"):
                output["joint_matrix"].append(
                    dict(
                        model=model,
                        variant=name,
                        restore=axis,
                        n=int(mask.sum()),
                        ng=w.shape[1],
                        **joint(f, cut, idx, w, j),
                    )
                )
            if name == "ridge":
                continue
            for source in "AV":
                position = AXES.index(source + axis[1])
                v = f[:, :, position]
                c = cut[:, :, position]
                amp = [np.sqrt(np.square(t).mean()) for t in (v, c, c - v)]
                assert amp[0] > 0
                rates = {
                    "remaining": 100 * amp[1] / amp[0],
                    "error": 100 * amp[2] / amp[0],
                }
                ratios[axis, source] = rates
                if name == "original":
                    output["column_isolation"].append(
                        dict(
                            model=model,
                            axis=axis[1],
                            restore=axis[0],
                            perturb=source,
                            **rates,
                        )
                    )
        if name.startswith("mix"):
            for axis in AXES:
                channel = axis[0]
                other = "A" if channel == "V" else "V"
                choice = min(
                    ("A" + axis[1], "V" + axis[1]),
                    key=lambda x: ratios[x, channel]["remaining"],
                )
                output["column_oracle"].append(
                    dict(
                        model=model,
                        variant=name,
                        axis=axis[1],
                        channel=channel,
                        remaining=ratios[choice, channel]["remaining"],
                        error=ratios[choice, other]["error"],
                    )
                )


def margin(scores):
    return scores[..., 2] - scores[..., 0]


def contributions(fused, system):
    def get(k):
        v = fused[system + k].astype("f8")
        return v - v.mean(-1, keepdims=True)

    t, v = get("T"), get("V")
    if system + "A" not in fused:
        return {"V": margin(v - t)}
    a, f = get("A"), get("AV")
    return {"A": margin((a - t + f - v) / 2), "V": margin((v - t + f - a) / 2)}


def reassigned(root, task, fused):
    folder = root / "mismatch" / task
    plans = json.loads((folder / "complete.json").read_text(encoding="utf8"))["folds"]
    order = arrays(folder / "orders.npz")["order"]
    assert order.shape == (598, len(fused["y"]))
    assert np.all(fused["fold"][order] == fused["fold"])
    assert np.all(fused["eligible"][order] == fused["eligible"])
    audio = "IA" in fused
    keys = ("av_av", "a_a", "v_v") if audio else ("v_v",)
    bank = defaultdict(list)
    for plan in plans:
        with np.load(folder / f"draws_{plan['fold']}.npz", allow_pickle=False) as batch:
            for key in keys:
                bank[key].append(margin(batch[key][:499].astype("f8")))
    logits = {key: np.concatenate(batches, axis=1) for key, batches in bank.items()}
    t = margin(fused["IT"].astype("f8"))
    v = logits["v_v"]
    assert v.shape == (499, len(t))
    if not audio:
        return {"V": v - t}
    a = logits["a_a"]
    joint = logits["av_av"]
    return {"A": (a - t + joint - v) / 2, "V": (v - t + joint - a) / 2}


def cues(root, task, fused, output):
    swaps = reassigned(root, task, fused)
    for system in ["I", "E"]:
        for cue, shift in contributions(fused, system).items():
            rating = fused["human" + cue]
            text = fused["humanT"]
            assert np.max(np.abs(rating)) <= 1 and np.max(np.abs(text)) <= 1
            truth = 50.0 + 50.0 * np.sign(shift) * np.sign(rating)
            masks = {
                "nonneutral": rating != 0,
                "same_text": text * rating > 0,
                "neutral_text": (text == 0) & (rating != 0),
                "opposite_text": text * rating < 0,
            }
            assert sum(
                int(mask.sum())
                for label, mask in masks.items()
                if label != "nonneutral"
            ) == int(masks["nonneutral"].sum())
            for scope, mask in masks.items():
                values = truth[mask]
                idx, w = resample(fused["group"][mask], "|".join([task, cue, scope]))
                stats = (w @ np.bincount(idx, weights=values)) / (
                    w @ np.bincount(idx).astype(float)
                )
                lo, hi = np.quantile(stats, [0.025, 0.975])
                pos, neg = rating[mask] > 0, rating[mask] < 0
                balanced = (
                    0.5 * (values[pos].mean() + values[neg].mean())
                    if pos.any() and neg.any()
                    else ""
                )
                output["human"].append(
                    dict(
                        task=task,
                        system=system,
                        cue=cue,
                        scope=scope,
                        pos=int(pos.sum()),
                        neg=int(neg.sum()),
                        ng=w.shape[1],
                        mean=values.mean(),
                        lo=lo,
                        hi=hi,
                        balanced=balanced,
                    )
                )
                if system == "I" and scope in ("nonneutral", "opposite_text"):
                    null = 50.0 + 50.0 * np.sign(swaps[cue][:, mask]) * np.sign(
                        rating[mask]
                    )
                    output["cue_randomization"].append(
                        dict(task=task, cue=cue, scope=scope, mean=null.mean(1).mean())
                    )


def collect(work=None, mvsa=None):
    out = defaultdict(list)
    tasks = []
    if work:
        tasks.extend(
            (work, k)
            for k in ("sims23_standard_test", "meld3_standard_test", "sims23_new5_test")
        )
    if mvsa:
        tasks.append((mvsa, "mvsam3_standard_test"))
    for run, task in tasks:
        root = run / "base/classic/results"
        folder = root / "address" / task
        fused = arrays(folder / "fused.npz")
        image = task == "mvsam3_standard_test"
        if "standard" in task:
            slots = json.loads((folder / "complete.json").read_text(encoding="utf8"))[
                "folds"
            ][0]["slots"]
            axes = ("TP", "TN", "VP", "VN") if image else ("TP", "TN", *AXES)
            assert len(slots) == len(set(slots)) == 2 * len(axes)
            for axis, i, j in zip(axes, slots[::2], slots[1::2]):
                out["addresses"].append(dict(task=task, axis=axis, first=i, second=j))
            if image:
                y = fused["y"][fused["eligible"]]
                for i, count in enumerate(np.bincount(y, minlength=3)):
                    out["mvsa_counts"].append(
                        {"cls": i, "true": int(count), "n": len(y)}
                    )
            else:
                partitions(root, task, fused, out)
        if "humanV" in fused:
            cues(root, task, fused, out)
    return out


def check(data, core, image):
    high = 0.0
    fields = 0
    total = 0
    for table, match in INDEX.items():

        def index(items, cols=match):
            keyed = {tuple(str(r[c]) for c in cols): r for r in items}
            if len(keyed) != len(items):
                raise ValueError("Duplicate aggregate keys")
            return keyed

        expected = [
            r
            for r in rows("support/" + table)
            if (
                image
                if (r.get("task", "").startswith("mvsam") or table == "mvsa_counts")
                else core
            )
        ]
        original = index(expected)
        generated = index(data.get(table, []))
        if set(original) != set(generated):
            raise ValueError(
                (table, "Different settings", set(original) ^ set(generated))
            )
        for k, row in original.items():
            fresh = generated[k]
            assert set(fresh) == set(row)
            for col, left in row.items():
                right = str(fresh[col])
                fields += 1
                if left == right:
                    continue
                if col in match or col in (
                    "first",
                    "second",
                    "cls",
                    "true",
                    "n",
                    "ng",
                    "flips",
                    "pos",
                    "neg",
                ):
                    raise ValueError((table, k, col, left, right))
                error = abs(float(left) - float(right))
                if not np.isfinite(error) or error > 1e-7:
                    raise ValueError((table, k, col, left, right))
                high = max(high, error)
        total += len(original)
        if original:
            print(table, len(original), "rows")
    print(
        f"Compared {total} rows, {fields} fields. Maximum absolute discrepancy {high:.5g}."
    )


def select_examples(data):
    """Illustrations use only the validation split and the original score scale."""
    y = data["y"]
    off, on = data["IA"], data["IAV"]
    assert off.shape == on.shape == (len(y), 3)
    if not (np.isfinite(off).all() and np.isfinite(on).all()):
        raise ValueError("Non-finite validation score")
    if data["row"].shape != (len(y),) or len(np.unique(data["row"])) != len(y):
        raise ValueError("Missing or duplicate validation row")
    if y.shape != (len(y),) or not np.isin(y, (0, 1, 2)).all():
        raise ValueError("Unexpected validation label")
    a, b = off.argmax(1), on.argmax(1)
    before = margin(off)
    after = margin(on)
    shift = np.abs(after - before)
    selected = []
    for kind, mask in (
        ("corrected", (a != y) & (b == y)),
        ("introduced", (a == y) & (b != y)),
    ):
        idx = np.flatnonzero(mask)
        if not len(idx):
            raise ValueError("Empty validation subset: " + kind)
        med = np.median(shift[idx])
        # The original array is ordered by row. Keep this tie-break on reordering.
        loc = idx[np.lexsort((data["row"][idx], np.abs(shift[idx] - med)))[0]]
        selected.append(
            dict(
                kind=kind,
                n=len(idx),
                row=int(data["row"][loc]),
                before=float(before[loc]),
                after=float(after[loc]),
                abs_median=float(med),
            )
        )
    return selected, int(((a != b) & (a != y) & (b != y)).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, help="Run that completed disjoint")
    p.add_argument("--mvsa-work", type=Path, help="Run that completed mvsa")
    p.add_argument("--out", type=Path, help="New directory for the numerical summaries")
    p.add_argument(
        "--examples-work",
        type=Path,
        help="Opt in to a private S1 CSV from the illustrations profile. Requires --out.",
    )
    args = p.parse_args()
    if not __debug__ or not (args.work or args.mvsa_work or args.examples_work):
        p.error("Run Python without -O and supply a work directory")
    if args.examples_work and not args.out:
        p.error("--examples-work requires --out pointing to a new private directory")
    root = Path(__file__).resolve().parent
    if args.out and args.out.resolve().is_relative_to(root):
        p.error("Store local checks outside the checkout")
    data = collect(args.work, args.mvsa_work)
    if args.examples_work:
        f = (
            args.examples_work
            / "base/classic/results/address/sims23_standard_dev/fused.npz"
        )
        validation = arrays(f)
        selected, other = select_examples(validation)
        counts = [r["n"] for r in selected]
        if (len(validation["y"]), counts, other) != (647, [37, 15], 7):
            raise ValueError(
                ("Changed validation counts", len(validation["y"]), counts, other)
            )
        data["S1_private"] = selected
        print("Validation switches", *counts, "between two incorrect labels", other)
        print(
            "The S1 output contains local positions. Keep the entire output directory private."
        )
    if args.out:
        args.out.mkdir(exist_ok=False, parents=True, mode=0o700)
        for name, values in data.items():
            with (args.out / (name + ".csv")).open(
                "x", encoding="utf8", newline=""
            ) as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(values[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(values)
    if args.work or args.mvsa_work:
        check(data, bool(args.work), bool(args.mvsa_work))


if __name__ == "__main__":
    main()
