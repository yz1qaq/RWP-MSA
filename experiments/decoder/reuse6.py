"""Verify the two R5 comparisons and match both Qwen rollback paths."""

import csv
import io
import math
import numpy as np
from inputs6 import ROOT, OLD, SIZE, SETTINGS, SPLITS, sha, read, load


def write(name, rows):
    b = io.StringIO(newline="")
    w = csv.DictWriter(b, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for r in rows:
        assert set(r) == set(rows[0])
        w.writerow(r)
    content = b.getvalue()
    path = ROOT / "tables" / (name + ".csv")
    if path.exists():
        assert path.read_text(encoding="utf8") == content, path
    else:
        with path.open("x", encoding="utf8", newline="") as f:
            f.write(content)
    print("verified", name, len(rows), sha(path), flush=True)


def raw_table(f):
    with f.open(encoding="utf-8-sig", newline="") as z:
        return list(csv.DictReader(z))


def check_inputs():
    meta = read(ROOT / "checks/inputs.json")
    assert sha(OLD / "SHA256SUMS") == meta["previous_sha256"]
    for k, v in meta["files"].items():
        assert sha(OLD / k) == v, k


def prompt():
    inp = raw_table(OLD / "tables/prompt_decisions.csv")
    out = []
    assert [(r["suffix"], r["fit"]) for r in inp] == [
        ("P0", "original"),
        ("P2", "fixed"),
        ("P2", "refit"),
        ("Grade", "fixed"),
        ("Grade", "refit"),
    ]
    for r in inp:
        p = OLD / "outputs/prompts" / r["suffix"] / r["fit"]
        labels = load(p / "labels.npz")
        scores = load(p / "scores.npz")["full"][0]
        y = labels["y"]
        g = labels["gate"]
        if not out:
            first = labels
        assert all(np.array_equal(labels[k], first[k]) for k in ["idx", "y"])
        assert scores.shape == (1034, 3) and y.shape == g.shape == (1034,)
        assert np.isfinite(scores).all() and np.isfinite(g).all()
        pred = np.argmax(scores, axis=1)
        cell = np.bincount((3 * y + pred).astype("i8"), minlength=9).reshape(3, 3)
        assert all(
            cell[a, b] == int(r[f"full_cm{a}{b}"]) for a in range(3) for b in range(3)
        )
        f1 = 100 * np.mean(2 * cell.diagonal() / (cell.sum(1) + cell.sum(0)))
        acc = 100 * np.mean(y == pred)
        c = int((g <= 0).sum())
        assert c == int(r["nonpositive"])
        assert math.isclose(float(g.mean()), float(r["mean_gate"]), abs_tol=1e-7)
        for val, name in [(f1, "full_f1"), (acc, "full_acc")]:
            assert math.isclose(float(r[name]), val, abs_tol=1e-9)
        out.append(
            dict(
                suffix=r["suffix"],
                fit=r["fit"],
                n=len(y),
                positive=len(g) - c,
                nonpositive=c,
                min_G=float(g.min()),
                max_G=float(g.max()),
                mean_G=float(g.astype("f8").mean()),
                macro_F1=f1,
                accuracy=acc,
                VP_rms=r["pre_rms_VP"],
                VN_rms=r["pre_rms_VN"],
                E_max=r["max_E"],
                E_defined=r["identified"],
            )
        )
    write("prompt", out)


def heads():
    out = []
    for dataset in ["sims2", "mosei", "meld"]:
        inp = raw_table(OLD / "tables" / dataset / "withdrawal.csv")
        for method in ["external", "dedicated", "lora", "late", "mag"]:
            actions = {r["action"]: r for r in inp if r["model"] == method}
            assert set(actions) == {"AP", "AN", "VP", "VN", "all"}
            joint = max(float(actions[a]["E"]) for a in ["AP", "AN", "VP", "VN"])
            assert math.isclose(
                joint, float(actions["all"]["E"]), rel_tol=1e-8, abs_tol=1e-12
            )
            out.append(
                dict(
                    dataset=dataset,
                    method=method,
                    seeds=actions["all"]["seeds"],
                    n=actions["all"]["n"],
                    **{a: actions[a]["E"] for a in ["AP", "AN", "VP", "VN"]},
                    E_max=joint,
                    display=f"{joint:.2f}",
                )
            )
    write("heads", out)


def task():
    data = read(ROOT / "checks/task.json")
    expected = read(ROOT / "checks/inputs.json")["expected_model_digest"]
    assert data["metadata"]["before"] == data["metadata"]["after"] == expected
    out = []
    for tag in SPLITS:
        d = load(ROOT / "arrays" / ("task_" + tag + ".npz"))
        n = len(d["idx"])
        assert len(set(d["idx"].tolist())) == n
        assert d["original"].shape == (n, 3)
        for key, units in SIZE.items():
            ref = d["original"]
            restored = d[key + "_restored"]
            assert ref.tobytes() == restored.tobytes()
            row = dict(
                dataset=tag,
                units=units,
                n=n,
                logits=ref.size,
                restored_differences=0,
                restored_max_abs=0,
            )
            for prec in SETTINGS:
                (hit,) = [
                    e
                    for e in data["entries"]
                    if e["dataset"] == tag
                    and e["units"] == units
                    and e["precision"] == prec
                ]
                assert hit["n"] == n
                fixed = d[key + "_" + prec + "_fixed"]
                assert fixed.shape == ref.shape
                count = int(np.count_nonzero(fixed.view("u4") != ref.view("u4")))
                mx = float(np.max(abs(fixed - ref)))
                flips = int(
                    np.count_nonzero(np.argmax(fixed, axis=1) != np.argmax(ref, axis=1))
                )
                assert hit["fixed_vs_native"] == dict(
                    logit_diffs=count, abs_max=mx, label_diffs=flips
                )
                assert not any(hit["fixed_vs_fixed"].values())
                if prec == "bf16":
                    assert not any(hit["native_vs_native"].values())
                row.update(
                    {
                        prec
                        + "_fixed_differences": hit["fixed_vs_fixed"]["logit_diffs"],
                        prec + "_cross_differences": count,
                        prec + "_cross_abs": mx,
                        prec + "_cross_labels": flips,
                    }
                )
            out.append(row)
    assert sum(r["n"] for r in out) == 16602
    write("task", out)


if __name__ == "__main__":
    check_inputs()
    prompt()
    heads()
    task()
