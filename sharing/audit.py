"""Check published aggregates with the standard library. Optional comparison to replay outputs."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETTINGS = list(itertools.product(("gray", "noimage"), ("alt", "somp")))
KINDS = (
    "separate",
    *(
        f"penalty_{x}"
        for x in (100.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.001, 0.0001)
    ),
    "joint",
)
SCHEMAS = {
    "paths": ("ref selection kind", 48),
    "pairs": ("ref selection k", 4),
    "early": ("ref selection arm", 8),
    "precision": ("ref arm method", 24),
    "candidates": ("fold ref selection kind", 240),
    "policies": ("fold ref selection budget", 40),
    "folds": ("fold ref selection", 20),
    "pooled": ("ref selection arm", 16),
    "validation": ("fold ref selection kind origin operation", 2160),
}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    for r in rows:
        require(None not in r and None not in r.values(), f"Ragged row in {path}")
        for v in r.values():
            try:
                a = float(v)
            except ValueError:
                continue
            require(math.isfinite(a), f"Non-finite value in {path}")
    return rows


def keyed(name, rows):
    cols, _ = SCHEMAS[name]
    idx = {tuple(r[k] for k in cols.split()): r for r in rows}
    require(len(idx) == len(rows), f"Duplicate key in {name}")
    return idx


def match(a, b, label, atol=1e-8):
    if a == b:
        return
    try:
        ok = math.isclose(float(a), float(b), abs_tol=atol, rel_tol=0)
    except (ValueError, TypeError):
        ok = False
    require(ok, f"{label}: found {a}, expected {b}")


def rms2(x, y):
    return math.hypot(float(x), float(y)) / math.sqrt(2.0)


def check(data, baseline):
    paths = data["paths"]
    for name in ("paths", "early", "pooled", "candidates"):
        for key, r in data[name].items():
            if "fitP" in r:
                match(r["fit"], rms2(r["fitP"], r["fitN"]), (name, key, "fit"))
            match(
                r["worst"],
                max(float(r["undoP"]), float(r["undoN"])),
                (name, key, "worst"),
            )
    for table in data.values():
        for key, r in table.items():
            for field in r:
                if field.endswith("_lo"):
                    require(
                        float(r[field]) <= float(r[field[:-3] + "_hi"]), (key, field)
                    )
    for ref, sel in SETTINGS:
        group = (ref, sel)
        for i, kind in enumerate(KINDS):
            z = paths[group + (kind,)]
            require(
                (z["step"], z["k"], z["prompt"], z["path"])
                == (str(i), "64", "Q1", "penalty"),
                (group, kind),
            )
            match(z["coefficients"], 64 if i == 0 else 128, ("degrees", group, i))
            match(
                z["same_max"],
                max(float(z[k]) for k in ("sameP", "sameN")),
                ("common", group, i),
            )
        p = data["pairs"][group + ("64",)]
        a, b = [paths[group + (arm,)] for arm in ("separate", "joint")]
        for k in ("fit", "worst", "hybridP", "hybridN", "same_max"):
            match(
                p["d_" + k], float(b[k]) - float(a[k]), (group, "joint - separate", k)
            )
            if "sep_" + k in p:
                match(p["sep_" + k], a[k], (group, k))
                match(p["joint_" + k], b[k], (group, k))
        for arm, alias in (("separate", "distinct64"), ("joint", "joint64")):
            require(
                data["early"][group + (arm,)]["n"] == "4088", (group, arm, "earlier n")
            )
            if sel == "alt":
                original = baseline["effect_direct_joint_" + ref]
                require(
                    (original["groups"], original["draws"]) == (3497, 5000),
                    "native design",
                )
                old = original["intervals"][alias]
                for u, v in [
                    ("fit", "fit"),
                    ("worst", "worst"),
                    ("rp", "undoP"),
                    ("rn", "undoN"),
                ]:
                    for j, end in enumerate(
                        ["", "_lo", "_hi"] if u in ("fit", "worst") else [""]
                    ):
                        match(
                            paths[group + (arm,)][v + end],
                            old[u][j],
                            (ref, arm, u, end),
                        )
                for method in (
                    "bf16",
                    "head32",
                    "center_cast",
                    "contrast_head_cast",
                    "norm32",
                    "down32",
                ):
                    m = data["precision"][ref, arm, method]
                    require(
                        (m["model"], m["n"]) == ("Qwen3-VL", "4088"), "precision scope"
                    )
                    if method == "bf16":
                        match(
                            m["E_undo_worst"],
                            paths[group + (arm,)]["worst"],
                            (ref, arm, "BF16"),
                        )
                        require(int(m["base_flips"]) == 0, "BF16 baseline")
        counts = [0, 0]
        for fold in map(str, range(5)):
            g = (fold, ref, sel)
            test = data["folds"][g]
            counts[0] += int(test["n"])
            counts[1] += int(test["groups"])
            rows = [data["candidates"][g + (k,)] for k in KINDS]
            for field in ["fit", "worst", "undoP", "undoN"]:
                match(
                    test[field],
                    float(rows[-1][field]) - float(rows[0][field]),
                    (g, field),
                )
            for cap in ("5", "10"):
                selrow = data["policies"][g + (cap,)]
                ok = [v for v in rows if float(v["dev_worst"]) <= int(cap)]
                require(len(ok) == int(selrow["feasible"]), (g, cap, "feasible"))
                # Preserve the replay's tie order. Never use test data to choose a program.
                ordered = [rows[0], rows[-1], *rows[-2:0:-1]]
                feasible = [z for z in ordered if z in ok]
                fields = ("dev_fit", "dev_worst") if ok else ("dev_worst", "dev_fit")
                pick = min(
                    feasible or ordered,
                    key=lambda r: tuple(float(r[k]) for k in fields),
                )
                for k in ["kind", "fit", "worst", "dev_fit", "dev_worst"]:
                    match(selrow[k], pick[k], (g, cap, k))
                require(
                    int(selrow["test_ok"]) == int(float(pick["worst"]) <= int(cap)),
                    (g, cap, "test flag"),
                )
        require(counts == [19596, 17807], (group, counts))
        for arm in ("separate", "joint", "cap5", "cap10"):
            row = data["pooled"][group + (arm,)]
            require(
                (int(row["n"]), int(row["groups"])) == tuple(counts), "pooled count"
            )
            if arm.startswith("cap"):
                cap = arm[3:]
                z = [data["policies"][str(f), ref, sel, cap] for f in range(5)]
                match(
                    row["fold_worst_max"],
                    max(float(v["worst"]) for v in z),
                    (group, cap),
                )
                require(
                    sum(int(v["test_ok"]) for v in z) == int(row["folds_ok"]),
                    "test folds",
                )
                require(
                    int(row["pooled_ok"]) == int(float(row["worst"]) <= int(cap)),
                    "pooled flag",
                )
        print(
            f"{ref:7s} {sel:4s}  Joint - Separate (points)  fit {float(p['d_fit']):+.6f}  restoration {float(p['d_worst']):+.6f}"
        )
    for key in data["candidates"]:
        for split, op in itertools.product(
            ("train", "valid", "test"), ("full", "rp", "rn")
        ):
            row = data["validation"][key + (split, op)]
            require(
                int(row["n"]) > 0
                and all(
                    float(row[f]) == 0
                    for f in ("entries", "rows", "max", "rms", "decisions")
                ),
                (key, split, op),
            )
    b = baseline["bound_joint_gray"]["joint64"]["real"][0]["bound"]
    require(math.floor(b * 10000) == 1561, "fixed-program lower bound")
    print(
        f"Gray, alternating, joint: FP64 numerical bound {100 * b:.9f}%, reported downward to 15.61%."
    )


def replay_tables(folder):
    """Recreate every published field, including metrics scaled to a common input target."""

    def get(n):
        return read(folder / "results" / (n + ".csv"))

    for name, src in [
        ("candidates", "oof_test"),
        ("policies", "oof_policies"),
        ("folds", "oof_fold_pairs"),
        ("pooled", "oof_pooled"),
        ("early", "early_eval"),
        ("validation", "oof_arithmetic"),
    ]:
        yield name, keyed(name, get(src))
    precision = [
        dict(r, E_undo_worst=r["worst"], model="Qwen3-VL")
        for r in get("precision_vl")
        if r["selection"] == "alt" and r["prompt"] == "Q1"
    ]
    yield "precision", keyed("precision", precision)
    rows = []
    for r in get("native_full"):
        if (
            r["k"] != "64"
            or r["selection"] not in ("alt", "somp")
            or r["kind"] not in KINDS
            or r["ref"] not in ("gray", "noimage")
        ):
            continue
        r.update(path="penalty", step=KINDS.index(r["kind"]), prompt="Q1")
        for axis in "PN":
            e = [
                float(r["undo" + axis + j]) * float(r["written_rms" + j]) / 100
                for j in "PN"
            ]
            r["raw" + axis] = rms2(*e)
            r["same" + axis] = 100 * rms2(
                *(x / float(r["target_rms" + j]) for x, j in zip(e, "PN"))
            )
        r["same_max"] = max(r["sameP"], r["sameN"])
        rows.append(r)
    paths = keyed("paths", rows)
    yield "paths", paths
    contrasts = get("grid_contrasts_full")
    result = []
    for ref, sel in SETTINGS:
        left, right = (sel + "_64_" + k for k in ("joint", "separate"))
        (t,) = [
            r
            for r in contrasts
            if (r["ref"], r["left"], r["right"]) == (ref, left, right)
        ]
        a, b = (paths[ref, sel, arm] for arm in ("separate", "joint"))
        p = dict(
            ref=ref, selection=sel, k="64", d_same_max=b["same_max"] - a["same_max"]
        )
        for key in ("fit", "worst"):
            p.update({"sep_" + key: a[key], "joint_" + key: b[key]})
        for key in ("fit", "worst", "hybridP", "hybridN"):
            for end in ["", "_lo", "_hi"] if key in ("fit", "worst") else [""]:
                p["d_" + key + end] = t[key + end]
        result.append(p)
    yield "pairs", keyed("pairs", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        help="private sharing replay directory, not native/ or the native run",
    )
    args = parser.parse_args()
    data = {}
    for name, (_, n) in SCHEMAS.items():
        rows = read(HERE / "data" / (name + ".csv"))
        require(len(rows) == n, (name, n))
        data[name] = keyed(name, rows)
    baseline = json.loads(
        (HERE.parent / "native/reference/native.json").read_text(encoding="utf-8")
    )
    check(data, baseline)
    print(
        f"PASS aggregate checks: {sum(len(t) for t in data.values()):,} rows, {len(data)} tables. No model inference."
    )
    if args.run:
        actual = dict(replay_tables(args.run))
        require(set(actual) == set(data), "missing replay tables")
        count = 0
        for name, table in data.items():
            require(set(table) == set(actual[name]), (name, "key mismatch"))
            for key, row in table.items():
                for field, v in row.items():
                    match(actual[name][key][field], v, (name, key, field))
                    count += 1
        print(
            f"PASS replay comparison: {count:,} fields, absolute tolerance 1e-8 (floating-point fields)."
        )


if __name__ == "__main__":
    main()
