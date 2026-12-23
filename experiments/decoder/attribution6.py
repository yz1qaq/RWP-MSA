"""Exploratory contrasts with the same R5 programs and texts. No refits."""

import math
import numpy as np
from inputs6 import ROOT, OLD, SPLITS, legacy, dump, load, read, sha
from reuse6 import write, raw_table
from analyze6 import resample, summarize, estimate, SEED, totals

ARMS = [
    "original12",
    "orthogonal12",
    "silent14",
    "constant14",
    "subtract14",
    "reverse14",
]
COMPARISONS = [
    ("original12", "orthogonal12"),
    ("orthogonal12", "silent14"),
    ("silent14", "subtract14"),
    ("silent14", "constant14"),
    ("constant14", "subtract14"),
    ("subtract14", "reverse14"),
    ("orthogonal12", "subtract14"),
]


def compare(left, right, z, weights, idx):
    l = left["edit"]
    r = right["edit"]
    ref = left["base"]
    assert np.array_equal(ref, right["base"])
    lost = (ref == l) & (ref != r)
    gained = (ref != l) & (ref == r)
    other = (ref != l) & (ref != r) & (l != r)
    assert np.array_equal(other | lost | gained, l != r)
    n = len(ref)
    off = z["offsets"]
    d = np.diff(off).astype("f8")
    a = (ref == r).astype("f8") - (ref == l)
    nll = right["nll_edit"].astype("f8") - left["nll_edit"]
    out = dict(
        **idx,
        positions=n,
        changed=int((l != r).sum()),
        lost=int(lost.sum()),
        gained=int(gained.sum()),
        other=int(other.sum()),
    )
    for name, value, scale in [
        ("changed_pct", l != r, 100),
        ("agreement_delta", a, 100),
        ("nll_delta", nll, 1),
    ]:
        estimate(out, name, totals(value, off), d, weights, scale)
    assert math.isclose(
        out["agreement_delta"], (out["gained"] - out["lost"]) * 100 / n, abs_tol=1e-10
    )
    return out


def run():
    controls = read(ROOT / "checks/controls.json")
    core = read(ROOT / "checks/offtask.json")
    assert (
        controls["metadata"]["before"]
        == core["metadata"]["after"]
        == controls["metadata"]["after"]
    )
    f = legacy()
    pre = read(ROOT / "checks/paired.json")["strata"]
    matches = []
    rows = []
    effects = []
    checks = {}
    for lang in ["zh", "en"]:
        z = load(ROOT / "arrays" / (lang + "_inputs.npz"))
        keep = np.ones_like(z["fresh"])
        w, h = resample(keep, SEED[lang])
        assert h == pre[lang + "_primary"]["resample_sha256"]
        for tag in SPLITS:
            if SPLITS[tag] != lang:
                continue
            src = OLD / f"tables/centering/{tag}_conditions.csv"
            assert sha(src) == f[src.relative_to(OLD).as_posix()]
            checks[src.relative_to(OLD).as_posix()] = sha(src)
            data = {}
            old = raw_table(src)
            for arm in ARMS:
                key = tag + "_" + arm
                p = ROOT / "arrays/controls" / (key + ".npz")
                assert sha(p) == controls["outputs"][key]["sha256"]
                x = load(p)
                assert all(
                    v.shape == z["gold"].shape and np.isfinite(v).all()
                    for v in x.values()
                )
                assert ((x["base"] != x["edit"]) | x["shared"]).all()
                data[arm] = x
                if arm in ["original12", "subtract14"]:
                    p0 = ROOT / "arrays/offtask" / (key + "_bf16.npz")
                    assert sha(p0) == core["outputs"][key + "_bf16"]["sha256"]
                    ref = load(p0)
                    for k in x:
                        assert (
                            x[k].dtype == ref[k].dtype
                            and x[k].tobytes() == ref[k].tobytes()
                        ), (key, k)
                    matches.append(
                        dict(key=key, positions=len(x["edit"]), fields=sorted(x))
                    )
                for k in ["base", "nll_base", "ties_base"]:
                    assert np.array_equal(x[k], data["original12"][k])
                row, _ = summarize(
                    x,
                    z,
                    keep,
                    w,
                    dict(lang=lang, program=tag, arm=arm, units=int(arm[-2:])),
                )
                (r,) = [r for r in old if r["arm"] == arm and r["precision"] == "bf16"]
                row.update(
                    task_E_max=r["max_E"], task_macro_F1=r["f1"], task_accuracy=r["acc"]
                )
                for k in ["rollback_logit_diffs", "rollback_max_abs"]:
                    row.pop(k)
                rows.append(row)
                print(
                    tag,
                    arm,
                    "agreement %.3f, change %.5f, on-task error %.3f"
                    % (row["agreement"], row["delta_nll"], float(r["max_E"])),
                )
            for a, b in COMPARISONS:
                effects.append(
                    compare(
                        data[a],
                        data[b],
                        z,
                        w,
                        dict(lang=lang, program=tag, left=a, right=b),
                    )
                )
    assert len(matches) == 6 and len(rows) == 18 and len(effects) == 21
    write("controls", rows)
    write("contrasts", effects)
    dump(ROOT / "checks/repeat.json", dict(matched=matches, legacy=checks))


if __name__ == "__main__":
    run()
