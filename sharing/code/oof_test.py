"""Read locked choices, verify selections, pool disjoint predictions, bootstrap paired components."""

import csv
import hashlib
import itertools
import json

import numpy as np
from nativekit import BSKEYS, evaluate
from output_paths import DR, OUT, B, P, filehash, load, put, save, table

BANK = P / "oof"
BOOT = 132608


def read_oof(s):
    with (OUT / ("oof_" + s + ".csv")).open() as f:
        return list(csv.DictReader(f))


def grouped(g, binid):
    # One draw per bootstrap replication, shared across selectors, policies and references.
    u, first, inv = np.unique(g, return_index=True, return_inverse=True)
    folds = binid[first] // 2
    assert np.array_equal(folds[inv], binid // 2)
    gen = np.random.default_rng(BOOT)
    w = np.zeros((5000, len(u)), dtype=np.uint8)
    for f in range(5):
        ids = np.flatnonzero(folds == f)
        for lo in range(0, 5000, 100):
            r = gen.integers(0, len(ids), size=(100, len(ids)))
            vals = np.bincount(
                (r + np.arange(100)[:, None] * len(ids)).ravel(),
                minlength=100 * len(ids),
            ).reshape(100, -1)
            assert vals.max() < 255 and np.all(vals.sum(1) == len(ids))
            w[lo : lo + 100, ids] = vals
    assert np.all(w.sum(1) == len(u))
    return inv, w


def bs_result(d, f, p, n, inv, w):
    # Group only once; compute the complete set of ratios from the sampled sums of squares.
    stat = np.column_stack(
        [
            x * x
            for x in (
                d,
                f,
                f - d,
                p - f * [0, 1],
                n - f * [1, 0],
                p - d * [0, 1],
                n - d * [1, 0],
            )
        ]
    )
    totals = np.zeros((w.shape[1], stat.shape[1]))
    np.add.at(totals, inv, stat)
    vals = [totals.sum(0, keepdims=True)]
    for i in range(0, len(w), 200):
        vals.append(w[i : i + 200].astype(np.float64) @ totals)
    ag = np.vstack(vals).reshape(-1, 7, 2)
    fit, rp, rn, hp, hn = [
        100 * np.sqrt((ag[:, a] / ag[:, b]).mean(1))
        for a, b in [(2, 0), (3, 1), (4, 1), (5, 0), (6, 0)]
    ]
    return np.column_stack(
        (
            fit,
            rp,
            rn,
            np.maximum(rp, rn),
            hp,
            hn,
            100 * np.sqrt(ag[:, 2] / ag[:, 0]),
            100 * np.sqrt(ag[:, 1] / ag[:, 0]),
        )
    )


def quant(a):
    out = {}
    for i, k in enumerate(BSKEYS):
        out[k] = a[0, i]
        out[k + "_lo"], out[k + "_hi"] = np.quantile(a[1:, i], [0.025, 0.975])
    return out


def run():
    locked = json.loads((OUT / "oof_lock.json").read_text())
    for k, v in locked.items():
        assert filehash(OUT / f"oof_{k}.csv") == v
    index = load(BANK / "index.npz")
    g = index["group"]
    binid = index["bin"]
    mid = load("data/index.npz")
    assert len(g) == 19596 and np.array_equal(g, mid["grp"])
    assert len(np.unique(g)) == 17807 and np.array_equal(
        index["idx"], np.arange(len(g))
    )
    order = np.random.default_rng(132607).permutation(np.unique(g))
    for i, b in enumerate(np.array_split(order, 10)):
        assert set(g[binid == i]) == set(b)
    inv, w = grouped(g, binid)
    nchk = []
    for f in range(5):
        part = load(BANK / str(f) / "part.npz")
        parts = [part[k] for k in ("train", "dev", "test")]
        assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(g)))
        assert sum(len(np.unique(g[u])) for u in parts) == 17807
        assert np.array_equal(parts[2], np.flatnonzero(binid // 2 == f))
        assert np.array_equal(parts[1], np.flatnonzero(binid == (2 * f + 2) % 10))
        nchk.append(parts[2])
    assert np.array_equal(np.sort(np.concatenate(nchk)), np.arange(len(g)))
    rows = read_oof("validation")
    choices = read_oof("decisions")
    arithmetic = read_oof("arithmetic")
    assert len(rows) == 240 and len(choices) == 40 and len(arithmetic) == 2160
    assert all(int(v["entries"]) == 0 for v in arithmetic)
    allrows = []
    byfold = []
    pol = []
    sums = []
    pairs = []
    n_dev = 0
    refs = ("gray", "noimage")
    sels = ("alt", "somp")
    for ref, sel in itertools.product(refs, sels):

        def match(q):
            return q["ref"] == ref and q["selection"] == sel

        entry = dict(ref=ref, selection=sel)
        y0 = index["original"]
        t = index[ref]
        pooled = {
            a: {k: np.full(y0.shape, np.nan, dtype=float) for k in ("full", "rp", "rn")}
            for a in ["separate", "joint", "cap5", "cap10"]
        }
        obs = {a: [] for a in pooled}
        for f in range(5):
            opts = [q for q in rows if match(q) and int(q["fold"]) == f]
            selrows = [q for q in choices if match(q) and int(q["fold"]) == f]
            assert len(opts) == 12 and len(selrows) == 2
            point = dict(fold=f, **entry)
            base = BANK / str(f)
            part = load(base / "part.npz")
            it, iv, ie = [part[k] for k in ("train", "dev", "test")]
            selected = {"separate": "separate", "joint": "joint"}
            for key in selrows:
                b = int(key["budget"])
                valid = [q for q in opts if float(q["dev_worst"]) <= b]
                alt = (
                    min(
                        valid,
                        key=lambda q: (float(q["dev_fit"]), float(q["dev_worst"])),
                    )
                    if valid
                    else min(
                        opts, key=lambda q: (float(q["dev_worst"]), float(q["dev_fit"]))
                    )
                )
                assert (
                    int(key["feasible"]) == len(valid)
                    and alt["kind"] == key["kind"]
                    and b in (5, 10)
                )
                selected["cap" + str(b)] = key["kind"]
            vals = {}
            cols = []
            for q in opts:
                kind = q["kind"]
                u = load(base / ref / sel / (kind + ".npz"))
                assert np.array_equal(iv, u["dev_idx"]) and np.array_equal(
                    ie, u["test_idx"]
                )
                cols.append(u["cols"])
                dk = evaluate(
                    y0[iv], t[iv], *[u["dev_" + k] for k in ("full", "rp", "rn")]
                )
                for k, v in dk.items():
                    assert abs(float(q["dev_" + k]) - v) < 1e-9
                    n_dev += 1
                z = evaluate(
                    y0[ie], t[ie], *[u["test_" + k] for k in ("full", "rp", "rn")]
                )
                vals[kind] = z
                allrows.append(dict(**q, **z))
                for a, name in selected.items():
                    if name == kind:
                        for k in pooled[a]:
                            pooled[a][k][ie] = u["test_" + k]
                        obs[a].append(z)
            assert (
                len(vals) == 12
                and len(np.unique(cols[0])) == 64
                and all(np.array_equal(c, cols[0]) for c in cols)
            )
            se, jo = vals["separate"], vals["joint"]
            byfold.append(
                dict(
                    **point,
                    n=len(ie),
                    groups=len(np.unique(g[ie])),
                    **{k: jo[k] - se[k] for k in BSKEYS},
                )
            )
            for choice in selrows:
                z = vals[choice["kind"]]
                b = int(choice["budget"])
                pol.append(
                    dict(
                        **choice,
                        test_ok=int(z["worst"] <= b),
                        fit=z["fit"],
                        worst=z["worst"],
                        delta_sep_fit=z["fit"] - se["fit"],
                        delta_joint_fit=z["fit"] - jo["fit"],
                    )
                )
        boot = {}
        for a, data in pooled.items():
            assert len(obs[a]) == 5 and all(np.isfinite(x).all() for x in data.values())
            q = [t] + list(data.values())
            stats = evaluate(y0, *q)
            boot[a] = v = bs_result(*[(s.astype(float) - y0) @ B for s in q], inv, w)
            assert v.shape == (5001, len(BSKEYS))
            for i, k in enumerate(BSKEYS):
                assert abs(v[0, i] - stats[k]) < 1.0e-8
            put(DR / "oof" / f"{ref}_{sel}_{a}.npz", draws=v, fields=BSKEYS)
            extra = {}
            if a.startswith("cap"):
                cap = int(a[3:])
                extra = {
                    "budget": cap,
                    "pooled_ok": int(stats["worst"] <= cap),
                    "folds_ok": sum(int(q["worst"] <= cap) for q in obs[a]),
                    "fold_worst_max": max(q["worst"] for q in obs[a]),
                }
            sums.append(
                dict(
                    **entry,
                    arm=a,
                    n=len(g),
                    groups=len(np.unique(g)),
                    **extra,
                    **quant(v),
                )
            )
            print(ref, sel, a, round(stats["fit"], 3), round(stats["worst"], 3), extra)
        for a, b in [
            ("joint", "separate"),
            ("cap5", "separate"),
            ("cap10", "separate"),
            ("cap5", "joint"),
            ("cap10", "joint"),
        ]:
            pairs.append(dict(**entry, left=a, right=b, **quant(boot[a] - boot[b])))
    assert [len(a) for a in (allrows, byfold, pol, sums, pairs)] == [
        240,
        20,
        40,
        16,
        20,
    ]
    for k, ls in [
        ("test", allrows),
        ("fold_pairs", byfold),
        ("policies", pol),
        ("pooled", sums),
        ("deltas", pairs),
    ]:
        table(OUT / f"oof_{k}.csv", ls)
    save(
        OUT / "oof_check.json",
        dict(
            n=len(g),
            groups=len(np.unique(g)),
            n_folds=5,
            disjoint=True,
            split_seed=132607,
            development_numbers=n_dev,
            raw_conditions=len(arithmetic),
            raw_rows=sum(int(a["n"]) for a in arithmetic),
            raw_differences=sum(int(a["entries"]) for a in arithmetic),
            seed_boot=BOOT,
            draws=len(w),
            draws_sha=hashlib.sha256(w.tobytes()).hexdigest(),
        ),
    )


if __name__ == "__main__":
    run()
