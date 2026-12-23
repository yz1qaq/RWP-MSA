"""Compute paired text-level uncertainty and token-weighted estimates."""

import numpy as np
import math
import hashlib
from inputs6 import ROOT, SIZE, SETTINGS, SPLITS, read, sha, dump, load
from reuse6 import check_inputs, write

DRAWS = 5000
SEED = {"en": 6107, "zh": 6108}


def read_all():
    input_info = read(ROOT / "checks/inputs.json")
    source = read(ROOT / "checks/offtask.json")
    meta = source["metadata"]
    assert meta["before"] == meta["after"] == input_info["expected_model_digest"]
    assert meta["grad"] is False
    verified = {}
    for name, s in source["outputs"].items():
        p = ROOT / "arrays/offtask" / (name + ".npz")
        assert sha(p) == s["sha256"]
        x = load(p)
        n = s["positions"]
        assert s["rows"] == 640 and all(
            z.shape == (n,) and np.isfinite(z).all() for z in x.values()
        )
        assert np.all(x["shared"] | (x["base"] != x["edit"]))
        assert np.all(
            (x["base"] == x["edit"]) | ~x["shared"] | x["ties_base"] | x["ties_edit"]
        )
        for k in ["base", "edit"]:
            assert x[k].min() >= 0 and x[k].max() < meta["vocab"]
            assert x["nll_" + k].min() >= 0
        if not name.endswith("_precision"):
            assert all(
                not x["restored_" + k].any()
                for k in ["hidden", "logits", "top", "max_abs"]
            )
        verified[name] = x
    assert len(verified) == 14
    return input_info, meta, verified


def index(x, y):
    assert x.shape == y.shape
    return int(np.count_nonzero(x == y))


def totals(a, off):
    return np.add.reduceat(a.astype("f8"), off[:-1])


def estimate(r, name, num, den, wts, scale=1.0):
    theta = num.sum() / den.sum() * scale
    sam = (wts @ num) / (wts @ den) * scale
    l, u = np.quantile(sam, [0.025, 0.975], method="linear")
    r[name] = float(theta)
    r[name + "_lo"] = float(l)
    r[name + "_hi"] = float(u)
    return sam


def summarize(x, z, keep, wts, base):
    off = z["offsets"]
    select = np.repeat(keep, np.diff(off))
    g = z["gold"][select]
    a = x["base"][select]
    b = x["edit"][select]
    shared = x["shared"][select]

    def group(v):
        return totals(v, off)[keep]

    sizes = np.diff(off)[keep].astype("f8")
    same = group(x["base"] == x["edit"])
    left = group(x["nll_base"])
    right = group(x["nll_edit"])
    kl = group(x["kl"])
    n = len(g)
    assert n == sizes.sum()
    row = dict(
        **base,
        documents=len(sizes),
        positions=n,
        match=index(a, b),
        changed=n - index(a, b),
        common_max=int(shared.sum()),
        ties_base=int(x["ties_base"][select].sum()),
        ties_edit=int(x["ties_edit"][select].sum()),
        gold_base=index(a, g),
        gold_edit=index(b, g),
        gained=int(((a != g) & (b == g)).sum()),
        lost=int(((a == g) & (b != g)).sum()),
        any_change=int((same != sizes).sum()),
        nll_base=left.sum() / n,
        nll_edit=right.sum() / n,
        ppl_base=math.exp(left.sum() / n),
        ppl_edit=math.exp(right.sum() / n),
        ppl_ratio=math.exp((right - left).sum() / n),
        common_max_pct=100.0 * shared.mean(),
        per_text_pct=100.0 * np.mean(same / sizes),
        KL_base_edit=kl.sum() / n,
    )
    row["rollback_logit_diffs"] = (
        int(x["restored_logits"][select].sum()) if "restored_logits" in x else ""
    )
    row["rollback_max_abs"] = (
        float(x["restored_max_abs"][select].max()) if "restored_max_abs" in x else ""
    )
    sam1 = estimate(row, "agreement", same, sizes, wts, 100.0)
    sam2 = estimate(row, "delta_nll", right - left, sizes, wts)
    assert (
        math.isclose(row["match"] * 100 / n, row["agreement"])
        and row["match"] <= row["common_max"]
    )
    assert row["gold_base"] + row["gained"] - row["lost"] == row["gold_edit"]
    assert math.isclose(
        row["delta_nll"], row["nll_edit"] - row["nll_base"], abs_tol=1e-10
    )
    return row, (sam1, sam2)


def resample(keep, seed):
    n = int(keep.sum())
    draws = np.random.Generator(np.random.PCG64(seed)).integers(
        n, size=(DRAWS, n), dtype="i4"
    )
    h = hashlib.sha256(draws.tobytes()).hexdigest()
    return np.asarray([np.bincount(s, minlength=n) for s in draws], dtype="f8"), h


def run():
    check_inputs()
    info, meta, d = read_all()
    rows = []
    diff = []
    inputspec = {}
    for lang in ["zh", "en"]:
        p = ROOT / "arrays" / (lang + "_inputs.npz")
        assert sha(p) == info["inputs"][lang]["cache_sha256"]
        z = load(p)
        tags = [t for t in SPLITS if SPLITS[t] == lang]
        un = d[lang + "_precision"]
        for subset, keep in [
            ("primary", np.ones_like(z["fresh"])),
            ("dedup", z["fresh"]),
        ]:
            seed = SEED[lang]
            wts, h = resample(keep, seed)
            inputspec[lang + "_" + subset] = dict(
                seed=seed, resample_sha256=h, rows=len(wts[0])
            )

            def add(x, tag, setting, units):
                base = dict(
                    lang=lang, subset=subset, program=tag, setting=setting, units=units
                )
                r, s = summarize(x, z, keep, wts, base)
                rows.append(r)
                if subset == "primary":
                    print(
                        tag,
                        lang,
                        units,
                        setting,
                        "agree %.3f, shared %.3f, nll shift %.5f, ppl %.3f -> %.3f"
                        % (
                            r["agreement"],
                            r["common_max_pct"],
                            r["delta_nll"],
                            r["ppl_base"],
                            r["ppl_edit"],
                        ),
                    )
                return r, s

            add(un, "unedited", "precision_only", 0)
            for tag in tags:
                for setting in SETTINGS:
                    both = []
                    for key, units in SIZE.items():
                        x = d[tag + "_" + key + "_" + setting]
                        ref = "base" if setting == "bf16" else "edit"
                        for k in ["", "ties_", "nll_"]:
                            assert np.array_equal(x[k + "base"], un[k + ref]), (
                                tag,
                                key,
                                setting,
                                k,
                            )
                        both.append(add(x, tag, setting, units))
                    (x, sx), (y, sy) = both
                    row = dict(
                        lang=lang,
                        subset=subset,
                        program=tag,
                        setting=setting,
                        documents=x["documents"],
                        positions=x["positions"],
                    )
                    for i, k in enumerate(["agreement", "delta_nll"]):
                        row[k + "_14_minus_12"] = y[k] - x[k]
                        row[k + "_lo"], row[k + "_hi"] = np.quantile(
                            sy[i] - sx[i], [0.025, 0.975], method="linear"
                        )
                    diff.append(row)
    assert len(rows) == 28 and len(diff) == 12
    write("background", rows)
    write("paired", diff)
    dump(
        ROOT / "checks/paired.json",
        dict(
            draws=DRAWS,
            generator="numpy PCG64, int32, row order",
            method="linear",
            numpy=np.__version__,
            strata=inputspec,
            model_sha256=meta["before"],
            vocab=meta["vocab"],
        ),
    )


if __name__ == "__main__":
    run()
