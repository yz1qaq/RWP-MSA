"""Independent recomputation from the saved positions and actual R5 patches."""

from pathlib import Path
import csv
import hashlib
import json
import math
import os

import numpy as np
import torch
from safetensors.torch import load_file

BASE = Path(os.environ["R6"])
OLD = Path(os.environ["F"])


def read(name):
    return json.loads((BASE / "checks" / (name + ".json")).read_text())


def hashfile(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def bundle(name):
    with (BASE / "tables" / (name + ".csv")).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def archive(short):
    p = BASE / "arrays" / (short + ".npz")
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def same(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=2e-10), (a, b)


def arrays(z):
    assert len(z["tokens"]) == 640
    gold = np.hstack([src[1:n] for src, n in zip(z["tokens"], z["lengths"])])
    assert gold.tobytes() == z["gold"].tobytes()
    length = z["lengths"].astype("i8") - 1
    assert np.array_equal(np.cumsum(length), z["offsets"][1:])
    return gold, length


def program(d):
    p = OLD / "patches/centering" / d
    meta = read("controls")["patches"][d]
    for key, h in meta.items():
        assert hashfile(p / (key + ".safetensors")) == h
    m = {k: load_file(str(p / (k + ".safetensors")), device="cpu") for k in meta}
    difference = []
    for k, u in m["subtract14"].items():
        if not torch.equal(u, m["silent14"][k]):
            difference.append(k)
        assert torch.equal(u[:12], m["orthogonal12"][k])
        assert torch.equal(u[:12], m["silent14"][k][:12])
        # Physically reinstating slots 13 and 14 gives the same effective weights
        # as the pre-existing 12-unit constrained program.
        a = u.clone()
        a[12:] = m["pretrained"][k][12:]
        b = m["pretrained"][k].clone()
        b[:12] = m["orthogonal12"][k]
        assert torch.equal(a, b)
    assert difference == ["down"]
    assert torch.count_nonzero(m["silent14"]["down"][-2:]).item() == 0
    return True


def draws(lang, sel):
    n = sum(sel.tolist())
    x = np.random.default_rng(dict(zh=6108, en=6107)[lang]).integers(
        0, n, (5000, n), dtype=np.int32
    )
    return x


def match_ci(r, k, s):
    assert len(s) == 5000 and np.isfinite(s).all()
    sorted_values = np.sort(s)

    def quantile(f):
        t = f * (len(s) - 1)
        lo = math.floor(t)
        return float(
            sorted_values[lo] + (t - lo) * (sorted_values[lo + 1] - sorted_values[lo])
        )

    same(r[k + "_lo"], quantile(0.025))
    same(r[k + "_hi"], quantile(0.975))


def grouped(a, z, sel):
    o = z["offsets"]
    return np.array([float(a[i:j].sum(dtype="f8")) for i, j in zip(o, o[1:])])[sel]


def resamp(means, w, denom):
    return means[w].sum(axis=1) / denom


def rescore(row, z, m, keep, w, den):
    gold, n = arrays(z)
    ok = np.repeat(keep, n)
    a = m["base"]
    b = m["edit"]
    assert all(v.shape == gold.shape and np.isfinite(v).all() for v in m.values())
    nll0 = m["nll_base"].astype("f8")
    nll1 = m["nll_edit"].astype("f8")
    count = ok.sum()
    for k, v in dict(
        positions=count,
        documents=keep.sum(),
        match=((a == b) & ok).sum(),
        changed=((a != b) & ok).sum(),
        ties_base=(m["ties_base"] & ok).sum(),
        ties_edit=(m["ties_edit"] & ok).sum(),
        common_max=(m["shared"] & ok).sum(),
        gold_base=((gold == a) & ok).sum(),
        gold_edit=((gold == b) & ok).sum(),
        gained=((gold == b) & (gold != a) & ok).sum(),
        lost=((gold == a) & (gold != b) & ok).sum(),
        nll_base=nll0[ok].mean(),
        nll_edit=nll1[ok].mean(),
        ppl_base=math.exp(nll0[ok].mean()),
        ppl_edit=math.exp(nll1[ok].mean()),
        ppl_ratio=math.exp(nll1[ok].mean() - nll0[ok].mean()),
        delta_nll=np.mean((nll1 - nll0)[ok]),
        agreement=100 * (a[ok] == b[ok]).mean(),
        KL_base_edit=m["kl"][ok].mean(),
        common_max_pct=100 * m["shared"][ok].mean(),
    ).items():
        same(row[k], v)
    equal = grouped(a == b, z, keep)
    per = equal / n[keep]
    same(row["per_text_pct"], 100 * per.mean())
    same(row["any_change"], (per != 1).sum())
    one = resamp(equal * 100, w, den)
    two = resamp(grouped(nll1 - nll0, z, keep), w, den)
    match_ci(row, "agreement", one)
    match_ci(row, "delta_nll", two)
    return one, two


def task_and_restore():
    n = 0
    rows = bundle("task")
    for r in rows:
        z = archive("task_" + r["dataset"])
        units = r["units"]
        key = "original12" if units == "12" else "subtract14"
        before = z["original"]
        after = z[key + "_restored"]
        assert np.array_equal(before.view("u4"), after.view("u4"))
        assert len(before) == int(r["n"]) and before.size == int(r["logits"])
        assert z[key + "_first_active_no_sides"].shape == (16, 3)
        n += before.size
    assert n == 49806
    return n


def main():
    checks = read("inputs")
    origin = checks["expected_model_digest"]
    nlab = task_and_restore()
    vocab = int(read("offtask")["metadata"]["vocab"])
    for name in ["task", "offtask", "controls"]:
        meta = read(name)["metadata"]
        assert meta["before"] == meta["after"] == origin
        assert (
            meta["vocab"] == vocab
            and not meta["grad"]
            and meta["parameters"] == 8190735360
        )
    for k, v in checks["files"].items():
        assert hashfile(OLD / k) == v, k
    total = 0
    verified = 0
    t = bundle("background")
    paired = bundle("paired")
    ctrl = bundle("controls")
    effects = bundle("contrasts")
    for tag in ["standard", "mosei", "meld"]:
        assert program(tag)
    for lang in ["zh", "en"]:
        z = archive(lang + "_inputs")
        gold, sz = arrays(z)
        for subset, sel in [
            ("primary", np.ones(640, dtype=bool)),
            ("dedup", z["fresh"]),
        ]:
            w = draws(lang, sel)
            assert (
                hashlib.sha256(w.tobytes()).hexdigest()
                == read("paired")["strata"][lang + "_" + subset]["resample_sha256"]
            )
            den = sz[sel][w].sum(1)
            store = {}
            for r in t:
                if r["lang"] != lang or r["subset"] != subset:
                    continue
                u = int(r["units"])
                ds = r["program"]
                prec = r["setting"]
                k = (
                    ds
                    + "_"
                    + {12: "original12", 14: "subtract14"}.get(u, "")
                    + "_"
                    + prec
                    if u
                    else lang + "_precision"
                )
                d = archive("offtask/" + k)
                if u:
                    assert all(
                        not d["restored_" + key].any()
                        for key in ["hidden", "top", "logits", "max_abs"]
                    )
                    if subset == "primary":
                        total += len(gold) * vocab
                    assert (
                        float(r["rollback_max_abs"])
                        == int(r["rollback_logit_diffs"])
                        == 0
                    )
                store[ds, prec, u] = rescore(r, z, d, sel, w, den)
                verified += 1
            for r in paired:
                if r["lang"] != lang or r["subset"] != subset:
                    continue
                a, b = [store[r["program"], r["setting"], u] for u in (12, 14)]
                match_ci(r, "agreement", b[0] - a[0])
                match_ci(r, "delta_nll", b[1] - a[1])
            if subset != "primary":
                continue
            samples = {}
            tokens = {}
            for r in ctrl:
                if r["lang"] != lang:
                    continue
                idx = r["program"], r["arm"]
                d = archive("controls/" + "_".join(idx))
                samples[idx] = rescore(r, z, d, sel, w, den)
                tokens[idx] = d
                verified += 1
            for r in effects:
                if r["lang"] != lang:
                    continue
                a, b = [(r["program"], r[key]) for key in ["left", "right"]]
                l = tokens[a]["edit"]
                rr = tokens[b]["edit"]
                u = tokens[a]["base"]
                assert np.array_equal(u, tokens[b]["base"])
                same(r["lost"], np.sum((l == u) & (rr != u)))
                same(r["gained"], np.sum((rr == u) & (l != u)))
                same(r["other"], np.sum((rr != u) & (l != u) & (l != rr)))
                same(r["changed_pct"], 100 * np.mean(rr != l))
                same(r["agreement_delta"], 100 * (np.mean(rr == u) - np.mean(l == u)))
                same(
                    r["nll_delta"],
                    np.mean(tokens[b]["nll_edit"].astype("f8") - tokens[a]["nll_edit"]),
                )
                match_ci(
                    r, "changed_pct", resamp(100 * grouped(l != rr, z, sel), w, den)
                )
                match_ci(r, "agreement_delta", samples[b][0] - samples[a][0])
                match_ci(r, "nll_delta", samples[b][1] - samples[a][1])
            print("verified", lang, len(gold), "positions", flush=True)
    assert verified == 46 and len(effects) == 21 and len(paired) == 12
    assert total == (62233 * 2 + 10032) * 4 * vocab
    obj = dict(
        status="PASS",
        model_sha256=origin,
        per_token_summaries=verified,
        paired_widths=len(paired),
        paired_controls=len(effects),
        full_rollback_checks_label_logits=nlab,
        full_rollback_checks_native_vocab_logits=total,
        background_positions=72265,
        all_continuous_intervals_verified=True,
        only_corrected_output_columns_differ_from_silent=True,
        reinstating_seventh_pair_equals_orthogonal12=True,
    )
    p = BASE / "checks/audit.json"
    data = json.dumps(obj, sort_keys=True, indent=2) + "\n"
    if p.exists():
        assert p.read_text() == data
    else:
        with p.open("x") as f:
            f.write(data)
    print(data)


if __name__ == "__main__":
    main()
