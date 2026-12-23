"""Reconstruct sign direction statistics from this run's aggregate tables."""

import argparse
import csv
import io
import json
import math
import re
import audit5
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if not __debug__:
    raise SystemExit("Please keep Python assertions on")


def same(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-11, abs_tol=1e-10), (x, y)


def pick(rows, **conditions):
    sel = [r for r in rows if all(r[k] == v for k, v in conditions.items())]
    assert len(sel) == 1, conditions
    return sel[0]


def stat(n, hits, groups, rate, reference, lo, hi, p, gain):
    n, hits, groups = int(n), int(hits), int(groups)
    observed = 100 * hits / n
    same(observed, rate)
    same(observed - float(reference), gain)
    same(500 * float(p), round(500 * float(p)))
    assert 0 < float(p) <= 1 and 0 < groups <= n
    assert float(lo) <= observed <= float(hi)
    return {
        "hits": hits,
        "n": n,
        "groups": groups,
        "rate": observed,
        "mean": float(reference),
        "gain": float(gain),
        "lower": float(lo),
        "upper": float(hi),
        "p": float(p),
    }


def data():
    origins = set()

    def load(stem):
        area = "matched" if stem.startswith("r3_reference/") else "withdrawal"
        name = area + "/tables/" + stem.removeprefix("r3_reference/") + ".csv"
        origins.add(name)
        with (root.parent / name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def standard(ds, cue, effect):
        scope = "opposite_text" if ds == "sims2" else "nonneutral"
        path = f"r3_reference/{ds}/"
        h = pick(load(path + "human"), cue=cue, scope=scope, effect=effect)
        p = pick(load(path + "permutation"), cue=cue, scope=scope, effect=effect)
        s = pick(load(path + "sign_balance"), modality=cue, scope=scope, effect=effect)
        assert h["n"] == s["n"] == p["n"] and h["ng"] == s["ng"] == p["ng"]
        assert p["permutations"] == "499" and h["obs_valid"] == "5000"
        for sign, label in (("neg", "negative"), ("pos", "positive")):
            assert s[sign + "_count"] == h[label] == p[label]
            same(
                100 * int(s[sign + "_correct"]) / int(s[sign + "_count"]),
                s[sign + "_recall"],
            )
        assert int(s["pos_count"]) + int(s["neg_count"]) == int(h["n"])
        assert int(s["pos_correct"]) + int(s["neg_correct"]) == int(h["correct"])
        same(h["obs"], p["observed"])
        obs = stat(
            h["n"],
            h["correct"],
            h["ng"],
            h["obs"],
            p["perm_mean"],
            h["obs_lo"],
            h["obs_hi"],
            p["p"],
            p["gain"],
        )
        for sign in ("pos", "neg"):
            obs[sign] = {k: int(s[sign + "_" + k]) for k in ("correct", "count")}
        if ds == "sims2" and effect == "direct_ridge":
            assert [obs["hits"], obs["n"]] == audit[cue + "_conflict"]
        return obs

    def grouped(ds, cue):
        rows = [
            r
            for r in load(ds + "/cv_cues")
            if r["cue"] == cue and r["scope"] == "opposite" and r["effect"] == "direct"
        ]
        whole = pick(rows, fold="all")
        folds = [pick(rows, fold=str(i)) for i in range(5)]
        assert len(rows) == 6 and whole["obs_valid"] == "5000"
        for k in ("n", "ng", "correct"):
            assert int(whole[k]) == sum(int(r[k]) for r in folds)
        for k in ("obs", "perm", "gain"):
            same(
                whole[k],
                sum(int(r["n"]) * float(r[k]) for r in folds) / int(whole["n"]),
            )
        return stat(
            whole["n"],
            whole["correct"],
            whole["ng"],
            whole["obs"],
            whole["perm"],
            whole["obs_lo"],
            whole["obs_hi"],
            whole["p"],
            whole["gain"],
        )

    audit5.keyresults()
    audit = audit5.result["encoder"]["sims2"]
    tab = {
        "standard": {cue: standard("sims2", cue, "direct_ridge") for cue in "VA"},
        "all": {cue: grouped("sims2_group5", cue) for cue in "VA"},
        "new": {cue: grouped("sims2_new5", cue) for cue in "VA"},
    }
    fig = {cue: standard("sims2", cue, "shap_initial") for cue in "VA"}
    assert fig["V"]["hits"] == 102 and tab["standard"]["V"]["hits"] == 101
    for cue in "VA":
        for k in ("n", "groups"):
            assert fig[cue][k] == tab["standard"][cue][k]
    face = standard("crema", "V", "direct_ridge")
    comparison = pick(load("r3_reference/crema/primary"), contrast="sign_VP")
    same(comparison["estimate"], face["gain"])
    assert int(comparison["actors"]) == face["groups"]
    assert int(comparison["n"]) == face["n"] and comparison["estimate_valid"] == "5000"
    face["gain99"] = [float(comparison[k]) for k in ("lo99", "hi99")]
    assert face["gain99"][0] < face["gain"] < face["gain99"][1]
    return {"table": tab, "figure": fig, "face": face, "sources": sorted(origins)}


if __name__ == "__main__":
    dst = root / "checks/ratings.json"
    txt = json.dumps(data(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if dst.exists():
        assert dst.read_text() == txt
    else:
        dst.write_text(txt)
