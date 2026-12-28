"""Actual stored BF16, matched last projection and strided vocabulary readout. No test-informed choices."""

import csv
import hashlib
import sys
import time

import numpy as np
import torch
from nativekit import BSKEYS, bootstrap, draws, evaluate, patch, read, refy, watch
from output_paths import DR, OUT, B, P, load, put, table
from programs import restore_program
from thin import Lite


def infer(r, z):
    arrays = []
    for mask in (np.ones_like(z["own"]), ~z["own"], z["own"]):
        arrays.append(r.run(z["cols"], patch(z, mask)))
    return dict(full=arrays[0], rp=arrays[1], rn=arrays[2])


@torch.inference_mode()
def run(refs, which="full"):
    vl = load("caches/vl.npz")
    vv = 3
    h = read("test")
    r = Lite(vl, h, vv)
    g = load("data/index.npz")["grp"][h["idx"]]
    # Fixed-program paired duplicate-cluster draws. Store per-replicate outputs once per condition.
    inv, w = draws(g)
    entries = {}
    rows = []
    files = []
    for ref in refs:
        entries[ref] = refy(ref, "test")
        for z in csv.DictReader(open(OUT / f"fit_{ref}.csv")):
            files.append((0, ref, z))
    files.sort(key=lambda x: x[0])
    start = time.time()
    for i, (_, ref, z) in enumerate(files):
        sp = P / "design" / ref / z["file"]
        target = entries[ref]
        d = restore_program(vl, sp)
        assert hashlib.sha256(d["D"].tobytes()).hexdigest() == z["stored_sha"]
        dst = P / "heldout" / ref / z["file"]
        if dst.exists():
            g = load(dst)
            repeat = infer(r, d)
            assert all(np.array_equal(g[k], repeat[k]) for k in repeat)
            assert (
                np.array_equal(g["idx"], h["idx"])
                and g["stored_sha"] == z["stored_sha"]
            )
            values = [g[k] for k in ("full", "rp", "rn")]
        else:
            preds = infer(r, d)
            values = list(preds.values())
            put(dst, **preds, idx=h["idx"], stored_sha=z["stored_sha"])
        a = evaluate(r.y, target, *values)
        if (
            ref in ("gray", "noimage")
            and z["selection"] == "alt"
            and int(z["k"]) != 128
            and z["kind"] in ["separate", "joint"]
        ):
            c = {"separate": "distinct", "joint": "joint"}[z["kind"]] + z["k"]
            for op, obs in zip(["all", "rp", "rn"], values):
                expected = load(
                    "caches/actual/joint/" + ref + "/" + c + "/" + op + ".npz"
                )["y"]
                assert np.array_equal(obs, expected), (c, op, watch(obs, expected))
        ci = {}
        if z["kind"] in ["separate", "joint", "shuffle"] or int(z["k"]) == 64:
            bs = bootstrap(*[(a - r.y) @ B for a in [target] + values], inv, w)
            put(DR / "grid_draws" / ref / z["file"], draws=bs)
            for j, k in enumerate(BSKEYS):
                ci[k + "_lo"], ci[k + "_hi"] = np.quantile(bs[:, j], [0.025, 0.975])
        rows.append(dict(**z, **a, **ci))
        table(OUT / ("native_" + which + ".csv"), rows)
        print(
            i + 1,
            len(files),
            ref,
            z["file"],
            round(a["fit"], 3),
            round(a["worst"], 3),
            "secs",
            round(time.time() - start, 1),
        )
    assert len(rows) == len(files)


if __name__ == "__main__":
    run(sys.argv[2:], sys.argv[1])
