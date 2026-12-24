"""Exploratory permissions and repeated-intervention checks on the native VL model."""

import argparse
from pathlib import Path

import numpy as np
import torch
from effect import parts
from fit import bf, cat, dump, fp
from forward import digest, forward
from mathops import B, rms, score, write_columns
from native import Runner, pack, unpack


def relative(diff, change):
    return 100 * score(change, change - diff)


def run(runner, reference):
    root = Path("caches/actual/joint")
    aux = Path("caches/permissions") / reference
    aux.mkdir(parents=True, exist_ok=True)
    original = dict(np.load(root / "original.npz"))
    baseline = original["y"] @ B
    obs = cat(reference, "test", ["y", "idx"])
    assert np.array_equal(original["idx"], obs["idx"])
    ref = obs["y"] @ B
    w = runner.layer.weight
    checksum = digest(w)
    params = runner.params()
    out = {}
    for name in ("distinct64", "joint64"):
        fit = dict(np.load("caches/fit/" + reference + "/" + name + ".npz"))
        js = fit["cols"].tolist()
        base = w[:, js].clone()
        assert np.array_equal(pack(base), fit["orig"])
        rawfull = dict(np.load(root / reference / name / "all.npz"))
        assert np.array_equal(original["idx"], rawfull["idx"])
        full = rawfull["y"] @ B
        change = full - baseline
        result = {}
        folder = aux / name
        folder.mkdir(exist_ok=True)
        try:
            w[:, js] = unpack(fit["D"])
            pred = forward(runner, reference, "apply_at_reference", folder)
            y = pred["y"] @ B
            result["at_reference"] = dict(
                relative_to_target=relative(y - ref, ref - baseline),
                rms_change=rms(y - ref),
                rms_target=rms(ref - baseline),
                class_flips=int((pred["y"].argmax(1) != obs["y"].argmax(1)).sum()),
            )
            if name == "joint64":
                for j in [0, 1]:
                    beta = fit["beta"].copy()
                    beta[:, j] = 0
                    rew, _ = write_columns(
                        fp(fit["orig"]).astype(float),
                        fp(params["L"]).astype(float),
                        fp(params["gamma"]).astype(float),
                        beta,
                    )
                    w[:, js] = unpack(bf(rew))
                    r = forward(runner, "joint", "rewrite" + str(j), folder)
                    dy = parts(full, baseline, r["y"] @ B, j)
                    result["coefficient_" + str(j)] = dict(
                        error=relative(dy, change),
                        entries_rewritten=int((bf(rew) != fit["D"]).sum()),
                        retained_coefficient_bytes=fit["beta"].nbytes,
                    )
        finally:
            w[:, js] = base
        assert digest(w) == checksum
        result["rollback"] = True
        out[name] = result
        print(reference, name, result, flush=True)
    dump("results/permissions_" + reference + ".json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", nargs="+", default=["gray", "noimage"])
    args = parser.parse_args()
    with torch.inference_mode():
        engine = Runner(observe=False)
        assert not engine.observers
        for ref in args.references:
            run(engine, ref)
