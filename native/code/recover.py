"""Rewrite a single contrast from two BF16 checkpoints, without the fitted coefficients."""

from pathlib import Path

import numpy as np
import torch
from effect import parts
from fit import bf, dump, fp
from forward import digest, forward
from mathops import B, real_delta, score, write_columns
from native import Runner, pack, unpack


def rebuild(initial, written, rows, gain):
    """Only the original columns, rounded edited columns and frozen readout are used."""
    L = gain[:, None] * (rows.T @ B)
    estimated = real_delta(initial, written, L)
    for j in range(2):
        keep = estimated.copy()
        keep[:, j] = 0
        update, _ = write_columns(initial, rows, gain, keep)
        np.testing.assert_allclose(real_delta(initial, update, L), keep, atol=1e-9)
        yield bf(update)


def run(runner, ref):
    root = Path("caches/actual/joint")
    folder = Path("caches/readout_projection") / ref
    folder.mkdir(parents=True, exist_ok=True)
    params = runner.params()
    rows, gain = [fp(params[k]).astype(float) for k in ("L", "gamma")]
    w = runner.layer.weight
    checksum = digest(w)
    # Restrict the loader to locations and checkpoint values. No masks or rates are read.
    with np.load(f"caches/fit/{ref}/joint64.npz") as checkpoint:
        js, before, after = (checkpoint[k] for k in ("cols", "orig", "D"))
    assert before.shape == after.shape == (4096, 64)
    assert len(set(js.tolist())) == len(js) == 64
    base = w[:, js.tolist()].clone()
    assert np.array_equal(pack(base), before)
    candidates = list(
        rebuild(fp(before).astype(float), fp(after).astype(float), rows, gain)
    )
    # The evaluation data are accessed only after both rewritten matrices have been built.
    with np.load(root / "original.npz") as z:
        idx, original = z["idx"], z["y"] @ B
    with np.load(root / ref / "joint64/all.npz") as z:
        assert np.array_equal(z["idx"], idx) and len(idx) == 4088
        full = z["y"] @ B
    change = full - original
    records = []
    try:
        for j, updated in enumerate(candidates):
            value = unpack(updated)
            w[:, js.tolist()] = value
            assert torch.equal(w[:, js.tolist()], value)
            pred = forward(runner, "joint", "project" + str(j), folder)
            assert np.array_equal(pred["idx"], idx)
            difference = parts(full, original, pred["y"] @ B, j)
            records.append(
                dict(
                    axis=j,
                    error=100 * score(change, change - difference),
                    decisions=int(len(idx)),
                    batches=int(len(pred["digest"])),
                    new_entries=int(((updated != before) & (updated != after)).sum()),
                    new_columns=int(
                        (
                            (updated != before).any(axis=0)
                            & (updated != after).any(axis=0)
                        ).sum()
                    ),
                )
            )
            print(ref, records[-1], flush=True)
    finally:
        w[:, js.tolist()] = base
    assert digest(w) == checksum
    return dict(rows=records, rollback=True, worst=max(x["error"] for x in records))


if __name__ == "__main__":
    with torch.inference_mode():
        engine = Runner(observe=False)
        assert not engine.observers
        result = {ref: run(engine, ref) for ref in ("gray", "noimage")}
    dump("results/projection.json", result)
