"""End-to-end inference from token and pixel inputs. No hooks or added modules."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from fit import dump
from native import Runner, atomic, pack, rows, unpack


def digest(z):
    return hashlib.sha256(
        z.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def forward(runner, mode, tag, folder, limit=0):
    meta, batches = rows("test")
    out = folder / (tag + ".npz")

    def check(ids):
        assert np.array_equal(np.concatenate(batches[: limit or None]), ids)

    if limit:
        raise ValueError("Partial batches cannot share a complete result directory")
    if out.exists():
        d = dict(np.load(out))
        check(d["idx"])
        return d
    start = time.monotonic()
    pieces = []
    for j, idx in enumerate(batches[: limit or None]):
        inputs = runner.inputs(meta, idx, mode)
        logits = runner.run(inputs)
        pieces.append(
            (
                idx,
                logits[:, runner.lab].float().cpu().numpy(),
                logits.argmax(dim=1).cpu().numpy(),
                digest(logits),
            )
        )
        if j % 40 == 0 or j + 1 == len(batches):
            print(mode, tag, j + 1, round(time.monotonic() - start, 1), flush=True)
    ids, y, top, hashes = zip(*pieces)
    check(np.concatenate(ids))
    d = dict(
        idx=np.concatenate(ids),
        y=np.concatenate(y),
        top=np.concatenate(top),
        digest=np.asarray(hashes),
    )
    assert np.isfinite(d["y"]).all()
    atomic(out, **d)
    return d


def one(runner, reference, arm, mode, limit=0):
    fit = dict(np.load("caches/fit/" + reference + "/" + arm + ".npz"))
    layer = runner.layer.weight
    cols = fit["cols"].tolist()
    restorep = fit["own"]
    base = layer[:, cols].clone()
    before = digest(layer)
    assert np.array_equal(pack(base), fit["orig"])
    assert len(set(cols)) == len(cols)
    target = unpack(fit["D"])
    assert layer.shape == (4096, 12288)
    folder = Path("caches/actual") / mode / reference / arm
    folder.mkdir(parents=True, exist_ok=True)
    root = folder.parent.parent
    baseline = forward(runner, mode, "original", root, limit)
    with torch.inference_mode():
        try:
            for tag, restore in (
                ("all", np.zeros(len(cols), bool)),
                ("rp", restorep),
                ("rn", ~restorep),
            ):
                state = target.clone()
                keep = torch.as_tensor(restore, dtype=torch.bool, device=base.device)
                state[:, keep] = base[:, keep]
                layer[:, cols] = state
                assert torch.equal(layer[:, cols], state)
                forward(runner, mode, tag, folder, limit)
        finally:
            layer[:, cols] = base
    assert before == digest(layer)
    restored = forward(runner, mode, "restored", folder, limit)
    n = len(restored["y"])
    mismatch = int(np.sum(baseline["digest"] != restored["digest"]))
    assert not mismatch and np.array_equal(baseline["y"], restored["y"])
    summary = dict(
        rows=n,
        matched_batches=len(restored["digest"]),
        batch_digest_mismatches=mismatch,
        changed_label_logits=int(np.sum(restored["y"] != baseline["y"])),
        layer_bytes_equal=True,
        columns=len(cols),
        p_columns=int(restorep.sum()),
        n_columns=int((~restorep).sum()),
        edited_entries=int(np.sum(fit["orig"] != fit["D"])),
        backup_bytes=int(base.element_size() * base.numel()),
    )
    print(reference, arm, summary, flush=True)
    dump("results/rollback_" + mode + "_" + reference + "_" + arm + ".json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["joint", "rewrite-joint"], default="joint")
    p.add_argument("--reference", nargs="+", choices=["gray", "noimage"], required=True)
    p.add_argument("--arms", nargs="+", default=["distinct64", "joint64"])
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    with torch.inference_mode():
        runner = Runner(observe=False)
        assert not runner.observers
        for ref in args.reference:
            for arm in args.arms:
                one(runner, ref, arm, args.mode, args.limit)
