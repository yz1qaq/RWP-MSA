"""Reproduce each native comparison from full inputs, holding batch shapes fixed.
Requires the fitted column files and suffix.py on the requested prompt.
"""

import argparse
from pathlib import Path

import torch
from effect import main as report
from forward import Runner, one
from permissions import run as permissions


def series(options):
    if options.mode == "rewrite-joint" and (options.grid or options.controls):
        raise ValueError("Secondary controls use the primary prompt")
    for ref in options.references:
        assert Path("caches/suffix", options.mode, ref, "distinct64.npz").exists()
    model = Runner(observe=False)
    assert not model.observers
    opts = argparse.Namespace(
        mode=options.mode, arms=[], references=options.references, direct=True
    )
    for arm in ["distinct64", "joint64"]:
        for ref in options.references:
            one(model, ref, arm, options.mode)
        opts.arms.append(arm)
    report(opts)
    if options.controls:
        for ref in options.references:
            permissions(model, ref)
    if options.grid:
        for arm in [
            "random64",
            "distinct16",
            "joint16",
            "distinct256",
            "joint256",
            "random16",
            "random256",
        ]:
            for ref in options.references:
                one(model, ref, arm, options.mode)
            opts.arms.append(arm)
            report(opts)
    print("Completed", options.mode, options.references, opts.arms, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="joint", choices=["joint", "rewrite-joint"])
    p.add_argument(
        "--references", nargs="+", required=True, choices=["gray", "noimage"]
    )
    p.add_argument("--grid", action="store_true")
    p.add_argument("--controls", action="store_true")
    with torch.inference_mode():
        series(p.parse_args())
