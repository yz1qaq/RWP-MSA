"""Compare the real-arithmetic final layer, cached BF16 suffix, and original forward."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from bound import data, lower_bound
from fit import B, cat, dump, fp, mask_score, score
from native import atomic, unpack


@torch.inference_mode()
def prepare(mode):
    vl = dict(np.load("caches/vl.npz"))
    observed = cat(mode, "test", ["a", "p", "q", "y", "idx"])
    eps = float(vl["eps"])
    p = unpack(observed["p"])
    a = unpack(observed["a"])
    W = unpack(vl["D"])
    gamma = unpack(vl["gamma"])
    E = unpack(vl["L"])
    read = (
        (gamma.double()[:, None] * (E.double().T @ torch.as_tensor(B, device=a.device)))
        .cpu()
        .numpy()
    )
    print("Preparing real suffix", mode, tuple(a.shape), flush=True)
    # Recompute the unedited down projection in float64 at the measured BF16 inputs.
    q = (p.double() + F.linear(a.double(), W.double())).cpu().numpy()

    def score_at(weight):
        raw = p + F.linear(a, weight)
        z = raw.float()
        final = (
            gamma * (z * torch.rsqrt((z * z).mean(-1, keepdim=True) + eps)).bfloat16()
        )
        return raw, F.linear(final, E).float().cpu().numpy()

    base, y = score_at(W)
    h = fp(observed["q"])
    checks = dict(
        n=len(a),
        bf16_residual_entries_changed=int(np.sum(h != base.float().cpu().numpy())),
        bf16_label_entries_changed=int(np.sum(y != observed["y"])),
        bf16_decision_changes=int(np.sum(y.argmax(1) != observed["y"].argmax(1))),
    )
    print("Shape comparison", checks, flush=True)
    return observed, q, read, eps, checks, y, score_at, W


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    original, q, H, eps, checks, y, score_at, W = prepare(args.mode)
    checks["mode"] = args.mode
    dump("results/suffix_" + args.mode + ".json", checks)
    for ref in args.references:
        prefix = "" if args.mode == "joint" else "rewrite-"
        reference = cat(prefix + ref, "test", ["y"])["y"]
        targets = (reference - original["y"]) @ B
        root = Path("caches/suffix") / args.mode / ref
        root.mkdir(parents=True, exist_ok=True)
        output = {}
        for arm in args.arms:
            fit = dict(np.load("caches/fit/" + ref + "/" + arm + ".npz"))
            cols = fit["cols"].tolist()
            a = fp(original["a"][:, cols]).astype(float)
            X = a / np.sqrt(
                np.mean(fp(original["q"]) ** 2, axis=1, keepdims=True) + eps
            )
            D = fp(fit["D"]).astype(float) - fp(fit["orig"]).astype(float)
            assert np.allclose(D.T @ H, fit["actual"], atol=1.0e-8)
            d = data(a, q, D, H, eps)
            p = fit["own"]
            masks = {"all": np.ones(len(cols), bool), "rp": ~p, "rn": p}
            bounds = [lower_bound(d, 0, ~p), lower_bound(d, 1, p)]
            raw = dict(
                idx=original["idx"],
                base=y,
                reported=original["y"],
                target=reference,
                ext=X @ fit["beta"],
                quant=X @ fit["actual"],
                real=d["y"],
                mean=fit["mean"],
            )
            for name, mask in masks.items():
                sel = np.array(cols)[mask].tolist()
                wt = W.clone()
                wt[:, sel] = unpack(fit["D"][:, mask].copy())
                _, raw[name] = score_at(wt)
                raw["real_" + name] = d["evaluate"](mask)
            atomic(root / (arm + ".npz"), **raw)
            output[arm] = dict(
                real=bounds,
                reference_fixed=score(targets, X @ fit["beta"]),
                quantized_fixed=score(targets, X @ fit["actual"]),
                heldout_linear_rollback=mask_score(X, fit["actual"], p),
            )
            print(
                ref,
                arm,
                "fixed",
                round(output[arm]["reference_fixed"], 4),
                "cert",
                [(round(v["bound"], 4), round(v["real_error"], 4)) for v in bounds],
                flush=True,
            )
        dump("results/bound_" + args.mode + "_" + ref + ".json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="joint", choices=["joint", "rewrite-joint"])
    parser.add_argument("--references", nargs="+", default=["gray", "noimage"])
    parser.add_argument(
        "--arms",
        nargs="+",
        default=[
            k + str(i) for i in [16, 64, 256] for k in ["distinct", "joint", "random"]
        ],
    )
    with torch.inference_mode():
        run(parser.parse_args())
