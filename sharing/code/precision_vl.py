"""Fixed native VLM patches with different arithmetic for the last three labels. No new mask."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from nativekit import arr, assess, bootstrap, draws, patch, read
from output_paths import OUT, B, P, load, put, rms, table
from programs import restore_program
from thin import Lite


def variants(r, q, down32):
    g = r.norm(q)
    y = r.score(q)
    e = r.E.float()
    c = F.linear(g.float(), e)

    def factor(t):
        t = t.float()
        return F.linear(
            t * torch.rsqrt(t.square().mean(-1, keepdim=True) + r.eps) * r.g.float(), e
        )

    a = F.linear(g.float(), e - e.mean(0, keepdim=True))
    return dict(
        bf16=y,
        head32=arr(c),
        center_cast=arr((c - c.mean(-1, keepdim=True)).bfloat16().float()),
        contrast_head_cast=arr(a.bfloat16().float()),
        norm32=arr(factor(q)),
        down32=arr(factor(down32)),
    )


def trace(r, z=None, mask=None):
    if z is not None:
        r.load(z["cols"], patch(z, mask))
    else:
        r.load()
    q = r.p + r.proj()
    q32 = r.p.float() + F.linear(r.a.float(), r.w.float())
    return variants(r, q, q32)


def ties(v):
    return (v == v.max(1, keepdims=True)).sum(1) > 1


@torch.inference_mode()
def main():
    vl = load("caches/vl.npz")
    rows = []
    for q2 in [False]:
        h = read("test", q2)
        tag = "Q2" if q2 else "Q1"
        r = Lite(vl, h, 3)
        pre = trace(r)
        assert np.array_equal(pre["bf16"], h["y"])
        inv, w = draws(load("data/index.npz")["grp"][h["idx"]])
        w = w.astype(float)
        ones = np.ones(64, bool)
        for ref in ("gray", "noimage"):
            for method in ["alt"]:
                for arm in ["separate", "joint"]:
                    key = f"{method}_64_{arm}"
                    z = restore_program(vl, P / "design" / ref / (key + ".npz"))
                    allq = [pre] + [trace(r, z, m) for m in [ones, ~z["own"], z["own"]]]
                    if method == "alt":
                        root = (
                            Path("caches/actual")
                            / ("rewrite-joint" if q2 else "joint")
                            / ref
                            / ("distinct64" if arm == "separate" else "joint64")
                        )
                        assert all(
                            np.array_equal(a["bf16"], load(root / (op + ".npz"))["y"])
                            for op, a in zip(("all", "rp", "rn"), allq[1:])
                        )
                    data = {k: np.stack([vv[k] for vv in allq]) for k in pre}
                    put(
                        P / "precision_vl" / tag / ref / (key + ".npz"),
                        idx=h["idx"],
                        **data,
                    )
                    base0 = 0.0
                    for label, (y, u, p, n) in data.items():
                        dv = (u - y) @ B
                        dp = (p - y) @ B
                        dn = (n - y) @ B
                        z0 = assess(dv, dv, dp, dn)
                        bs = bootstrap(dv, dv, dp, dn, inv, w)
                        if label == "bf16":
                            base = bs[:, 3]
                        lo, hi = np.quantile(bs[:, 3] - base, [0.025, 0.975])
                        original = data["bf16"]
                        diffs = (data[label].argmax(2) != original.argmax(2)).sum(1)
                        rows.append(
                            dict(
                                prompt=tag,
                                ref=ref,
                                selection=method,
                                arm=arm,
                                method=label,
                                n=len(y),
                                undoP=z0["undoP"],
                                undoN=z0["undoN"],
                                worst=z0["worst"],
                                delta=z0["worst"] - base0 if label != "bf16" else 0,
                                delta_lo=lo,
                                delta_hi=hi,
                                base_flips=diffs[0],
                                full_flips=diffs[1],
                                rp_flips=diffs[2],
                                rn_flips=diffs[3],
                                base_ties=ties(y).sum(),
                                full_ties=ties(u).sum(),
                                rms_deltaP=rms(dv[:, 0]),
                                rms_deltaN=rms(dv[:, 1]),
                            )
                        )
                        if label == "bf16":
                            base0 = z0["worst"]
                    print(
                        tag,
                        ref,
                        key,
                        "E",
                        [round(d["worst"], 4) for d in rows[-len(pre) :]],
                    )
        table(OUT / "precision_vl.csv", rows)


if __name__ == "__main__":
    main()
