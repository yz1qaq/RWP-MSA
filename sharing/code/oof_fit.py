"""MVSA-Multiple. One out-of-fold score per example per extraction policy.
Run this first. No test statistic or human vote is used in any selection.
"""

import hashlib
import itertools
import time

import fold_states as path_ops
import numpy as np
import torch
from fit import design, pursuit
from output_paths import OUT, B, P, filehash, load, put, save, table
from programs import cases, nativeprogram, sharing, somp

BANK = P / "oof"
SPLIT = 132607
BUDGET = (5, 10)


def part(g):
    ids = np.unique(g)
    assert len(ids) == 17807 and len(g) == 19596
    bins = np.array_split(np.random.default_rng(SPLIT).permutation(ids), 10)
    code = np.full(len(g), -1, dtype=int)
    for j, b in enumerate(bins):
        code[np.isin(g, b)] = j
    assert code.min() == 0 and code.max() == 9
    return code


def folds(g):
    code = part(g)
    for f in range(5):
        te = code // 2 == f
        dv = code == (2 * f + 2) % 10
        tr = ~(te | dv)
        assert not np.any(te & dv)
        ix = [np.flatnonzero(i) for i in (tr, dv, te)]
        gs = [len(np.unique(g[i])) for i in ix]
        assert sum(gs) == 17807
        yield (
            f,
            ix,
            dict(
                train_n=len(ix[0]),
                valid_n=len(ix[1]),
                test_n=len(ix[2]),
                train_g=gs[0],
                valid_g=gs[1],
                test_g=gs[2],
            ),
        )


@torch.inference_mode()
def train():
    assert not (OUT / "oof_lock.json").exists()
    start = time.time()
    vl = load("caches/vl.npz")
    d, t, eng = path_ops.data(vl)
    x = design(d, float(vl["eps"]))
    y0 = d["y"]
    g = load("data/index.npz")["grp"]
    assert np.array_equal(d["idx"], np.arange(len(g)))
    code = part(g)
    put(
        BANK / "index.npz",
        idx=d["idx"],
        group=g,
        bin=code,
        original=y0,
        gray=t["gray"],
        noimage=t["noimage"],
    )
    draws = []
    choices = []
    ver = []
    grid = []
    support = []
    for fold, (it, iv, ie), sz in folds(g):
        folder = BANK / str(fold)
        put(folder / "part.npz", train=it, dev=iv, test=ie)
        train_x = x[it]
        for ref, sel in itertools.product(["gray", "noimage"], ["alt", "somp"]):
            point = dict(fold=fold, ref=ref, selection=sel)
            y = (t[ref][it] - y0[it]) @ B
            z = (t[ref][iv] - y0[iv]) @ B
            col = pursuit(train_x, y, 64, "cuda") if sel == "alt" else somp(train_x, y)
            assert len(np.unique(col)) == 64
            a = train_x[:, col].astype(float)
            b = x[np.ix_(iv, col)].astype(float)
            curr = []
            path = folder / ref / sel
            support.append(
                dict(**point, **sz, cols_sha=hashlib.sha256(col.tobytes()).hexdigest())
            )
            for key, beta, info, fixed, init in cases(
                a, y, b, z, np.arange(64), sel, curve=True
            ):
                if not (key in ("separate", "joint") or key.startswith("penalty_")):
                    break
                rec = dict(**point, kind=key)
                model = nativeprogram(vl, col, beta, b, fixed)
                pred = path_ops.check(eng, model, rec, ver)
                v = path_ops.evaluate_set(y0, t[ref], pred, iv)
                put(
                    path / (key + ".npz"),
                    cols=col,
                    beta=beta,
                    initial=init,
                    own=model["own"],
                    actual=model["actual"],
                    dev_idx=iv,
                    test_idx=ie,
                    **{"dev_" + k: u[iv] for k, u in pred.items()},
                    **{"test_" + k: u[ie] for k, u in pred.items()},
                )
                curr.append(
                    dict(
                        **rec,
                        lam=info["lam"],
                        share=sharing(a, y, model["actual"]),
                        stored_sha=hashlib.sha256(model["D"].tobytes()).hexdigest(),
                        **{"dev_" + k: m for k, m in v.items()},
                    )
                )
                for lam, loss in info["valid_scores"].items():
                    grid.append(
                        dict(
                            **rec,
                            lam=lam,
                            selected=lam == info["lam"],
                            dev_linear=100 * loss,
                        )
                    )
            assert len(curr) == 12
            draws.extend(curr)
            for cap in BUDGET:
                ok = [r for r in curr if r["dev_worst"] <= cap]
                p = (
                    min(ok, key=lambda r: (r["dev_fit"], r["dev_worst"]))
                    if ok
                    else min(curr, key=lambda r: (r["dev_worst"], r["dev_fit"]))
                )
                choices.append(
                    dict(
                        **point,
                        budget=cap,
                        feasible=len(ok),
                        kind=p["kind"],
                        dev_fit=p["dev_fit"],
                        dev_worst=p["dev_worst"],
                    )
                )
            print("valid", point, len(draws), "seconds", round(time.time() - start, 1))
            for name, obj in [
                ("validation", draws),
                ("decisions", choices),
                ("arithmetic", ver),
                ("ridge", grid),
                ("support", support),
            ]:
                table(OUT / f"oof_{name}.csv", obj)
        del train_x
    assert (
        len(draws) == 240
        and len(ver) == 2160
        and len(grid) == 1200
        and len(choices) == 40
    )
    save(
        OUT / "oof_lock.json",
        {
            n: filehash(OUT / f"oof_{n}.csv")
            for n in ["validation", "decisions", "arithmetic", "ridge", "support"]
        },
    )


if __name__ == "__main__":
    train()
