"""One-layer-earlier control. Identity residual transport is an approximation, not a local derivative fit.
Apply at every position. Replay the exact entire final transformer layer. Check direct pixels+tokens on sampled batches."""

import sys

import numpy as np
import torch
from fit import cat, design, pursuit
from nativekit import (
    BSKEYS,
    arr,
    aux,
    bootstrap,
    digest,
    draws,
    evaluate,
    pack,
    patch,
    refy,
    unpack,
)
from output_paths import OUT, B, P, load, put, table
from programs import cases, restore_program, savecase, somp


def fit():
    vl = load("caches/vl.npz")
    vl["D"] = load(P / "bridge/meta.npz")["D"]
    samples = []
    for sp in ["train", "valid"]:
        v = aux("bridge", sp, ["a2", "y"])
        q = cat("joint", sp, ["q"])["q"]
        samples.append((design(dict(q=q, a=v["a2"]), float(vl["eps"])), v["y"]))
    (x, y0), (v, z0) = samples
    rows = []
    for ref in ["gray", "noimage"]:
        y = (refy(ref, "train") - y0) @ B
        z = (refy(ref, "valid") - z0) @ B
        for sel in ["alt", "somp"]:
            cols = pursuit(x, y, 64, "cuda") if sel == "alt" else somp(x, y)
            for name, beta, info, fix, op in cases(x, y, v, z, cols, sel, curve=False):
                dst = P / "early" / f"{ref}_{sel}_{name}.npz"
                rows.append(
                    dict(
                        ref=ref,
                        **savecase(
                            dst, vl, x, y, v, z, cols, sel, name, beta, info, fix, op
                        ),
                    )
                )
                print(ref, sel, name, rows[-1]["valid"])
    table(OUT / "early_fit.csv", rows)


def cases_for_replay(vl):
    for ref in ("gray", "noimage"):
        for sel in ("alt", "somp"):
            for arm in ("separate", "joint"):
                z = restore_program(vl, P / "early" / f"{ref}_{sel}_{arm}.npz")
                for k, mask in zip(
                    ["full", "rp", "rn"], [np.ones_like(z["own"]), ~z["own"], z["own"]]
                ):
                    yield (
                        f"{ref}_{sel}_{arm}_{k}",
                        z["cols"].tolist(),
                        unpack(patch(z, mask)),
                    )


def forward():
    from native import Runner, rows

    r = Runner(observe=False)
    vl = load("caches/vl.npz")
    vl["D"] = load(P / "bridge/meta.npz")["D"]
    net = r.net
    ff = net.layers[-2].mlp.down_proj
    last = net.layers[-1]
    assert np.array_equal(pack(ff.weight), vl["D"])
    original = ff.weight.detach().clone()
    programs = list(cases_for_replay(vl))
    obs = {}
    hooks = []

    def capture_a(m, x):
        obs["a"] = x[0]

    def capture_p(m, x):
        obs["p"] = x[0]

    def lastargs(m, x, kw):
        obs["x"] = x
        obs["kw"] = kw.copy()

    def connect():
        hooks.append(ff.register_forward_pre_hook(capture_a))
        hooks.append(
            net.layers[-2].post_attention_layernorm.register_forward_pre_hook(capture_p)
        )
        hooks.append(last.register_forward_pre_hook(lastargs, with_kwargs=True))

    def disconnect():
        for handle in hooks:
            handle.remove()
        hooks.clear()

    def rerun():
        v = ff(obs["a"]) + obs["p"]
        result = last(v, *obs["x"][1:], **obs["kw"])
        z = result if isinstance(result, torch.Tensor) else result[0]
        return r.model.lm_head(net.norm(z)[:, -1:])[:, 0]

    data, batches = rows("test")
    folder = P / "early_obs"
    folder.mkdir(exist_ok=True)
    recorded = load("caches/actual/joint/original.npz")
    for j, idx in enumerate(batches):
        dest = folder / ("%03d.npz" % j)
        if dest.exists():
            a = load(dest)
            assert np.array_equal(a["idx"], idx) and np.array_equal(
                a["names"], [v[0] for v in programs]
            )
            continue
        x = r.inputs(data, idx, "joint")
        obs.clear()
        connect()
        try:
            y = r.run(x)
        finally:
            disconnect()
        before = digest(y)
        assert before == recorded["digest"][j]
        assert torch.equal(y, rerun())
        vals = []
        checks = []
        names = []
        for code, cols, w in programs:
            try:
                ff.weight[:, cols] = w
                v = rerun()
                if j in [0, 127, 255]:
                    raw = r.run(x)
                    assert torch.equal(v, raw), (code, j, int((v != raw).sum()))
                    checks.append(digest(raw))
                vals.append(arr(v[:, r.lab].float()))
                names.append(code)
            finally:
                ff.weight[:, cols] = original[:, cols]
        assert torch.equal(original, ff.weight) and torch.equal(y, rerun())
        put(
            dest,
            idx=idx,
            y=arr(y[:, r.lab].float()),
            edits=np.stack(vals),
            names=np.array(names),
            checks=np.array(checks),
            digest=before,
        )
        if j % 10 == 0 or j == len(batches) - 1:
            print(j + 1, len(batches), "controls", len(checks))
    states = [load(folder / ("%03d.npz" % i)) for i in range(len(batches))]
    assert sum(len(d["checks"]) for d in states) == 3 * len(programs)
    y = np.concatenate([d["y"] for d in states])
    all_edits = np.concatenate([d["edits"] for d in states], axis=1)
    assert np.array_equal(y, recorded["y"])
    meta = load("data/index.npz")
    inv, w = draws(meta["grp"][recorded["idx"]])
    w = w.astype(float)
    stats = []
    for i in range(0, len(programs), 3):
        name = programs[i][0]
        ref, sel, arm, _ = name.split("_")
        t = refy(ref, "test")
        val = evaluate(y, t, *all_edits[i : i + 3])
        ci = bootstrap(*[(k - y) @ B for k in [t, *all_edits[i : i + 3]]], inv, w)
        for k, col in enumerate(BSKEYS):
            val[col + "_lo"], val[col + "_hi"] = np.quantile(ci[:, k], [0.025, 0.975])
        stats.append(dict(ref=ref, selection=sel, arm=arm, n=len(y), controls=3, **val))
        print(name, val["fit"], val["worst"])
    table(OUT / "early_eval.csv", stats)


if __name__ == "__main__":
    with torch.inference_mode():
        dict(fit=fit, forward=forward)[sys.argv[1]]()
