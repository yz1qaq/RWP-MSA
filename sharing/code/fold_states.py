"""Preserve the original arithmetic for the five disjoint test folds."""

import numpy as np
import torch
from grid import infer
from matched import Match
from nativekit import SP, Replay, aux, evaluate, head, patch, read, refy, watch
from output_paths import P, load, save
from portable import stable


def join_states():
    nn = len(np.load("data/index.npz")["grp"])
    raw = {}
    extra = ["a_diff", "q_diff", "y_diff"]
    diffs = {k: [] for k in extra}
    for sp in SP:
        h = read(sp)
        views = aux("bridge", sp, ["p", "y"])
        assert np.array_equal(h["y"], views["y"]) and np.array_equal(
            h["idx"], views["idx"]
        )
        for f in sorted((P / "bridge" / sp).glob("*.npz")):
            with np.load(f) as a:
                for k in extra:
                    diffs[k].append(int(a[k]))
        if sp == "test":
            assert np.array_equal(views["p"], h["p"])
        h["p"] = views["p"]
        for k, x in h.items():
            if k not in raw:
                raw[k] = np.empty((nn, *x.shape[1:]), x.dtype)
            raw[k][h["idx"]] = x
        del h
    check = {k: sum(v) for k, v in diffs.items()}
    print("fresh full-state check", check)
    save(P / "oof/refit_observation_check.json", check)
    assert not any(check.values())
    return raw


def data(vl):
    d = join_states()
    idx = load("data/index.npz")["split"]
    t = {r: np.empty_like(d["y"]) for r in ("gray", "noimage")}
    engines = []
    vv = head()
    for sp in SP:
        ix = np.flatnonzero(idx == sp)
        for r in t:
            t[r][ix] = refy(r, sp)
        h = {k: v[ix] for k, v in d.items()}
        assert np.array_equal(ix, h["idx"])
        core, kind = stable(vl, h)
        positions = np.arange(0, len(ix), 16)
        sample = np.concatenate(
            [
                np.arange(j, min(len(ix), j + 16))
                for j in (positions[len(positions) // 2], positions[-1])
            ]
        )
        small = {k: v[sample] for k, v in h.items()}
        exact = Match.__new__(Match)
        Replay.__init__(exact, vl, small, vv)
        assert torch.equal(exact.q, exact.p + exact.down("native"))
        assert np.array_equal(exact.stride_head(exact.q, True, False)[0], small["y"])
        engines.append((sp, ix, core, sample, exact))
        print("sample check", sp, kind, len(ix), len(sample))
    return d, t, engines


def check(eng, z, rec, ver):
    out = {
        k: np.empty((sum(len(e[1]) for e in eng), 3), dtype="float32")
        for k in ("full", "rp", "rn")
    }
    for sp, ix, r, sample, exact in eng:
        est = infer(r, z)
        for key, mask in zip(
            ["full", "rp", "rn"], [np.ones_like(z["own"]), ~z["own"], z["own"]]
        ):
            exact.load(z["cols"], patch(z, mask))
            y = exact.stride_head(exact.p + exact.down("native"), True, False)[0]
            out[key][ix] = est[key]
            diff = watch(y, est[key][sample])
            ver.append(dict(**rec, origin=sp, operation=key, n=len(y), **diff))
            assert diff["entries"] == 0, (rec, sp, key, diff)
    return out


def evaluate_set(y0, t, est, ix):
    return evaluate(y0[ix], t[ix], *[est[k][ix] for k in ("full", "rp", "rn")])
