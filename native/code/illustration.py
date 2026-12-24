"""Recheck the introductory example on the 647 validation items, with identical inputs."""

import sys
from pathlib import Path

import bank8
import matched3 as m
import numpy as np
from common8 import put


def cases(off, on, te):
    y = te["y"]
    a = off.argmax(1)
    b = on.argmax(1)
    x = off[:, 2] - off[:, 0]
    v = on[:, 2] - on[:, 0]
    delta = np.abs(v - x)
    result = {}
    for name, w in [
        ("corrected", (a != y) & (b == y)),
        ("introduced", (a == y) & (b != y)),
    ]:
        j = np.flatnonzero(w)
        median = np.median(delta[j])
        k = j[np.lexsort((te["idx"][j], np.abs(delta[j] - median)))[0]]
        result[name] = dict(
            count=len(j),
            row=te["idx"][k],
            truth=y[k],
            off=x[k],
            on=v[k],
            prior=a[k],
            after=b[k],
            median=median,
        )
    result.update(n=len(y), other=np.sum((a != y) & (b != y) & (a != b)))
    return result


def run(root, work):
    a = bank8.dataset("sims2")
    z, h = m.fc.data_for("sims2", 3, "confirm", "standard")
    assert np.array_equal(z["idx"][z["split"] == "train"], a.tr["idx"])
    val = z["split"] == "valid"
    assert val.sum() == 647
    te = m.part(z, val)
    av = m.pe.extra(te, "tav")
    data = {}
    out = work / "private" / "illustration"
    out.mkdir(exist_ok=True, parents=True)
    for name in ["initial", "analytic"]:
        W = a.M["V"]
        if name == "analytic":
            W = np.load(root / "calibration/sims2/exact/coeff.npz")["V"]
        M = dict(a.M, V=W)
        p = bank8.bank(M)
        old = m.pe.backup(a.net, p["positions"])
        off = m.ad.replace(p, old, list(range(8, 12)))
        before, after = [m.logits(a, b, h=h["pre"][val], av=av) for b in (off, p)]
        assert m.pe.is_back(a.net, old)
        d = cases(before, after, te)
        print(name, d, flush=True)
        data[name] = d
        if not (out / (name + ".npz")).exists():
            np.savez(
                out / (name + ".npz"), IA=before, IAV=after, y=te["y"], row=te["idx"]
            )
        if name != "analytic":
            continue
        restored = [m.ad.replace(p, old, i) for i in [[8, 9], [10, 11]]]
        scores = {}
        errors = {}
        for label, op in zip(
            ["off", "on", "restoreP", "restoreN"], [off, p, *restored]
        ):
            cached = m.logits(a, op, h=h["pre"][val], av=av)
            with m.n.written(a.net, op):
                idx, y = m.pe.direct(
                    a.net, a.t, a.lang, a.ix, te, op, av, count=len(av)
                )
            assert np.array_equal(idx, np.arange(len(av)))
            assert m.pe.is_back(a.net, old)
            scores[label] = y
            errors[label] = dict(
                max_abs=np.max(abs(cached - y)),
                gaps=(cached.argmax(1) != y.argmax(1)).sum(),
            )
        native = cases(scores["off"], scores["on"], te)
        native["errors"] = errors
        for k in ("corrected", "introduced"):
            j = np.flatnonzero(te["idx"] == native[k]["row"])[0]
            for lab, w in scores.items():
                native[k][lab + "_P"] = w[j, 2] - w[j, 0]
                native[k][lab + "_N"] = w[j, 1] - (w[j, 0] + w[j, 2]) / 2
                native[k][lab + "_class"] = w[j].argmax()
        print("native", native)
        put(work / "results" / "illustration_native.json", native)
        np.savez(out / "native.npz", **scores, y=te["y"], row=te["idx"])
    put(work / "results" / "illustration.json", data)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
