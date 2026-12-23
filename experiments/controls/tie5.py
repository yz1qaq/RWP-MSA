"""Tie sensitivity for saved decoder and readout probes. No refits. All rates use the original axes."""

from lib5 import *
from lib4 import oracle

QD = OUT / "qwen_diagnostics"


def ties(a, ideal):
    def top(x):
        return x >= x.max(1, keepdims=True) - 1e-10

    A, B = top(a), top(ideal)
    return dict(
        tied=(A.sum(1) > 1) | (B.sum(1) > 1),
        actual_tie=(A.sum(1) > 1),
        ideal_tie=(B.sum(1) > 1),
        raw=pred(a) != pred(ideal),
        stable=pred(A) != pred(B),
        minimum=~(A & B).any(1),
        maximum=(A | B).sum(1) > 1,
    )


def countties(q, x, scale):
    s = q["full"][0].astype(float) / scale
    b = {}
    for name in AX:
        a = q[name][0].astype(float) / scale
        i = oracle(s, x, name)
        b[name] = ties(a, i)
    return {k: np.stack([b[j][k] for j in AX], axis=1) for k in b[AX[0]]}


def report(q, x, scale):
    vals = countties(q, x, scale)
    t = {k: int(v.sum()) for k, v in vals.items()}
    assert (
        t["minimum"]
        <= min(t["raw"], t["stable"])
        <= max(t["raw"], t["stable"])
        <= t["maximum"]
    )
    t["denominator"] = int(vals["raw"].size)
    t["classification_ties"] = int(ties(q["full"][0], q["full"][0])["tied"].sum())
    return t


def verify():
    x = load(OUT / "qwen/external.npz")
    rows = []

    def calc(k, mode, condition, scale, loc):
        q = load(loc)
        r = report(q, x, scale)
        rows.append(dict(family=k, mode=mode, arm=condition, scale=scale, **r))
        return r

    for r in rows5("qwen_stages"):
        a, s = r["arm"], r["scale"]
        c = calc("scale", r["mode"], a, int(s), QD / "scale" / a / (s + ".npz"))
        assert c["raw"] == int(r["gaps"])
    for r in rows5("qwen_center"):
        c = calc(
            "offset",
            r["mode"],
            r["arm"],
            4,
            QD / "round" / r["mode"] / (r["arm"] + ".npz"),
        )
        for k in ("minimum", "maximum", "tied", "stable"):
            assert c[k] == int(r[k])
    for r in rows5("qwen_shapes"):
        loc, p = r["arm"].split("_")
        path = (
            QD / "native" / r["mode"] / p / "scores.npz"
            if loc == "shape"
            else OUT / "qwen" / r["mode"] / (p + ".npz")
        )
        c = calc("carrier", r["mode"], r["arm"], 4, path)
        assert c["raw"] == int(r["gaps"])
    tab5("qwen_ties", rows)
    print("verified", len(rows), "decoder arms")


if __name__ == "__main__":
    verify()
