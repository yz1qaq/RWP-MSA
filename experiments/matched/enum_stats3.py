"""All-permutation statistics validated against raw arrays and original R2 controls."""

from stats3 import *
from itertools import combinations


def evaluate(sum3, i):
    num = sum3[..., 2].copy()
    num[..., i] = sum3[..., i, 1]
    return 100 * np.sqrt(np.maximum(num, 0) / sum3[..., 0])


def analyze(key):
    z = load(ofile(key, "meta"))
    ok = z["movable"]
    by, w = bootstrap(z["group"][ok], key + "/response")
    ng = w.shape[1]
    summary = []
    details = []
    boot = {}
    control = {}
    root = D3 / key / "enumeration"
    cases = ["compact_initial", "compact_ridge", "dedicated_initial", "dedicated_ridge"]
    if key in ("crema", "sims2", "meld"):
        cases += [prefix + str(i) for prefix in ("adj", "own") for i in range(10)]
    for name in cases:
        previous = key in ("sims2", "meld") and name.startswith(("adj", "dedicated"))
        stem = key + "_original"
        if previous:
            fn = {"dedicated_initial": "original", "dedicated_ridge": "ridge"}.get(
                name, name
            )
            path = D / "pairs" / stem / (fn + ".npz")
            rec = read(path.with_suffix(".json"))
            assert sha(path) == rec["included_sha256"]
            raw = HERE / "detail/pairs" / stem / path.name
            assert sha(raw) == rec["raw_sha256"]
            before = load(
                ofile(
                    key, "dedicated_initial" if fn == "original" else "dedicated_ridge"
                )
            )["full"][0]
            with np.load(raw) as t:
                full = t["full"][0]
            changed = int((pred(full) != pred(before)).sum())
            drift = float(abs(full - before).max())
        else:
            path = root / (name + ".npz")
            meta = read(path.with_suffix(".json"))
            raw = root / (name + "_raw.npz")
            assert sha(path) == meta["sha_stats"] and sha(raw) == meta["sha_raw"]
            changed = meta["changed"]
            drift = meta["max_logit_gap"]
        data = load(path)
        slots = data["slots"]
        n = len(slots)
        pairs = list(combinations(range(n), 2))
        ncase = len(pairs)
        assert np.array_equal(data["selection"][:ncase, :2], np.array(pairs))
        assert np.array_equal(data["groups"], np.unique(z["group"][ok]))
        sq = data["squares"][:ncase]
        assert sq.shape == (ncase, ng, 4, 3)
        assert np.max(abs(sq[..., 0] - sq[0, :, :, 0])) < 1.0e-8
        with np.load(raw) as time_scores:
            assert np.array_equal(time_scores["index"], z["idx"])
            base = dresp(time_scores["full"])[:, ok]
            for idx, res in enumerate(time_scores["outputs"][:ncase]):
                y = dresp(res)[:, ok]
                s = grouptotal(
                    by, np.stack([(a * a).mean(0) for a in (base, y, y - base)], -1)
                )
                assert np.max(abs(s - sq[idx])) < 1e-7
        if not name.startswith(("adj", "own")):
            # One draw matrix for compact and dedicated choices, preserving covariation.
            DQ = (w @ sq.transpose(1, 0, 2, 3).reshape(ng, -1)).reshape(
                len(w), ncase, 4, 3
            )
        tol = 0.0
        for i, u in enumerate(AX):
            err = evaluate(sq.sum(1), i)
            E = err.max(-1)
            top = np.argsort(E, kind="stable")
            winner = top[0]
            second = top[1]

            def tag(pos):
                return "+".join(str(int(slots[k]) + 1) for k in pairs[pos])

            elem = dict(
                model=key,
                layout=name,
                action=u,
                choices=ncase,
                n=int(ok.sum()),
                ng=ng,
                mismatch=changed,
                full_gap=drift,
                best=float(E[winner]),
                units=tag(winner),
                second=float(E[second]),
                runner=tag(second),
            )
            if not name.startswith(("adj", "own")):
                ix = 4 + 2 * i if n == 12 else 2 * (i % 2)
                ind = pairs.index((ix, ix + 1))
                db = evaluate(DQ, i).max(-1)
                boot[name, u] = (E[winner], db.min(-1))
                other = np.arange(ncase) != ind
                gap = db[:, other].min(1) - db[:, ind]
                full = next(
                    q
                    for q in readtab(key + "/responses")
                    if q["state"]
                    == (name if n == 12 else name.replace("compact", "whole"))
                    and q["action"] == u
                )
                tol = abs(float(full["E"]) - E[ind])
                assert tol < 0.01, (key, name, u, tol)
                elem.update(
                    assigned=E[ind],
                    assigned_units=tag(ind),
                    rank=int(1 + np.flatnonzero(top == ind)[0]),
                    assigned_P1=float((gap > 0).mean()),
                    **bounds("best_gap", float(E[other].min() - E[ind]), gap)
                )
            summary.append(elem)
            for rank, j in enumerate(top, 1):
                details.append(
                    dict(
                        model=key,
                        layout=name,
                        action=u,
                        units=tag(j),
                        rank=rank,
                        E=E[j],
                        **dict(zip(AX, err[j]))
                    )
                )
        print(key, name, len(pairs), changed, round(float(drift), 6), flush=True)
    pairs = []
    for u in AX:
        for typ in ("initial", "ridge"):
            a, b = boot["compact_" + typ, u]
            c, d = boot["dedicated_" + typ, u]
            pairs.append(
                dict(
                    model=key,
                    calibration=typ,
                    action=u,
                    compact=a,
                    dedicated=c,
                    **bounds("delta", a - c, b - d)
                )
            )
    mix = []
    for prefix in ("adj", "own"):
        for u in AX:
            rows = [
                r
                for r in summary
                if r["layout"].startswith(prefix) and r["action"] == u
            ]
            if not rows:
                continue
            assert len(rows) == 10
            m = [r["best"] for r in rows]
            mix.append(
                dict(
                    model=key,
                    directions=prefix,
                    action=u,
                    lowest=min(m),
                    median=np.median(m),
                    highest=max(m),
                    mismatch=sum(r["mismatch"] for r in rows),
                    max_gap=max(r["full_gap"] for r in rows),
                )
            )
    table(key + "/search", summary)
    table(key + "/choices", details)
    table(key + "/best_gap", pairs)
    if mix:
        table(key + "/mixed", mix)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        analyze(k)
