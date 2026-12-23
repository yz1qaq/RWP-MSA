"""Exploratory differences between repair policies, on already fixed predictions. No threshold fitting.
The same clips use the same damage and trigger. Resample whole speakers, episodes or source videos.
"""

from stats3 import *


def run(key):
    z = load(ofile(key, "meta"))
    y = z["y"]
    g = z["group"]
    records = []
    for typ in ("fault", "quality"):
        if key == "sims2" and typ == "quality":
            continue
        p = D3 / key / "damage"
        q = load(p / (typ + "_actions.npz"))
        base = readtab(key + "/" + typ)
        cases = (
            [("sd1", "V"), ("sd2", "V"), ("sd4", "V"), ("swap", "V")]
            if typ == "fault"
            else [("low_sharpness", "V"), ("low_rms", "A")]
        )
        for damage, m in cases:
            sub = (
                load(p / ("condition_" + damage + ".npz"))["broken"]
                if typ == "fault"
                else q[damage]
            )
            for scope, idx in [
                ("all", np.ones(len(y), bool)),
                ("damaged" if typ == "fault" else "flagged", sub),
            ]:
                grp, w = bootstrap(g[idx], key + "/fault/" + digest(idx))
                for gate in (["known", "alert"] if typ == "fault" else ["quality"]):

                    def measure(state, act):
                        pred = q["__".join((state, damage, gate, act))][idx]
                        scores, boot, _ = per_metrics(grp, w, y[idx], pred)
                        ref = next(
                            r
                            for r in base
                            if [
                                r[f]
                                for f in (
                                    "state",
                                    "damage",
                                    "policy",
                                    "action",
                                    "scope",
                                )
                            ]
                            == [state, damage, gate, act, scope]
                        )
                        for k in ["acc", "f1"]:
                            assert abs(scores[k] - float(ref[k])) < 1e-10
                        return pred, scores, boot

                    system = "dedicated_ridge"
                    op = m + "P"
                    A, sa, ba = measure(system, op)
                    for other, op2 in [
                        (system, "keep"),
                        (system, "remove" + m),
                        (system, m + "N"),
                        ("external", op),
                        ("compact_ridge", op),
                        ("parallel_ridge", op),
                    ]:
                        B, sb, bb = measure(other, op2)
                        good = A == y[idx]
                        g2 = B == y[idx]
                        gained = int((good & ~g2).sum())
                        lost = int((~good & g2).sum())
                        out = dict(
                            model=key,
                            damage=damage,
                            policy=gate,
                            scope=scope,
                            n=len(A),
                            ng=w.shape[1],
                            left=system,
                            op=op,
                            right=other,
                            op2=op2,
                            changed=int((A != B).sum()),
                            gained=gained,
                            lost=lost,
                            net=gained - lost,
                        )
                        for k in ("acc", "f1", "U_rec"):
                            delta = sa[k] - sb[k]
                            out.update(bounds("d_" + k, delta, ba[k] - bb[k]))
                        assert abs(out["d_acc"] - 100 * out["net"] / len(A)) < 1e-9
                        records.append(out)
                        if scope == "all" and op2 == "remove" + m:
                            print(
                                key,
                                damage,
                                gate,
                                gained,
                                lost,
                                *[
                                    round(float(out[k]), 3)
                                    for k in ("d_acc", "d_acc_lo", "d_acc_hi", "d_f1")
                                ]
                            )
    table(key + "/repair_pairs", records)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
