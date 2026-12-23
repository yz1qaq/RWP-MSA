"""Descriptive class balance and sample accounting. Constant sign baseline uses test prevalence only as a reference."""

from stats3 import *
from human3 import arrays
import itertools


def run(key):
    z, S = arrays(key)
    records = []
    for cue in "AV":
        y = z["human" + cue]
        known = (abs(y) <= 1.0001) & (y != 0)
        tests = {"nonneutral": known}
        if "humanT" in z:
            tests["opposite_text"] = known & (y * z["humanT"] < 0)
        for name, ok in tests.items():
            g = z["group"][ok]
            s = np.sign(y[ok])
            by, w = bootstrap(g, key + "class/" + cue + name)
            for what in S:
                guess = np.sign(S[what][cue][ok, 0])
                b = dict(
                    model=key,
                    modality=cue,
                    scope=name,
                    effect=what,
                    n=len(g),
                    ng=w.shape[1],
                    constant_upper=100 * max((s > 0).mean(), (s < 0).mean()),
                )
                cols = []
                boot = []
                for label, prefix in [(-1, "neg"), (1, "pos")]:
                    select = s == label
                    match = select & (guess == label)
                    numerator = w @ grouptotal(by, match)
                    denominator = w @ grouptotal(by, select)
                    m = 100 * match.sum() / select.sum()
                    cols.append(m)
                    t = np.divide(
                        100 * numerator,
                        denominator,
                        out=np.full(len(w), np.nan),
                        where=denominator > 0,
                    )
                    boot.append(t)
                    b.update(
                        {
                            prefix + "_count": int(select.sum()),
                            prefix + "_correct": int(match.sum()),
                            **bounds(prefix + "_recall", m, t),
                        }
                    )
                b.update(bounds("balanced", np.mean(cols), np.mean(boot, 0)))
                records.append(b)
    table(key + "/sign_balance", records)


def counts():
    from program_edit import data_for

    res = []
    for ds in ["sims2", "meld", "crema"]:
        d = (
            load(K3 / "crema.npz")
            if ds == "crema"
            else data_for(ds, 3, "confirm", "standard")[0]
        )
        for part0 in ["train", "test"]:
            i = d["split"] == part0
            truth = d["y"][i]
            rec = dict(
                corpus=ds,
                split=part0,
                n=len(truth),
                sources=len(set(d["group"][i])),
                blocks=len(set(d["block"][i])),
                negative=int((truth == 0).sum()),
                neutral=int((truth == 1).sum()),
                positive=int((truth == 2).sum()),
            )
            if part0 == "test":
                q = load(ofile(ds, "meta"))
                assert np.array_equal(q["idx"], d["idx"][i])
                rec.update(
                    movable=int(q["movable"].sum()),
                    movable_ng=len(set(q["group"][q["movable"]])),
                )
            if ds == "crema":
                for c in ("A", "V"):
                    y = d["human" + c][i]
                    rec.update(
                        {
                            c + "_neg": int((y == -1).sum()),
                            c + "_neutral": int((y == 0).sum()),
                            c + "_pos": int((y == 1).sum()),
                            c + "_ambiguous": int((y == 9).sum()),
                        }
                    )
            res.append(rec)
    table("samples", res)


if __name__ == "__main__":
    for k in [
        "sims2",
        "sims2_new5",
        "crema",
        "crema_transfer",
        "crema_distil",
        "crema_electra",
    ]:
        run(k)
    counts()
