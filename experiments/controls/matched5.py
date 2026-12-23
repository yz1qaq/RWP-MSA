"""Compare saved layouts against both their own and a common reference. No model fit or selection."""

from audit5 import *
from lib5 import save, tab5, record


def cirow(q, x):
    v = float(x[0])
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return {q: v, q + "_lo": lo, q + "_hi": hi}


def task(ds):
    p = Z / "cv" / ds
    folds = list(map(str, range(5)))
    meta = metadata(p, folds)
    ok = meta["movable"]
    g = meta["group"]
    labels = meta["y"]
    n = len(labels)
    groups, ids = np.unique(g, return_inverse=True)
    ix = ids.ravel()
    W = weights(g, "cv/" + ds, True)
    assert np.array_equal(W, data(p / "source_draws.npz")["weights"])
    W = np.vstack([np.ones(len(groups)), W])

    def agg(v, usable):
        r = np.zeros((len(groups),) + v.shape[1:])
        np.add.at(r, ix[usable], v[usable])
        return (W @ r.reshape(len(groups), -1)).reshape((len(W),) + r.shape[1:])

    den = agg(np.ones(n), np.ones(n, bool))

    def avg(q):
        return 100 * agg(q, np.ones(n, bool)) / den[:, None]

    arms = ["dedicated", "compact", "selected_compact"] + [
        "mix" + str(i) for i in range(10)
    ]
    d = harvest(p, "dedicated", folds, scale=4)
    t = harvest(p, "external", folds)
    primary = d["full"][0]

    def scoregoal(u):
        return np.stack([pred(u - (t["full"][0] - t[a][0])) for a in A], 1)

    ideal = scoregoal(primary)
    baseline = probes(d["full"])
    basis = np.column_stack(
        [np.array([-1, 0, 1]) / np.sqrt(2), np.array([-1, 2, -1]) / np.sqrt(6)]
    )
    box = {}
    tallies = []
    data_out = {}
    for arm in arms:
        m = (
            d
            if arm == "dedicated"
            else harvest(
                p,
                "compact" if arm == "selected_compact" else arm,
                folds,
                prefix=(
                    "sel_" if arm.startswith("mix") or arm == "selected_compact" else ""
                ),
                scale=4,
            )
        )
        y0 = m["full"][0]
        f = probes(m["full"])
        actual = np.stack([pred(m[a][0]) for a in A], 1)
        own = scoregoal(y0)
        ownbad = actual != own
        commonbad = actual != ideal
        shifts = (y0 - primary) @ basis
        t0 = dict(
            series=ds,
            arm=arm,
            n=n,
            eligible=int(ok.sum()),
            groups=len(groups),
            full_mismatch=int((pred(y0) != pred(primary)).sum()),
            delta_contrast_rms=np.sqrt(np.mean(shifts**2)),
            delta_contrast_max=np.max(np.abs(shifts)),
            ideal_mismatch=int((own != ideal).sum()),
            decisions=n * 4,
            post_mismatch=int(ownbad.sum()),
            shared_mismatch=int(commonbad.sum()),
        )
        tallies.append(t0)
        raw = dict(gap=avg(ownbad), shared_gap=avg(commonbad))
        scores = [probes(m[a]) for a in A]
        for tag, ref in [("E", f), ("shared_E", baseline)]:
            h = agg((ref**2).mean(0), ok)
            assert h.min() > 0
            val = []
            for j in range(4):
                v = scores[j] - ref
                v[..., j] = scores[j][..., j]
                numer = agg((v**2).mean(0), ok)
                val.append(100 * np.sqrt(numer / h).max(-1))
            raw[tag] = np.stack(val, 1)
        target = data(p / (arm + "_draws.npz"))
        for i, a in enumerate(A):
            for key, label in [("E", "E"), ("gap", "mismatch")]:
                assert np.max(abs(raw[key][1:, i] - target[a + "_" + label])) < 1.0e-6
        box[arm] = raw
    box["median"] = {
        key: np.median([box[m][key] for m in arms[3:]], axis=0) for key in box[arms[0]]
    }
    med = data(p / "mixed_median_draws.npz")
    for j, a in enumerate(A):
        for key, v in [("E", "E"), ("gap", "mismatch")]:
            assert np.max(abs(box["median"][key][1:, j] - med[a + "_" + v])) < 1.0e-6
    summary = []
    for arm, q in box.items():
        for j, a in enumerate(A):
            rec = dict(series=ds, arm=arm, action=a)
            for key, dat in q.items():
                rec.update(cirow(key, dat[:, j]))
                rec.update(
                    cirow(key + "_diff", dat[:, j] - box["dedicated"][key][:, j])
                )
                data_out[arm + "_" + key] = dat
            summary.append(rec)
            if a == "VP" and arm in ["dedicated", "median"]:
                print(
                    ds,
                    arm,
                    [
                        round(float(rec[k]), 6)
                        for k in [
                            "E",
                            "E_diff",
                            "E_diff_lo",
                            "E_diff_hi",
                            "gap",
                            "gap_diff",
                            "shared_E",
                            "shared_gap",
                        ]
                    ],
                )
    print(
        "max drift",
        ds,
        max(q["full_mismatch"] for q in tallies[3:]),
        max(q["delta_contrast_max"] for q in tallies[3:]),
        max(q["ideal_mismatch"] for q in tallies[3:]),
    )
    save(O / "matched" / ds / "paired.npz", **data_out)
    return tallies, summary


if __name__ == "__main__":
    for row in (F / "protocol/matched.lock").read_text().splitlines()[1:]:
        h, f = row.split()
        assert digest(F / f) == h
    base = []
    summ = []
    for name in ("sims2_group5", "sims2_new5", "meld_group5"):
        x, y = task(name)
        base.extend(x)
        summ.extend(y)
    tab5("matched/score_agreement", base)
    tab5("matched/response_and_gap", summ)
    print("SAVED", len(base), len(summ), flush=True)
