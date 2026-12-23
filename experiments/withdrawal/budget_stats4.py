"""Paired source bootstrap of finite candidate minima, with selection repeated inside each draw."""

from lib4 import *

CONDITIONS = ["exact2", "1", "2", "4", "0to1", "0to2", "0to4"]
MEASURES = ["E", "decision", "units"]


def blocks(choices):
    size = choices.sum(1)
    order = np.argsort(size, kind="stable")
    for key in CONDITIONS:
        if key == "exact2":
            ii = np.flatnonzero(size == 2)
        else:
            ii = order[size[order] <= int(key[-1])]
        yield key, ii


def scores(s, d):
    # d is B x 4, s is B x C x 4 x 2, columns after and (after-before)
    x = 100 * np.sqrt(np.maximum(s, 0) / d[:, None, :, None])
    return np.stack(
        [
            np.max(np.where(np.arange(4) == j, x[..., 0], x[..., 1]), -1)
            for j in range(4)
        ],
        -1,
    )


def summarize(key, name, meta, ex, by, w):
    root = out4 / "budget" / key / name
    record = read(root / "verified.json")
    z = load(root / "sums.npz")
    assert np.array_equal(z["idx"], meta["idx"])
    assert np.array_equal(z["groups"], np.unique(meta["group"][meta["movable"]]))
    candidates = np.load(root / "scores.npy", mmap_mode="r")
    assert candidates.shape == (record["n"], 25, len(by), 3)
    p = z["full"][0].astype(float) / 4
    ideal = np.stack([pred(oracle(p, ex, u)) for u in AX], 1)
    act = pred(candidates[:, 0, :, :]).T
    bad = act[:, :, None] != ideal[:, None, :]
    ng = w.shape[1]
    labels = grouptotal(by, bad)
    counts = np.bincount(by, minlength=ng)
    noop = grouptotal(by, pred(p)[:, None] != ideal)
    G = np.searchsorted(np.unique(meta["group"]), z["groups"])
    chosen = z["restore"]
    sizes = chosen.sum(-1)
    den = z["den"]
    vals = z["sums"].transpose(1, 0, 2, 3).reshape(len(G), -1)
    lab = labels.reshape(ng, -1)
    n = len(sizes)
    assert sum(counts) == len(by) and sum(z["counts"]) == meta["movable"].sum()
    memo = {k: np.empty((len(w) + 1, 4, 4)) for k in CONDITIONS}
    point = None
    # Draw zero uses each source exactly once.
    weights = np.vstack([np.ones(ng), w])
    for i in range(0, len(weights), 128):
        B = weights[i : i + 128]
        b = B[:, G]
        d = b @ den
        D = (B @ counts)[:, None]
        assert np.all(d > 0)
        values = scores((b @ vals).reshape(len(B), n, 4, 2), d)
        mm = (B @ lab).reshape(len(B), n, 4) * 100 / D[:, None, :]
        no = (B @ noop) * 100 / D
        if i == 0:
            point = (values[0].copy(), mm[0].copy(), no[0].copy())
        for k, ii in blocks(chosen):
            u = ii[np.argmin(values[:, ii, :], axis=1)]
            x = np.arange(len(B))[:, None]
            y = np.arange(4)
            err, miss, cost = values[x, u, y], mm[x, u, y], sizes[u]
            if k.startswith("0to"):
                omit = err >= 100.0
                err = np.where(omit, 100.0, err)
                miss = np.where(omit, no, miss)
                cost = np.where(omit, 0, cost)
                u = np.where(omit, -1, u)
            memo[k][i : i + len(B)] = np.stack([err, miss, cost, u], -1)
    e, m, o = point
    assert np.allclose(np.rollaxis(m, 1), 100 * bad.mean(0).T)
    # Check every exact-2 target against R3.
    for j, ax in enumerate(AX):
        assert abs(memo["exact2"][0, j, 0] - record["exact_two"][ax]["r3"]) < 0.01
        for k in ("", "0to"):
            q = np.column_stack([memo[k + x][:, j, 0] for x in ["1", "2", "4"]])
            assert np.max(np.diff(q, axis=1)) < 1e-9
        assert np.all(memo["2"][:, j, 0] <= memo["exact2"][:, j, 0] + 1e-10)
        assert np.all(memo["0to4"][:, j, 0] <= 100 + 1e-9)
    assert np.allclose(e, np.maximum(e, 0))
    save(
        root / "decisions.npz",
        actual=act.astype("i1"),
        ideal=ideal.astype("i1"),
        decision_by_source=labels,
        source_counts=counts,
        no_action=o,
        model_pred=pred(p),
        num_units=sizes,
        candidate_E=e,
        candidate_mismatch=m,
    )
    save(root / "bootstrap.npz", **memo)
    rows = []
    for i in range(n):
        row = dict(
            model=key,
            layout=name,
            candidate=i,
            n_units=int(sizes[i]),
            unit_ids="+".join(str(int(k) + 1) for k in z["slots"][chosen[i]]),
        )
        for j, u in enumerate(AX):
            row.update(
                {
                    u + "_E": e[i, j],
                    u + "_different": int(bad[:, i, j].sum()),
                    u + "_pct": m[i, j],
                }
            )
        rows.append(row)
    csv4(key + "/candidates/" + name, rows)
    return memo, z


def simple(s):
    fields = {}
    for k, name in enumerate(MEASURES):
        fields.update(bounds(name, s[0, k], s[1:, k]))
    return fields


def analyze(key):
    meta = load(ofile(key, "meta"))
    ex = load(ofile(key, "external"))
    by, w = boot4(meta["group"], "budget/" + key)
    save(
        out4 / "budget" / key / "sources.npz",
        source=np.unique(meta["group"]),
        draws=w.astype("i2"),
    )
    rec = {}
    rows = []
    compare = []
    layouts = ["compact_ridge", "dedicated_ridge"] + ["own" + str(j) for j in range(10)]
    for name in layouts:
        memo, z = summarize(key, name, meta, ex, by, w)
        rec[name] = memo
        for cond, pop in blocks(z["restore"]):
            for j, ax in enumerate(AX):
                s = memo[cond][:, j]
                choice = int(s[0, 3])
                active = (
                    z["restore"][choice]
                    if choice >= 0
                    else np.zeros(len(z["slots"]), bool)
                )
                row = dict(
                    model=key,
                    layout=name,
                    action=ax,
                    limit=cond,
                    options=len(pop) + int(cond.startswith("0to")),
                    n=len(by),
                    movable=int(meta["movable"].sum()),
                    chosen=choice,
                    unit_ids="+".join(str(int(i) + 1) for i in z["slots"][active]),
                    selection_rate=np.mean(s[1:, 3] == choice),
                    **simple(s)
                )
                rows.append(row)
        print("inference", key, name, time.asctime(), flush=True)
    for k in CONDITIONS:
        data = np.stack([rec[name][k] for name in layouts[2:]])
        x = np.median(data[:, :, :, :3], axis=0)
        rec.setdefault("mixed_median", {})[k] = x
        for j, ax in enumerate(AX):
            rows.append(
                dict(
                    model=key,
                    layout="mixed_median",
                    action=ax,
                    limit=k,
                    n=len(by),
                    movable=int(meta["movable"].sum()),
                    **simple(x[:, j, :]),
                    low_layout=data[:, 0, j, 0].min(),
                    high_layout=data[:, 0, j, 0].max()
                )
            )
            for a, b in [
                ("compact_ridge", "dedicated_ridge"),
                ("mixed_median", "dedicated_ridge"),
            ]:
                gap = rec[a][k][:, j, :3] - rec[b][k][:, j, :3]
                compare.append(
                    dict(model=key, action=ax, limit=k, left=a, right=b, **simple(gap))
                )
    for a, b in [("1", "2"), ("2", "4"), ("exact2", "4")]:
        for j, ax in enumerate(AX):
            for layout in ["compact_ridge", "dedicated_ridge", "mixed_median"]:
                gap = rec[layout][a][:, j, :3] - rec[layout][b][:, j, :3]
                compare.append(
                    dict(
                        model=key,
                        action=ax,
                        limit=layout,
                        left=a,
                        right=b,
                        **simple(gap)
                    )
                )
    csv4(key + "/budget", rows)
    csv4(key + "/budget_changes", compare)
    print("finished", key, len(rows), len(compare), flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        analyze(key)
