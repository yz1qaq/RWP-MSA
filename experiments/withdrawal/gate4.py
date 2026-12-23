"""Post hoc residual intervention to explain the one-unit operation. Never used in the budget search."""

from lib4 import *
from decision4 import outcome
from budget4 import getpatch
import enum3 as e
import matched3 as m
import torch


def evaluate(a, arr, q, ref, g):
    h, av, bundle = arr
    I, O, L = m.n.modules(a.net)
    ids = q["positions"].tolist()
    extra = q["avRows"].to(h)
    result = {}
    active = ~ref[0]
    surviving = ref[1]["W2"][:, active].to(h)
    # A paired bank has zero output on the gate-only input. Subtract it only in this diagnostic.
    offset = surviving.double().sum(1).to(h)
    gate_only = m.n.F.gelu(8 * g[:, None]) * offset[None, :]
    if ref[0].sum() == 2:
        assert torch.count_nonzero(gate_only) == 0
    with m.n.written(a.net, q):
        v = I(h)
        outputs = [[], [], []]
        for j in range(0, len(bundle), 4):
            b = bundle[j : j + 4]
            y = v[None].expand(len(b), len(h), v.shape[-1]).clone()
            y[:, :, ids] += b @ extra.T
            r = h[None] + O(m.n.F.gelu(y))
            for target, f in zip(outputs, [0.0, 0.5, 1.0]):
                x = r if f == 0.0 else r - gate_only[None] * f
                target.append(m.n.lm(a.net, L(x), a.ix))
    for lists, f in zip(outputs, [0, 50, 100]):
        result[f] = torch.cat(lists).cpu().numpy()
    return result, torch.linalg.vector_norm(gate_only, dim=1).cpu().numpy()


def collect(s, post, ex, u, by, ok, w):
    z = outcome(s[0], post[0], ex, u)
    decision = 100 * average(z["mismatch"], w, by)
    rho = average(np.abs(z["centered"]).mean(1), w, by)
    before = dresp(s)
    after = dresp(post)
    er = after - before
    j = AX.index(u)
    er[:, :, j] = after[:, :, j]
    N = w.shape[1]
    grouped = grouptotal(
        by[ok],
        np.stack([(x[:, ok] ** 2).mean(0) for x in (before, er)], -1).reshape(
            int(ok.sum()), -1
        ),
        N,
    )

    def rates(a):
        d = a.reshape(-1, 4, 2)
        f = 100 * np.sqrt(d[:, :, 1] / d[:, :, 0])
        return f.max(-1), f[:, j]

    E, R = rates(np.vstack((grouped.sum(0), w @ grouped)))
    return np.column_stack(
        [
            E,
            R,
            np.r_[100 * z["mismatch"].mean(), decision],
            np.r_[np.abs(z["centered"]).mean(), rho],
        ]
    )


def summarize(mat):
    return {
        k: v
        for j, key in enumerate(["E", "target", "decision", "mae"])
        for k, v in bounds(key, mat[0, j], mat[1:, j]).items()
    }


def inspect_balance(key):
    choices = csvread(key + "/budget")
    tableout = []
    for name in ["compact_ridge", "dedicated_ridge"] + [
        "own" + str(i) for i in range(10)
    ]:
        p = getpatch(key, name)
        c = p["W2"].numpy().T.astype(float)
        assert np.all(c[0::2] == -c[1::2])
        assert np.linalg.matrix_rank(c) == 2
        root = out4 / "budget" / key / name
        z = load(root / "sums.npz")
        mask = z["restore"]
        balances = np.linalg.norm(mask.astype(float) @ c, axis=1) < 1e-7
        assert np.all(mask[balances].sum(-1) % 2 == 0)
        v = load(root / "decisions.npz")
        for r in choices:
            if r["layout"] != name or r["limit"] not in ("exact2", "1", "2", "4"):
                continue
            pos = int(r["chosen"])
            j = AX.index(r["action"])
            valid = (
                mask.sum(1) == 2
                if r["limit"] == "exact2"
                else mask.sum(1) <= int(r["limit"])
            )
            ok = np.where(valid & balances)[0]
            win = ok[np.argmin(v["candidate_E"][ok, j])] if len(ok) else None
            tableout.append(
                dict(
                    model=key,
                    layout=name,
                    action=r["action"],
                    limit=r["limit"],
                    choices=int(valid.sum()),
                    balanced_choices=len(ok),
                    best_balanced=int(balances[pos]),
                    E=r["E"],
                    decision=r["decision"],
                    balanced_E=(v["candidate_E"][win, j] if win is not None else ""),
                    balanced_mismatch=(
                        v["candidate_mismatch"][win, j] if win is not None else ""
                    ),
                )
            )
    csv4(key + "/balance", tableout)


@torch.inference_mode()
def run(key):
    a = m.inputs(key)
    arr = e.make_data(a)
    old = load(ofile(key, "meta"))
    ex = load(ofile(key, "external"))
    by, w = boot4(old["group"], "budget/" + key)
    path = out4 / "budget" / key / "dedicated_ridge"
    X = load(path / "sums.npz")
    msk = X["restore"]
    z = np.load(path / "scores.npy", mmap_mode="r")
    patch = getpatch(key, "dedicated_ridge")
    g = m.n.as32(old["gate"], a.net).reshape(-1)
    assert len(g) == len(a.ok)
    G = a.M["G"]
    gate_check = m.n.as32(a.fe["pre"], a.net) @ m.n.as32(G[:-1], a.net) + float(G[-1])
    assert (gate_check - g).abs().max().item() < 1e-4
    cols = patch["W2"].T
    assert torch.equal(cols[0::2], -cols[1::2])
    backup = m.pe.backup(a.net, patch["positions"])
    rows = []
    pairs = []
    details = []
    raw = {}
    for j, u in enumerate(AX):
        data = {}
        for who, loc in [
            ("plus", [4 + 2 * j]),
            ("minus", [5 + 2 * j]),
            ("both", [4 + 2 * j, 5 + 2 * j]),
        ]:
            mask = np.isin(np.arange(12), loc)
            pos = np.flatnonzero(np.all(msk == mask, axis=1)).item()
            q = m.ad.replace(patch, backup, loc)
            result, norms = evaluate(a, arr, q, (mask, patch), g)
            assert np.array_equal(result[0], z[pos]), (
                key,
                u,
                who,
                abs(result[0] - z[pos]).max(),
            )
            if who == "both":
                assert np.array_equal(result[0], result[100]) and norms.max() == 0
            for percent, x in result.items():
                if who == "both" and percent != 0:
                    continue
                mat = collect(
                    X["full"].astype(float) / 4, x.astype(float) / 4, ex, u, by, a.ok, w
                )
                rows.append(
                    dict(
                        model=key,
                        action=u,
                        restored=who,
                        subtract_pct=percent,
                        gate_rms=float(np.sqrt(np.mean(norms**2))),
                        n=len(g),
                        movable=int(a.ok.sum()),
                        **summarize(mat),
                    )
                )
                data[who, percent] = mat
                stem = u + "_" + who + "_" + str(percent)
                raw[stem + "_scores"] = x
                raw[stem + "_statistics"] = mat
                print(key, u, who, percent, mat[0].round(3), flush=True)
        avg = {p: 0.5 * (data["plus", p] + data["minus", p]) for p in [0, 50, 100]}
        for p, mat in avg.items():
            rows.append(
                dict(
                    model=key,
                    action=u,
                    restored="sign_average",
                    subtract_pct=p,
                    n=len(g),
                    movable=int(a.ok.sum()),
                    **summarize(mat),
                )
            )
        for op, val in [
            ("uncorrected_minus_corrected", avg[0] - avg[100]),
            ("corrected_minus_whole_pair", avg[100] - data["both", 0]),
        ]:
            pairs.append(dict(model=key, action=u, comparison=op, **summarize(val)))
    save(out4 / "gate" / f"{key}.npz", gate=old["gate"], **raw)
    csv4(key + "/gate", rows)
    csv4(key + "/gate_differences", pairs)
    inspect_balance(key)
    assert a.state == m.parameter_sha(a.net)
    print("complete", key)


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        run(ds)
