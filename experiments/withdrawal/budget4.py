"""Exhaustive physical interventions. Exactly two is checked before expanding each search.
Use R3's actual last FFN, intact decoder, batching and FP32. Every scored candidate is archived.
"""

from lib4 import *
import enum3 as e
import matched3 as m
from itertools import combinations
import torch


def sq4(x, ref, by, ok):
    q = dresp(x)[:, ok]
    v = q - ref
    return grouptotal(by, np.stack(((q * q).mean(0), (v * v).mean(0)), -1))


def errors(s, d):
    # s ...choices,4,2; d ...4
    assert np.min(d) > 0
    U = 100 * np.sqrt(np.maximum(0, s) / d[..., None, :, None])
    return np.stack(
        [
            np.max(np.where(np.arange(4) == i, U[..., 0], U[..., 1]), -1)
            for i in range(4)
        ],
        -1,
    )


def getpatch(key, name):
    fname = (
        P3
        / key
        / (
            "mixed/" + name + ".safetensors"
            if name.startswith("own")
            else name + "/full.safetensors"
        )
    )
    return m.load_file(str(fname))


def one(a, arr, name):
    key = a.key
    root = out4 / "budget" / key / name
    if (root / "verified.json").exists():
        record = read(root / "verified.json")
        assert (
            sha(root / "scores.npy") == record["scores_sha256"]
            and sha(root / "sums.npz") == record["sums_sha256"]
        )
        print("reused", key, name, flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    p = getpatch(key, name)
    slots = p["positions"].numpy()
    L = len(slots)
    old = m.pe.backup(a.net, p["positions"])
    x = e.score(a, arr, p)
    assert x.shape == (25, len(a.ok), 3) and np.isfinite(x).all()
    if name.startswith("own"):
        raw = D3 / key / "enumeration" / (name + "_raw.npz")
        with np.load(raw) as src:
            assert np.array_equal(src["index"], a.te["idx"])
            assert np.max(abs(src["full"] - x)) < 1e-3
    else:
        aligned = load(ofile(key, name))["full"]
        assert abs(x - aligned).max() < 0.001
    options = [c for size in (2, 1, 3, 4) for c in combinations(range(L), size)]
    n = len(options)
    npair = L * (L - 1) // 2
    assert n == (15 if L == 4 else 793)
    restored = np.zeros((n, L), bool)
    for i, c in enumerate(options):
        restored[i, list(c)] = True
    by = factor(a.te["group"][a.ok])
    F = dresp(x)[:, a.ok]
    den = grouptotal(by, (F**2).mean(0))
    counts = grouptotal(by, np.ones(len(by)))
    sums = np.empty((n, len(counts), 4, 2))
    N = len(a.ok)
    sz = n * x.nbytes
    limit_space(sz)
    path = root / "scores.npy"
    work = root / "scores.partial.npy"
    if path.exists():
        raise RuntimeError("Unverified archive present " + str(path))
    archive = np.lib.format.open_memmap(
        work, mode="w+", dtype="f4", shape=(n,) + x.shape
    )
    from time import monotonic

    t = monotonic()
    qps = []
    replay = {}
    checks = []
    ref3 = [v for v in readtab(key + "/search") if v["layout"] == name]
    assert len(ref3) == 4
    index3 = [v for v in readtab(key + "/choices") if v["layout"] == name]
    target3 = {(r["action"], r["units"]): float(r["E"]) for r in index3}
    assert len(target3) == npair * 4
    for i, c in enumerate(options):
        q = m.ad.replace(p, old, list(c))
        vals = e.score(a, arr, q)
        assert np.isfinite(vals).all() and m.pe.is_back(a.net, old)
        archive[i] = vals
        sums[i] = sq4(vals, F, by, a.ok)
        if i in (0, npair, npair + L, n - 1):
            with m.n.written(a.net, q):
                sel, observed = m.pe.direct(
                    a.net, a.t, a.lang, a.ix, a.te, q, arr[1], count=7
                )
            gap = float(abs(observed - vals[0, sel]).max())
            assert gap < 0.005
            checks.append(
                dict(
                    candidate=i,
                    n_units=len(c),
                    items=int(len(sel)),
                    max_logit_difference=gap,
                    label_changes=int((pred(observed) != pred(vals[0, sel])).sum()),
                )
            )
        if i + 1 == npair:
            res = errors(sums[:npair].sum(1), den.sum(0))
            md = 0.0
            for h, ax in enumerate(AX):
                saved = next(v for v in ref3 if v["action"] == ax)
                for j, pair in enumerate(options[:npair]):
                    unit = "+".join(str(int(slots[k]) + 1) for k in pair)
                    md = max(md, abs(res[j, h] - target3[ax, unit]))
                replay[ax] = dict(
                    r3=float(saved["best"]), r4=res[:, h].min(), r3_units=saved["units"]
                )
            assert md < 0.01, (key, name, md)
            print(
                key,
                name,
                "all R3 two-unit cells",
                npair * 4,
                "max error",
                md,
                "elapsed",
                round(monotonic() - t, 2),
                flush=True,
            )
        if (i + 1) % 200 == 0:
            print(key, name, i + 1, n, "elapsed", round(monotonic() - t, 2), flush=True)
    archive.flush()
    del archive
    work.rename(path)
    save(
        root / "sums.npz",
        groups=np.unique(a.te["group"][a.ok]),
        slots=slots,
        restore=restored,
        full=x,
        counts=counts,
        sums=sums,
        den=den,
        idx=a.te["idx"],
    )
    rec = dict(
        model=key,
        layout=name,
        n=n,
        raw_shape=[n, *x.shape],
        seconds=monotonic() - t,
        matched_r3=npair * 4,
        maximum_two_unit_E_difference=md,
        exact_two=replay,
        checks=checks,
        scores_sha256=sha(path),
        sums_sha256=sha(root / "sums.npz"),
    )
    dump(root / "verified.json", rec)
    print(key, name, "verified", n, round(monotonic() - t, 1), "sec", flush=True)


@torch.inference_mode()
def run(key, selected):
    a = m.inputs(key)
    z = load(ofile(key, "meta"))
    assert np.array_equal(a.ok, z["movable"]) and np.array_equal(a.order, z["order"])
    assert np.array_equal(a.te["idx"], z["idx"])
    assert np.array_equal(a.te["group"], z["group"])
    assert np.array_equal(a.M["V"], load(P3 / key / "rule.npz")["V"])
    assert not torch.is_grad_enabled()
    arr = e.make_data(a)
    todo = selected or ["compact_ridge", "dedicated_ridge"] + [
        "own" + str(i) for i in range(10)
    ]
    print(time.asctime(), "budget4", key, m.hardware(), len(todo), flush=True)
    for name in todo:
        one(a, arr, name)
        assert a.state == m.parameter_sha(a.net)
    print(time.asctime(), "budget completed", key, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
