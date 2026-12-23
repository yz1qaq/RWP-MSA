"""Direct-pair sign and neutrality effects under the same permutations as R2.
Carry out fresh forward passes. Do not permute a precomputed attribution score."""

from matched3 import *


@torch.inference_mode()
def execute(key, state="dedicated_ridge"):
    a = inputs(key)
    assert "humanV" in a.te and "humanA" in a.te
    orders = a.shuffle
    N = len(a.ok)
    assert orders.shape == (499, N)
    data = load(ofile(key, state))
    meta = load(ofile(key, "meta"))
    assert np.array_equal(orders, meta["shuffle"])
    assert np.all(meta["block"][orders] == meta["block"][None])
    start = sec()
    for m in ("V", "A"):
        path = D3 / key / (state + "_perm_" + m + ".npz")
        if path.exists():
            continue
        av = pe.extra(a.te, "tav")
        col = (
            slice(a.te["a"].shape[1], None)
            if m == "V"
            else slice(None, a.te["a"].shape[1])
        )
        other = "A" if m == "V" else "V"
        saved = {}
        for k in ("full", m + "P", m + "N", m):
            op = load_file(str(P3 / key / state / (k + ".safetensors")))
            y = np.empty((len(orders), N, 2), float)
            with n.written(a.net, op):
                baseline = pe.read_fast(a.net, a.ix, a.fe["pre"], op, av)
                assert np.array_equal(
                    baseline, data[k] if data[k].ndim == 2 else data[k][0]
                )
                q = av.copy()
                for j, order in enumerate(orders):
                    q[:, col] = av[order, col]
                    y[j] = (
                        pe.read_fast(a.net, a.ix, a.fe["pre"], op, q).astype("f8")
                        @ BASIS
                        / 4
                    )
            saved[k] = y
        aligned = np.stack(
            [(saved["full"] - saved[m + x])[:, :, i] for i, x in enumerate("PN")],
            axis=-1,
        )
        shap = 0.5 * (
            saved["full"]
            + saved[m]
            - (data[other].astype(float) + data["text"].astype(float)) @ BASIS / 4
        )
        assert np.isfinite(aligned).all()
        save(path, order=orders, direct=aligned, shapley=shap, **saved)
        print(key, state, m, round(sec() - start, 2), flush=True)
    assert parameter_sha(a.net) == a.state


if __name__ == "__main__":
    execute(*sys.argv[1:])
