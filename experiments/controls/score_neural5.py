"""Evaluate the locked neural controls once per saved model. FP32 validation reload required."""

from neural5 import *


def array5(net, z, g, mode):
    cnt = len(z["y"])
    base = predict(net, g)
    D = dict(raw=base)
    audit = {}
    if mode.endswith("_text"):
        D["text"] = base
        return D, audit
    if mode in ("lora", "late"):
        t, a, v = predict(net, g, parts=True).astype(float).transpose(1, 0, 2)
        D["components"] = np.stack((t, a, v))
        D["text"] = t @ BASIS.T
        X = np.broadcast_to(a, (25, cnt, 2)).copy()
        X[1:13] = a[z["order"]]
        Y = np.broadcast_to(v, (25, cnt, 2)).copy()
        Y[13:] = v[z["order"]]
        full = (t + X + Y) @ BASIS.T
        D["full"] = full
        maximum = float(abs(base - full[0]).max())
        flips = int((pred(base) != pred(full[0])).sum())
        assert maximum < 1e-4
        audit.update(fwd_diff=maximum, labels=flips)
        for j, k in enumerate(AX):
            y = X.copy()
            w = Y.copy()
            (y if j < 2 else w)[:, :, j % 2] = 0.0
            D[k] = (t + y + w) @ BASIS.T
            cut = predict(net, g, skip=j)
            audit[k + "_logit"] = float(abs(cut - D[k][0]).max())
            audit[k + "_labels"] = int((pred(cut) != pred(D[k][0])).sum())
            assert audit[k + "_logit"] < 1e-4
            D["raw_" + k] = cut
            alt = D["full"][0] - (
                (X if j < 2 else Y)[0, :, j % 2, None] * BASIS[None, :, j % 2]
            )
            assert np.max(abs(alt - D[k][0])) < 1e-11
        # Forward check the switching model on a nonidentity held-out replacement.
        for c, s, first in [("audio", "order_a", 1), ("video", "order_v", 13)]:
            q = predict(net, g, **{s: z["order"][0]})
            audit[c + "_logit"] = float(abs(q - D["full"][first]).max())
            audit[c + "_labels"] = int((pred(q) != pred(D["full"][first])).sum())
            assert audit[c + "_logit"] < 1e-4
        return D, audit
    assert mode == "mag"
    D["text"] = predict(net, g, skip=2)
    for j, tag in enumerate(("full", "without_A", "without_V")):
        op = j - 1
        first = base if op < 0 else predict(net, g, skip=op)
        chain = [first]
        for w in range(2):
            for k, o in enumerate(z["order"]):
                if w == op:
                    if k == 0:
                        q = predict(net, g, skip=op, **{("order_a", "order_v")[w]: o})
                        assert np.array_equal(q, first)
                    chain.append(first)
                else:
                    chain.append(
                        predict(net, g, skip=op, **{("order_a", "order_v")[w]: o})
                    )
        D[tag] = np.stack(chain)
        print("branch", tag, now(), flush=True)
    return D, audit


def score(key, mode, s):
    dest = OUT / "neural" / key / mode / str(s)
    if (dest / "complete.json").exists():
        assert sha(dest / "scores.npz") == read(dest / "complete.json")["output"]
        return
    setup(s)
    gc.collect()
    torch.cuda.empty_cache()
    path = path5(key, mode, s)
    net = restore(key, mode, s)
    assert not any(p.requires_grad for p in net.parameters())
    # First read of this control's test input comes after loading its frozen, development-selected state.
    z = data5(key, "test")
    g = packed(z)
    print("evaluate", key, mode, s, now())
    start = sec()
    scores, audit = array5(net, z, g, mode)
    dt = sec() - start
    record_fields = {k: z[k] for k in ("idx", "y", "group", "movable")}
    save(dest / "scores.npz", **scores, **record_fields)
    res = quick(z["y"], scores["raw"])
    record(
        dest / "complete.json",
        dict(
            key=key,
            mode=mode,
            seed=s,
            date_utc=now(),
            n=len(z["y"]),
            locked=sha(path / "locked.json"),
            test=sha(CACHE / key / "test.npz"),
            output=sha(dest / "scores.npz"),
            audit=audit,
            seconds=dt,
            **res
        ),
    )
    print(
        "complete",
        key,
        mode,
        s,
        round(res["f1"], 3),
        round(res["acc"], 3),
        round(dt, 2),
        now(),
    )


if __name__ == "__main__":
    key = sys.argv[1]
    assert key in DATASETS
    methods = sys.argv[2:] or ["lora", "lora_text", "late", "ft_text", "mag"]
    for mm in methods:
        assert mm in NEURALS
        for s in SEEDS:
            assert (path5(key, mm, s) / "locked.json").is_file()
    for mm in methods:
        for s in SEEDS:
            score(key, mm, s)
