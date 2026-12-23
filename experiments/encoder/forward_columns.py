"""Exploratory fourth iteration. Forward differences after writing, no autodiff or optimizer."""

from isolation import *
import common
from scipy.linalg import solve


def data(ds, backend):
    tag = ds + "3_standard_test"
    z, h = data_for(ds, 3, "confirm", "standard")
    if backend != "original":
        assert (ds, backend) in (("sims2", "zhbase"), ("meld", "cased"))
        common.CK[LANG(ds)] = str(
            IN / "zhbase" if ds == "sims2" else ROOT / "revision/inputs/cased"
        )
    net, t, lang, ix = prepare(ds)
    state = parameter_sha(net)
    if backend != "original":
        z0 = readcache(ds)
        h = n.feats(net, t, lang, z0["text"], temp=0, features=True, bs=64)
        h = part(h, z["idx"])
    else:
        assert (
            state == read(D / "inputs" / f"{ds}_confirm_encoder.json")["sha256_state"]
        )
    mods = "tav" if z["a"].shape[1] else "tv"
    a = z["split"] == "train"
    b = z["split"] == "test"
    tr, te = part(z, a), part(z, b)
    ft, fe = part(h, a), part(h, b)
    if backend == "original":
        M = load(P / "address" / tag / "0/fused/coeff.npz")
    else:
        m, _ = fit_components(net, t, lang, 3, tr, ft, mods)
        M = routed_mat(m, net, tr, ft, 3, mods)
    assert parameter_sha(net) == state
    return net, t, lang, ix, tag, mods, tr, te, ft, fe, M, state


def installed_states(net, h, av, p):
    x = n.as32(h, net)
    with n.written(net, p):
        I, O, L = n.modules(net)
        u = I(x)
        u[:, p["positions"].tolist()] += n.as32(av, net) @ p["avRows"].to(x).T
        return x + O(n.F.gelu(u))


def probes(net, ix, M, x):
    """A has shape N x (C-1) x 768. Do not store training representations."""
    N, d = x.shape
    shift = torch.eye(d, device=x.device, dtype=x.dtype) * 0.125
    b = n.as32(M["B"], net)
    L = n.modules(net)[2]

    def f(u):
        return n.lm(net, L(u.reshape(-1, d)), ix).reshape(u.shape[0], d, len(ix))

    blocks = []
    for j in range(0, N, 8):
        h = x[j : j + 8, None, :]
        block = ((f(h + shift) - f(h - shift)) @ b) / 0.25
        blocks.append(block.transpose(1, 2).cpu().numpy())
    A = np.concatenate(blocks).astype("f8")
    assert np.isfinite(A).all() and A.shape == (N, 2, d)
    return A


def project(net, ix, M, mods, tr, ft):
    s = n.centerall("host", len(tr["y"]))
    z = part(tr, s)
    h = ft["pre"][s]
    av = extra(z, mods)
    p = bank(M, mods)
    back = backup(net, M["slots"])
    t = replace(p, back, rows(mods, mods[1:], 2))
    points = torch.cat([installed_states(net, h, av, q) for q in (t, p)])
    A = probes(net, ix, M, points)
    N = len(A)
    V = M["V"]
    I = np.eye(2)
    U = np.mean(A, 0).T
    H = A.reshape(-1, 768)
    G = H.T @ H / N
    K = U.T @ V
    assert np.linalg.cond(K) < 100
    lam = 1.0e-3 / np.sum(V * V)
    t0 = G.copy()
    t0.flat[::769] += lam
    d = dict(
        original=V,
        mean=V @ np.linalg.inv(K),
        ridge=solve(t0, U + lam * V, assume_a="pos"),
    )
    audit = {}
    for name, V2 in d.items():
        E = A @ V2 - I
        audit[name] = dict(
            average_response=(U.T @ V2),
            residual=float((E**2).sum() / N),
            unscaled_penalty=float(np.sum((V2 - V) ** 2) / np.sum(V**2)),
            objective=float((E**2).sum() / N + lam * np.sum((V2 - V) ** 2)),
            norm=float(np.linalg.norm(V2)),
            at_text=np.mean(E[: len(s)] ** 2, (0,)),
            at_full=np.mean(E[len(s) :] ** 2, (0,)),
        )
    assert audit["ridge"]["objective"] <= audit["original"]["objective"] + 1e-10
    sufficient = dict(
        gram=G,
        cross=U,
        ridge=np.array(lam),
        probe_idx=tr["idx"][s],
        mean_solution=d["mean"],
        regularized_solution=d["ridge"],
    )
    return (
        d,
        sufficient,
        dict(N=N, calls=2 * N * 768, condition=np.linalg.cond(K), solutions=audit),
    )


def mixed(M, mods, tr, seed_key):
    assert mods == "tav"
    draw = np.random.default_rng(seed(seed_key))
    base = {m: M[m].copy() for m in mods[1:]}
    q = [dict(), dict()]
    partition = {}
    for m, W in base.items():
        d = len(W) - 1
        bit = np.zeros(d, int)
        bit[draw.permutation(d)[: d // 2]] = 1
        center = tr[m].astype("f8").mean(0)
        assert np.max(abs(center @ W[:-1] + W[-1])) < 1e-6
        partition[m] = bit
        for j in [0, 1]:
            v = W.copy()
            v[:-1][bit != j] = 0.0
            v[-1] = -center @ v[:-1]
            q[j][m] = v
        assert np.max(abs(q[0][m] + q[1][m] - W)) < 1e-6
    fixed = bank(M, mods)
    parts = [{m: np.zeros_like(M[m]) for m in mods} for _ in mods]
    parts[0]["t"] = M["t"]
    for j, w in enumerate(q, 1):
        parts[j].update({k: v * 0.5 for k, v in w.items()})
    patches = [
        n.write(
            list(map(int, M["slots"][i * 4 : i * 4 + 4])),
            M["V"],
            M["old"],
            w,
            M["B"],
            M["G"],
            scale=4.0,
            compensate=(i == 0),
        )
        for i, w in enumerate(parts)
    ]
    p = {
        k: torch.cat([a[k] for a in patches], dim=1 if k == "W2" else 0)
        for k in patches[0]
    }
    for k in ["W1", "W2", "positions"]:
        assert torch.equal(fixed[k], p[k])
    assert torch.equal(
        fixed["avRows"][4:8] + fixed["avRows"][8:], p["avRows"][4:8] + p["avRows"][8:]
    )
    assert torch.count_nonzero(fixed["avRows"]) == torch.count_nonzero(p["avRows"])
    return p, dict(
        **partition,
        bias_a=q[0]["a"][-1] + q[0]["v"][-1],
        bias_v=q[1]["a"][-1] + q[1]["v"][-1],
    )


def faces(net, t, lang, ix, M, p, back, mods, te, fe, order):
    av = extra(te, mods)
    initial, moved = responses(net, ix, fe["pre"], te, mods, order, p)
    it = run_patch(net, ix, fe["pre"], replace(p, back, rows(mods, mods[1:], 2)), av)
    payload = {
        "full": initial,
        "text": it,
        **{"full__" + k: v for k, v in moved.items()},
    }
    with n.written(net, p):
        index, raw = direct(net, t, lang, ix, te, p, av, 8)
        err = float(abs(raw - initial[index]).max())
        assert err < 0.005
        payload.update(index=index, raw=raw)
    for c in mods[1:]:
        for j, title in enumerate("PN"):
            name = c.upper() + title
            ll, sw = responses(
                net,
                ix,
                fe["pre"],
                te,
                mods,
                order,
                replace(p, back, rows(mods, c, 2, j)),
            )
            payload[name] = ll
            for move, q in sw.items():
                payload[name + "__" + move] = q
    assert is_back(net, back)
    return payload, dict(
        max_error=err, different=int((raw.argmax(1) != initial[index].argmax(1)).sum())
    )


@torch.inference_mode()
def compute(ds, backend):
    check(("03", "03a", "04"))
    key = ds + "_" + backend
    out = D / "columns" / key
    folder = P / "columns" / key
    print("start", key, flush=True)
    if (out / "complete.json").exists():
        return
    net, t, lang, ix, tag, mods, tr, te, ft, fe, M, state = data(ds, backend)
    base = load(D / "address" / tag / "fused.npz")
    ref = load(D / "isolation" / tag / "responses_0.npz")
    assert np.array_equal(te["idx"], base["row"]) and np.array_equal(
        base["row"], ref["index"]
    )
    order = ref["order"]
    p = persist(folder, "original", bank(M, mods))
    back = persist(folder, "undo", backup(net, M["slots"]))
    save(folder / "coeff.npz", **M)
    start = time.time()
    vectors, suff, info = project(net, ix, M, mods, tr, ft)
    info.update(seconds=time.time() - start)
    save(out / "moments.npz", **suff)
    avtext = score_ref(te, fe, pick(M, mods, "t"))
    avall = score_ref(te, fe, pick(M, mods, mods))
    save(
        out / "target.npz",
        internal_base=teacher(fe, 3),
        text=avtext,
        full=avall,
        index=te["idx"],
    )
    conds = {}

    def one(name, op):
        case = persist(folder, name, op)
        payload, stats = faces(net, t, lang, ix, M, case, back, mods, te, fe, order)
        if backend == "original" and name == "original":
            for k, x in payload.items():
                if k in ("raw", "index"):
                    continue
                y = (
                    base["IT"]
                    if k == "text"
                    else ref[
                        (
                            k.replace("full", "distinct")
                            if k.startswith("full")
                            else "restore_" + k
                        )
                    ]
                )
                assert np.array_equal(x, y), (key, k)
        conds[name] = stats
        print(key, name, len(payload["full"]), stats["max_error"], flush=True)
        save(out / (name + ".npz"), **payload)

    for name, Z in vectors.items():
        op = bank(dict(M, V=Z), mods)
        for k in ["W1", "b1", "avRows", "positions"]:
            assert torch.equal(op[k], p[k])
        one(name, op)
    if mods == "tav" and backend == "original":
        for r in range(10):
            name = f"mix{r}"
            op, meta = mixed(M, mods, tr, "split/" + tag + "/" + str(r))
            save(folder / (name + ".npz"), **meta)
            one(name, op)
    assert parameter_sha(net) == state and is_back(net, back)
    dump(
        out / "complete.json",
        dict(
            task=tag,
            backend=backend,
            sha256=state,
            ntrain=len(tr["y"]),
            neval=len(te["y"]),
            probe=info,
            mods=mods,
            verbalizers=n.WORDS[lang],
            prompt=n.PROMPTS[lang][0],
            ids=ix,
            conditions=conds,
        ),
    )


if __name__ == "__main__":
    compute(*sys.argv[1:])
