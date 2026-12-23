"""Within-source permutations on the physical banks. No gradients. Reads held-out features only after lock."""

from addresses import *


def rearrange(ds, z, tag, fold):
    N = len(z["idx"])
    g = z["block"]
    draw = np.random.default_rng(seed("reassign/" + tag + "/" + str(fold)))
    buckets = factor(z["proxy"]) if ds == "mvsam" else g
    units = [np.flatnonzero(buckets == i) for i in np.unique(buckets)]
    allowed = np.zeros(N, bool)
    J = np.tile(np.arange(N, dtype="i4"), (598, 1))
    for b in units:
        if len(b) < 2:
            continue
        allowed[b] = True
        J[:499, b] = draw.permuted(np.tile(b, (499, 1)), axis=1)
        for r in range(499, 598):
            for attempt in range(500):
                order = draw.permutation(b)
                other = np.roll(order, int(draw.integers(1, len(b))))
                if ds != "mvsam" or np.all(g[order] != g[other]):
                    break
            else:
                # Historical MVSA-Multiple fallback. Shuffle whole duplicate groups,
                # then rotate past the largest one to prevent within-group matches.
                assert ds == "mvsam"
                groups, inv, counts = np.unique(
                    g[b], return_inverse=True, return_counts=True
                )
                largest = int(max(counts))
                assert 2 * largest <= len(b)
                ranks = draw.permutation(len(groups))[inv.reshape(-1)]
                u = draw.permutation(len(b))
                order = b[u[np.argsort(ranks[u], kind="stable")]]
                other = np.roll(
                    order, int(draw.integers(largest, len(b) - largest + 1))
                )
                assert np.all(g[order] != g[other])
            J[r, order] = other
    assert np.all(buckets[J] == buckets)
    assert (np.sort(J, 1) == np.arange(N)[None, :]).all()
    assert ((J[499:] != np.arange(N)[None, :]) == allowed[None, :]).all()
    if ds == "mvsam":
        assert (g[J[499:, allowed]] != g[allowed][None, :]).all()
    return J, allowed


def bank_replay(net, ix, h, av, p, order, indices, modes, ref):
    """Reuse the frozen final attention result and linear terms. Apply exact GELU, FFN, LayerNorm, tied head."""
    I, O, L = n.modules(net)
    slots = p["positions"].tolist()
    inputs = n.as32(h, net)
    w = p["avRows"].to(inputs)
    side = n.as32(av, net) @ w.T
    old = n.as32(h, net)
    N = len(h)
    max_rows = 4096
    with n.written(net, p):
        fixed = I(inputs)

        def logits(idx, origin, move):
            x = fixed[origin].clone()
            extra = side[origin].clone()
            extra[:, move] = side[idx][:, move]
            x[:, slots] += extra
            return n.lm(net, L(old[origin] + O(n.F.gelu(x))), ix).cpu().numpy()

        output = {}
        errors = {}
        av0 = av.copy()
        for mode in modes:
            move = indices[mode]
            z = np.empty((len(order), N, len(ix)), dtype="f4")
            flat = z.reshape(-1, len(ix))
            source = order.reshape(-1)
            for j in range(0, len(source), max_rows):
                i = source[j : j + max_rows]
                ix0 = torch.as_tensor(i.astype("i8"), device=inputs.device)
                origin = torch.arange(j, j + len(i), device=inputs.device) % N
                flat[j : j + len(i)] = logits(ix0, origin, move)
            output[mode] = z
            err = []
            for row in (-1, 0, 498, 499, 597):
                donors = np.arange(N) if row == -1 else order[row]
                stream = av0.copy()
                for c, (a, b) in indices["bounds"].items():
                    if c in mode:
                        stream[:, a:b] = av0[donors, a:b]
                real = read_fast(net, ix, h, p, stream)
                expected = ref if row == -1 else z[row]
                e = float(np.max(abs(real - expected)))
                err.append([row, e, int((real.argmax(1) != expected.argmax(1)).sum())])
                assert e < 0.001, err
            errors[mode] = err
    return output, errors


@torch.inference_mode()
def reassign(ds, k, policy, mode):
    modecheck(mode)
    check(("02d",))
    tag = ident(ds, k, policy, mode)
    target = D / "mismatch" / tag
    if (target / "complete.json").exists():
        print("already completed", tag)
        return
    z, h = data_for(ds, k, mode, policy)
    net, t, lang, _ = prepare(ds)
    ix = task_ids(t, lang, k)
    state = parameter_sha(net)
    mods = "tav" if z["a"].shape[1] else "tv"
    ref = load(D / "address" / tag / "fused.npz")
    notes = []
    masks = []
    base = 0
    for f, a, b in split_indices(ds, z, policy, mode):
        te, fe = part(z, b), part(h, b)
        J, eligible = rearrange(ds, te, tag, f)
        m = ref["fold"] == f
        assert np.array_equal(ref["row"][m], te["idx"])
        parts = {}
        diag = {}
        av = extra(te, mods)
        N = len(av)
        bounds = {"v": (te["a"].shape[1], av.shape[1])}
        if "a" in mods:
            bounds["a"] = (0, te["a"].shape[1])
        keys = ["av", "a", "v"] if "a" in mods else ["v"]
        subsets = ["av", "a", "v"] if ("humanA" in te and "a" in mods) else [mods[1:]]
        print("start", tag, f, N, len(keys), int(eligible.sum()), flush=True)
        for active in subsets:
            folder = P / "address" / tag / str(f) / "fused"
            p = load_file(
                str(
                    folder
                    / (
                        "all.safetensors"
                        if active == mods[1:]
                        else "keep_" + active.upper() + ".safetensors"
                    )
                )
            )
            variants = keys if active == mods[1:] else [active]
            columns = {s: rows(mods, s, k - 1) for s in variants}
            columns["bounds"] = bounds
            values, errs = bank_replay(
                net,
                ix,
                fe["pre"],
                av,
                p,
                J,
                columns,
                variants,
                ref["I" + active.upper()][m],
            )
            diag[active] = errs
            for mname, v in values.items():
                parts[active + "_" + mname] = v
        assert parameter_sha(net) == state
        notes.append(
            dict(
                fold=f,
                n=N,
                movable=int(eligible.sum()),
                seed=seed("reassign/" + tag + "/" + str(f)),
                check=diag,
            )
        )
        save(target / ("draws_" + str(f) + ".npz"), **parts)
        masks.append((J + base, eligible))
        base += N
    save(
        target / "orders.npz",
        order=np.concatenate([q for q, r in masks], axis=1).astype("i2"),
        movable=np.concatenate([r for q, r in masks]),
    )
    dump(
        target / "complete.json",
        dict(reassignments=499, forced=99, folds=notes, base_sha256=state),
    )
    print("checked", tag, flush=True)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        d, p = job.split(":")
        reassign(d[:-1], int(d[-1]), p, sys.argv[1])
