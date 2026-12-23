"""A change in sensitivity requires both a weight intervention and a feature intervention."""

from reassign_r2 import *


def scenarios(shared, distinct, mods, k, out):
    path = shared / ("write_" + mods[1:].upper())
    base = load_file(str(path) + ".safetensors")
    su = load_file(str(shared / "undo.safetensors"))
    bank = load_file(str(distinct / "all.safetensors"))
    bu = load_file(str(distinct / "undo.safetensors"))
    yield "shared", base
    yield "distinct", bank
    for j in range(k - 1):
        axis = "PN"[j]
        pair = [2 * j, 2 * j + 1]
        q = replace(base, su, pair)
        yield "both_" + axis, persist(out, "both_" + axis, q)
        for c in mods[1:]:
            which = rows(mods, c, k - 1, j)
            assert len(which) == 2
            code = c.upper() + axis
            yield "restore_" + code, persist(
                out, "restore_" + code, replace(bank, bu, which)
            )
            # Reuse the algebraically deleted bias and projections from the single-channel build.
            remaining = mods[1:].replace(c, "").upper() or "T"
            kept = load_file(str(shared / ("write_" + remaining + ".safetensors")))
            w = {q: v.clone() for q, v in base.items()}
            assert torch.equal(w["W1"], kept["W1"]) and torch.equal(w["W2"], kept["W2"])
            for q in ["b1", "avRows"]:
                w[q][pair] = kept[q][pair]
            yield "project_" + code, persist(out, "project_" + code, w)


def responses(net, ix, h, te, mods, change, p):
    av = extra(te, mods)
    moved = {}
    boundary = te["a"].shape[1]
    with n.written(net, p):
        base = read_fast(net, ix, h, p, av)
        for c in mods[1:]:
            col = slice(0, boundary) if c == "a" else slice(boundary, None)
            alt = av.copy()
            ys = []
            for order in change:
                alt[:, col] = av[order, col]
                ys.append(read_fast(net, ix, h, p, alt))
            moved[c.upper()] = np.stack(ys)
    return base, moved


@torch.inference_mode()
def run_isolation(ds, k, policy, mode):
    modecheck(mode)
    check(("02e",))
    tag = ident(ds, k, policy, mode)
    target = D / "isolation" / tag
    if (target / "complete.json").exists():
        print(tag, "already done")
        return
    z, h = data_for(ds, k, mode, policy)
    net, t, lang, _ = prepare(ds)
    ix = task_ids(t, lang, k)
    state = parameter_sha(net)
    mods = "tav" if z["a"].shape[1] else "tv"
    ref0 = load(D / "fixed" / (tag + ".npz"))
    ref = load(D / "address" / tag / "fused.npz")
    notes = []
    for f, a, b in split_indices(ds, z, policy, mode):
        te, fe = part(z, b), part(h, b)
        j, can = rearrange(ds, te, tag, f)
        change = j[499:511].copy()
        m = ref["fold"] == f
        assert np.array_equal(ref["row"][m], te["idx"]) and np.array_equal(
            ref0["row"][m], te["idx"]
        )
        shared = P / "fixed" / tag / str(f)
        distinct = P / "address" / tag / str(f) / "fused"
        out = P / "isolation" / tag / str(f)
        d = dict(
            order=change,
            movable=can,
            index=te["idx"],
            group=te["group"],
            eligible=te["proxy"],
        )
        meta = {}
        for name, p in scenarios(shared, distinct, mods, k, out):
            base, ys = responses(net, ix, fe["pre"], te, mods, change, p)
            if name in ("shared", "distinct"):
                expected = (ref0 if name == "shared" else ref)["I" + mods[1:].upper()][
                    m
                ]
                assert np.array_equal(expected, base)
            if name.startswith("restore"):
                c = name[-2].lower()
                axis = "PN".index(name[-1])
                assert np.array_equal(ref["restore_" + c + str(axis)][m], base)
            d[name] = base
            for c, w in ys.items():
                d[name + "__" + c] = w
            meta[name] = p["positions"].tolist()
        assert parameter_sha(net) == state
        notes.append(dict(fold=f, n=len(b), movable=int(can.sum()), slots=meta))
        save(target / ("responses_" + str(f) + ".npz"), **d)
        print(tag, f, len(b), len(meta), "conditions", flush=True)
    dump(target / "complete.json", dict(sha256_state=state, folds=notes))


if __name__ == "__main__":
    for job in sys.argv[2:]:
        d, p = job.split(":")
        run_isolation(d[:-1], int(d[-1]), p, sys.argv[1])
