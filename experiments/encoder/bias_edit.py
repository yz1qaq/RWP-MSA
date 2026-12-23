"""Two-bias changes from out-of-fold neutral deficits. Keep all controls."""

from addresses import *


def oof(tr, ft, mods):
    y = tr["y"]
    pred = np.zeros((len(y), 3))
    text = np.zeros_like(pred)
    fids = np.full(len(y), -1)
    groups = tr["group"]
    for f, (a, b) in enumerate(GroupKFold(5).split(y, groups=groups)):
        assert not set(groups[a]) & set(groups[b]) and (fids[b] == -1).all()
        fids[b] = f
        Y = np.eye(3)[y[a]]
        for c in mods:
            X = covariate(tr, ft, c)
            W = n.matfit(X[a], Y, 1.0, c != "t")
            if c != "t":
                W[-1] -= Y.mean(0)
            v = n.ev(X[b], W)
            if c == "t":
                text[b] = v
            pred[b] += v * (1 if c == "t" else 0.5)
    assert (fids >= 0).all()
    return dict(y=y, fold=fids, group=groups, index=tr["idx"], external=pred, text=text)


def qshift(z, y):
    gap = np.sort(np.maximum(z[:, 0], z[:, 2]) - z[:, 1])
    m = int(np.sum(y == 1))
    assert 0 < m < len(y)
    return 0.5 * (gap[m - 1] + gap[m])


def insert_two(p, axis, delta):
    v = {k: q.clone() for k, q in p.items()}
    start = 2 * axis
    v["b1"][start : start + 2] += torch.tensor([delta, -delta], dtype=v["b1"].dtype)
    match = sum(int((v[k] != p[k]).sum()) for k in p)
    assert match == 2, (delta, match)
    return v


@torch.inference_mode()
def evaluate(ds, policy, mode):
    modecheck(mode)
    check(("02c",))
    tag = ident(ds, 3, policy, mode)
    target = D / "bias" / tag
    if (target / "complete.json").exists():
        print(tag, "already done")
        return
    z, h = data_for(ds, 3, mode, policy)
    net, t, lang, _ = prepare(ds)
    ix = task_ids(t, lang, 3)
    state = parameter_sha(net)
    mods = "tav" if z["a"].shape[1] else "tv"
    source = load(D / "address" / tag / "fused.npz")
    logs = []
    scores = []
    raw = {}
    for f, a, b in split_indices(ds, z, policy, mode):
        tr, te = part(z, a), part(z, b)
        ft, fe = part(h, a), part(h, b)
        assert np.all(tr["proxy"])
        folder = P / "address" / tag / str(f) / "fused"
        new = P / "bias" / tag / str(f)
        old = load_file(str(folder / "all.safetensors"))
        undo = load_file(str(folder / "undo.safetensors"))
        assert is_back(net, undo)
        M = load(folder / "coeff.npz")
        cv = oof(tr, ft, mods)
        save(target / ("oof_" + str(f) + ".npz"), **cv)
        full = qshift(cv["external"], tr["y"])
        txt = qshift(cv["text"], tr["y"])
        mask = source["fold"] == f
        assert np.array_equal(source["row"][mask], te["idx"])
        y = {}
        modes = {
            "q": (1, full),
            "reverse": (1, -full),
            "textq": (1, txt),
            "polar": (0, full),
        }
        audits = {}
        av = extra(te, mods)
        q0 = source["I" + mods[1:].upper()][mask]
        assert np.array_equal(q0, run_patch(net, ix, fe["pre"], old, av))
        for name, (axis, amount) in modes.items():
            delta = amount * np.sqrt(2 / 3)
            v = persist(new, name, insert_two(old, axis, delta))
            vector = np.array([0.0, amount, 0.0]) if axis == 1 else delta * M["B"][:, 0]
            expected = vector @ M["B"]
            assert np.isclose(expected[axis], delta) and abs(expected[1 - axis]) < 1e-12
            with n.written(net, v):
                logits = read_fast(net, ix, fe["pre"], v, av)
                sel, obs = direct(net, t, lang, ix, te, v, av)
                raw[name + "_" + str(f)] = obs
                raw["rows_" + str(f)] = sel
                err = float(np.max(abs(obs - logits[sel])))
                audits[name] = dict(
                    delta=delta,
                    vector=vector,
                    max_error=err,
                    changed=int((obs.argmax(1) != logits[sel].argmax(1)).sum()),
                )
                assert err < 0.005
            # Restore only those two coordinates. Everything else must equal the unshifted bank.
            restored = {k: w.clone() for k, w in v.items()}
            restored["b1"][2 * axis : 2 * axis + 2] = old["b1"][2 * axis : 2 * axis + 2]
            assert all(torch.equal(restored[k], w) for k, w in old.items())
            assert np.array_equal(run_patch(net, ix, fe["pre"], restored, av), q0)
            y["I" + name] = logits
            y["E" + name] = source["E" + mods[1:].upper()][mask] + vector
            if name == "q":
                for active in ("t", "ta", "tv"):
                    if active == mods or not set(active) <= set(mods):
                        continue
                    label = "T" if active == "t" else active[1:].upper()
                    disabled = [m for m in mods if m not in active]
                    v2 = replace(v, undo, rows(mods, disabled, 2))
                    y["Iq" + label] = run_patch(net, ix, fe["pre"], v2, av)
                    y["Eq" + label] = source["E" + label][mask] + vector
        assert is_back(net, undo) and parameter_sha(net) == state
        logs.append(
            dict(
                fold=f,
                n=len(a),
                neutral=int((tr["y"] == 1).sum()),
                offset=full,
                text_offset=txt,
                slots=M["slots"][2:4],
                polarity_control=M["slots"][:2],
                steps=audits,
            )
        )
        scores.append(dict(row=te["idx"], y=te["y"], eligible=te["proxy"], **y))
        print(tag, f, "q", full, "text", txt, flush=True)
    save(target / "scores.npz", **merge(scores))
    save(D / "audit" / (tag + "_bias.npz"), **raw)
    dump(target / "complete.json", dict(parameters=state, folds=logs))
    print(tag, "done", flush=True)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        ds, policy = job.split(":")
        evaluate(ds, policy, sys.argv[1])
