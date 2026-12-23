"""Give each signal and each contrast a disjoint address in the original FFN. No optimizer."""

from program_edit import *


def routed_mat(M, net, tr, ft, k, mods):
    M = dict(M)
    s = n.centerall("host", len(tr["y"]))
    x = n.as32(ft["pre"][s], net)
    I, O, _ = n.modules(net)
    rms = n.F.gelu(I(x)).square().mean(0).sqrt() * O.weight.norm(dim=0)
    slots = rms.argsort()[: 2 * (k - 1) * len(mods)].cpu().numpy()
    assert np.array_equal(slots[: len(M["slots"])], M["slots"])
    M["slots"] = slots
    M["impact"] = rms[slots.tolist()].cpu().numpy()
    return M


def refit(M, tr, k, mods, kind):
    if kind == "fused":
        return dict(M)
    out = dict(M)
    for c in mods[1:]:
        label = (
            c if kind == "matched" else {"a": "v", "v": "a" if "a" in mods else "t"}[c]
        )
        u = tr["human" + label.upper()]
        assert abs(u).max() <= 1.0001
        y = (u > 0).astype(int) if k == 2 else np.sign(u).astype(int) + 1
        Y = np.eye(k)[y]
        w = n.matfit(tr[c], Y, 1.0, True)
        w[-1] -= Y.mean(0)
        out[c] = w
    return out


def rotate(M):
    R = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0)
    return {k: (v @ R if k in ("B", "V", "old") else v) for k, v in M.items()}


def bank(M, mods, variant=None, ga=0.5, gv=0.5):
    variant = mods if variant is None else variant
    F = pick(M, mods, variant, ga, gv)
    r = M["B"].shape[1]
    items = []
    for i, m in enumerate(mods):
        slots = list(map(int, M["slots"][i * 2 * r : (i + 1) * 2 * r]))
        T = {c: (w if m == c else 0 * w) for c, w in F.items()}
        p = n.write(
            slots, M["V"], M["old"], T, M["B"], M["G"], scale=4.0, compensate=(m == "t")
        )
        items.append(p)
    return {
        k: torch.cat([p[k] for p in items], dim=1 if k == "W2" else 0) for k in items[0]
    }


def replace(p, old, where):
    out = {k: v.clone() for k, v in p.items()}
    for k in p:
        if k == "positions":
            continue
        if k == "W2":
            out[k][:, where] = old[k][:, where]
        elif k == "avRows":
            out[k][where] = 0
        else:
            out[k][where] = old[k][where]
    return out


def rows(mods, channels, r, j=None):
    return [
        q
        for i, c in enumerate(mods)
        if c in channels
        for q in range(i * 2 * r, (i + 1) * 2 * r)
        if j is None or q // 2 % r == j
    ]


def run_patch(net, ix, h, p, av):
    with n.written(net, p):
        return read_fast(net, ix, h, p, av)


def snapshots(net, M, p):
    return backup(net, M["slots"])


def fit_residual(net, ix, M, tr, ft, mods, step):
    k = len(ix)
    pid = rows(mods, mods[1:], k - 1)
    p = bank(M, mods)
    old = backup(net, M["slots"])
    t = replace(p, old, pid)
    logits = run_patch(net, ix, ft["pre"], t, extra(tr, mods))
    desired = n.ev(ft["pre"], M["t"])
    residual = (4 * desired - logits) @ M["B"]
    change = n.matfit(ft["pre"], residual, 0.05)
    return dict(M, old=M["old"] - change), dict(
        step=step,
        train_mae=float(np.abs(residual).mean()),
        step_norm=float(np.linalg.norm(change)),
    )


def address_scores(net, t, lang, ix, tr, te, ft, fe, M, mods, folder, tag, deep=True):
    k = len(ix)
    r = k - 1
    av = extra(te, mods)
    undo = persist(folder, "undo", backup(net, M["slots"]))
    p = persist(folder, "all", bank(M, mods))
    full = run_patch(net, ix, fe["pre"], p, av)
    out = {}
    meta = []
    for active in ["t", "ta", "tv", "tav"]:
        if not set(active) <= set(mods):
            continue
        suffix = "T" if active == "t" else active[1:].upper()
        inactive = [m for m in mods if m not in active]
        where = rows(mods, inactive, r)
        q = replace(p, undo, where)
        if deep:
            q = persist(folder, "keep_" + suffix, q) if inactive else p
        # Full restoration uses the original FFN weights and the original implicit all-zero extra columns.
        with n.written(net, q):
            h = read_fast(net, ix, fe["pre"], q, av)
            if deep:
                sel, obs = direct(
                    net, t, lang, ix, te, q, av if active != "t" else av[:, :0]
                )
                err = float(np.max(abs(obs - h[sel])))
                assert err < 0.005, (tag, active, err)
                meta.append(
                    dict(
                        active=active,
                        max_error=err,
                        changed=int((obs.argmax(1) != h[sel].argmax(1)).sum()),
                    )
                )
                out["sample_" + suffix] = obs
                out["sample_rows"] = sel
        out["I" + suffix] = h
        out["E" + suffix] = score_ref(te, fe, pick(M, mods, active))
        if active == mods:
            assert np.array_equal(h, full)
        if deep and inactive:
            # Algebraic deletion silences the assigned pair without restoring its original function.
            out["silence_" + suffix] = run_patch(
                net, ix, fe["pre"], bank(M, mods, active), av
            )
            # Zeroing an observed input while leaving its fitted intercept in place is different.
            av0 = extra(
                {m: (v if m not in inactive else v * 0) for m, v in te.items()}, mods
            )
            out["zero_" + suffix] = run_patch(net, ix, fe["pre"], p, av0)
            # A true reinstall reloads the bank after restoring just those coordinates.
            n.install(net, q)
            n.install(net, load_file(str(folder / "all.safetensors")))
            reinstated = read_fast(net, ix, fe["pre"], p, av)
            assert np.array_equal(reinstated, full)
            n.install(net, undo)
            assert is_back(net, undo)
    if deep:
        for c in mods[1:]:
            for j in range(r):
                key = "restore_" + c + str(j)
                unit = rows(mods, c, r, j)
                assert len(unit) == 2
                w = replace(p, undo, unit)
                assert torch.equal(w["positions"], p["positions"])
                for field in ("W1", "b1", "W2", "avRows"):
                    a = p[field]
                    b = w[field]
                    if field == "W2":
                        a, b = a.T, b.T
                    ident = (a == b).reshape(len(a), -1).all(1)
                    assert set(torch.where(~ident)[0].tolist()) <= set(unit)
                out[key] = run_patch(net, ix, fe["pre"], w, av)
        assert is_back(net, undo)
        out["gate"] = n.ev(fe["pre"], M["G"])
    assert is_back(net, undo)
    return out, meta


def stage_list(mods, z, k, plan):
    if plan == "discover":
        options = ["fused", "pass1", "pass2"]
        if "humanV" in z:
            options += ["matched", "crossed"]
        if k == 3:
            options += ["rotate"]
        return options
    stage = read(Q / "selection.json")
    return stage["jobs"][plan]


def sequence(net, t, lang, ix, tr, te, ft, fe, M, mods, folder, settings, key):
    corr = dict(M)
    for stage in settings:
        deep = stage in ("fused", "matched", "crossed", "rotate")
        info = {}
        if stage.startswith("pass"):
            corr, info = fit_residual(net, ix, corr, tr, ft, mods, int(stage[-1]))
            mod = corr
        elif stage == "rotate":
            mod = rotate(M)
        else:
            mod = refit(M, tr, len(ix), mods, stage)
        folder2 = folder / stage
        save(folder2 / "coeff.npz", **mod)
        loaded = load(folder2 / "coeff.npz")
        out, audit = address_scores(
            net, t, lang, ix, tr, te, ft, fe, loaded, mods, folder2, key, deep
        )
        yield stage, out, dict(implementation=audit, update=info)


@torch.inference_mode()
def run_address(ds, k, policy, mode, plan):
    modecheck(mode)
    check(("02",))
    tag = ident(ds, k, policy, mode)
    target = D / "address" / tag
    if (target / "complete.json").exists():
        print(tag, "already done")
        return
    z, h = data_for(ds, k, mode, policy)
    net, t, lang, _ = prepare(ds)
    ix = task_ids(t, lang, k)
    state = parameter_sha(net)
    mods = "tav" if z["a"].shape[1] else "tv"
    options = stage_list(mods, z, k, plan)
    if "humanV" not in z:
        options = [s for s in options if s not in ("matched", "crossed")]
    if k == 2:
        options = [s for s in options if s != "rotate"]
    tests = {s: [] for s in options}
    logs = []
    fullraw = {}
    source = load(D / "fixed" / (tag + ".npz"))
    for f, a, b in split_indices(ds, z, policy, mode):
        tr, te = part(z, a), part(z, b)
        ft, fe = part(h, a), part(h, b)
        folder = P / "address" / tag / str(f)
        ref = load(P / "fixed" / tag / str(f) / "coeff.npz")
        M = routed_mat(ref, net, tr, ft, k, mods)
        print("bank", tag, f, mods, len(M["slots"]), flush=True)
        stats = {}
        foldmask = source["fold"] == f
        assert np.array_equal(source["row"][foldmask], te["idx"])
        for stage, out, audit in sequence(
            net, t, lang, ix, tr, te, ft, fe, M, mods, folder, options, tag
        ):
            for name in list(out):
                if name.startswith("sample_"):
                    fullraw[f"{stage}_{f}_{name}"] = out.pop(name)
            for name in ["IT", "ET"]:
                if not stage.startswith("pass") and (name == "ET" or stage != "rotate"):
                    # Rotating a nonlinear pair only preserves the uncompiled target exactly.
                    difference = np.max(abs(out[name] - source[name][foldmask]))
                    assert difference < 1e-4, (name, stage, difference)
            if stage not in ("matched", "crossed"):
                for name in ["EA", "EV", "EAV"]:
                    if name in out:
                        assert np.max(abs(out[name] - source[name][foldmask])) < 1e-8
            tests[stage].append(
                dict(
                    **compact(te, k, f),
                    base=teacher(fe, k),
                    text_repeated=source["text_repeated"][foldmask],
                    **out,
                )
            )
            stats[stage] = audit
            print("checked", tag, f, stage, flush=True)
        logs.append(dict(fold=f, slots=M["slots"], impact=M["impact"], stages=stats))
        assert parameter_sha(net) == state
    for key, parts in tests.items():
        save(target / (key + ".npz"), **merge(parts))
    save(D / "audit" / (tag + "_address.npz"), **fullraw)
    dump(
        target / "complete.json",
        dict(options=options, parameter_sha256=state, ix=ix, folds=logs),
    )
    print("done", tag, flush=True)


if __name__ == "__main__":
    for job in sys.argv[3:]:
        d, p = job.split(":")
        run_address(d[:-1], int(d[-1]), p, sys.argv[1], sys.argv[2])
