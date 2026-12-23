"""Source-disjoint final pipelines, two phases. Every subset selector receives training probes only."""

from lib4 import *
from budget4 import errors
import enum3 as e
import matched3 as m
import torch
from types import SimpleNamespace as NS
from scipy.linalg import solve
from itertools import combinations
from safetensors.torch import load_file

TASKS = {
    "sims2_new5": ("sims2", "new5"),
    "meld_group5": ("meld", "group5"),
    "sims2_group5": ("sims2", "group5"),
}
LAYOUTS = ["compact", "dedicated"] + ["mix" + str(i) for i in range(10)]


def selection_subset(tr, seed):
    # Each training probe still has a real within-block donor. Entire blocks up to a total of 512 items.
    rng = stream4(seed)
    chosen = []
    for g in rng.permutation(np.unique(tr["block"])):
        idx = np.nonzero(tr["block"] == g)[0]
        if len(idx) > 1 and len(chosen) + len(idx) <= 512:
            chosen += list(idx)
        if len(chosen) >= 511:
            break
    assert 256 <= len(chosen) <= 512, len(chosen)
    return np.sort(chosen)


def fixed_train(z, ft, M, ykey, ds, f, tag):
    sel = selection_subset(z, "cv/" + ykey + "/select/" + str(f))
    te = part(z, sel)
    order, ok = m.rr.rearrange(ds, te, "trainonly4/" + tag, f)
    assert ok.all()
    return dict(te=te, fe=part(ft, sel), order=order[499:511], ok=ok)


def mixed(a, name, seed_key):
    p, parts = m.fc.mixed(a.M, "tav", a.tr, seed_key)
    h = a.ft["pre"]
    av = m.pe.extra(a.tr, "tav")
    sel = m.n.centerall("host", len(h))
    txt = m.ad.replace(p, m.pe.backup(a.net, p["positions"]), list(range(4, 12)))
    x = torch.cat([m.fc.installed_states(a.net, h[sel], av[sel], q) for q in (txt, p)])
    A = m.fc.probes(a.net, a.ix, a.M, x)
    N = len(A)
    V = a.M["V"]
    U = A.mean(0).T
    H = A.reshape(-1, 768)
    G = H.T @ H / N
    lam = 0.001 / np.sum(V * V)
    v = solve(G + lam * np.eye(768), U + lam * V, assume_a="pos")
    p["W2"] = m.ad.bank(dict(a.M, V=v), "tav")["W2"]
    return p, dict(
        gram=G,
        cross=U,
        ridge=np.array(lam),
        probe_idx=a.tr["idx"][sel],
        regularized_solution=v,
        **{"partition_" + k: v for k, v in parts.items()},
    )


def select(pm, arr, p, folder):
    n = len(p["positions"])
    old = m.pe.backup(pm.net, p["positions"])
    full = e.score(pm, arr, p)
    base = dresp(full)
    den = (base**2).mean((0, 1))
    pairs = list(combinations(range(n), 2))
    scores = []
    results = []
    for pair in pairs:
        q = m.ad.replace(p, old, list(pair))
        values = e.score(pm, arr, q)
        out = dresp(values)
        results.append(
            np.stack([(v**2).mean((0, 1)) for v in (out, out - base)], axis=-1)
        )
        scores.append(values)
    s = np.stack(results)
    err = errors(s, den)
    idx = err.argmin(0)
    select = np.array(pairs)[idx]
    save(
        folder / "training.npz",
        full=full,
        candidate_scores=np.stack(scores),
        pairs=pairs,
        den=den,
        s=s,
        candidate_E=err,
        selected=select,
    )
    return {u: m.ad.replace(p, old, list(pair)) for u, pair in zip(AX, select)}, select


def fit(ykey, ds, tag, f, a, out, r2):
    if (out / "locked.json").is_file():
        verify_lock(out)
        return
    tr, ft = a.tr, a.ft
    model, quality = m.pe.fit_components(a.net, a.t, a.lang, 3, tr, ft, "tav")
    M = m.ad.routed_mat(model, a.net, tr, ft, 3, "tav")
    assert np.allclose(M["B"], BASIS)
    a.M = M
    refcheck = {}
    if r2:
        orig = load(P / "address" / tag / str(f) / "fused/coeff.npz")
        for k in M:
            refcheck[k] = float(abs(M[k].astype(float) - orig[k]).max())
        assert max(refcheck.values()) < 1.0e-6, refcheck
    save(out / "rule.npz", **M)
    original = m.pe.persist(out, "undo", m.pe.backup(a.net, M["slots"]))
    inputs = fixed_train(tr, ft, M, ykey, ds, f, tag)
    pm = NS(**{**vars(a), **inputs})
    save(
        out / "selection_input.npz",
        idx=pm.te["idx"],
        group=pm.te["group"],
        order=pm.order,
        block=pm.te["block"],
    )
    arr = e.make_data(pm)
    selected = {}
    sel = None
    for layout in LAYOUTS:
        if layout in ("compact", "dedicated"):
            sol, stats_, diag = m.calibrate(a, layout)
            ops = m.actions(dict(M, V=sol["ridge"]), layout, a.net)
            if layout == "compact":
                whole = m.actions(dict(M, V=sol["ridge"]), layout, a.net, "whole")
                ops.update({"whole_" + k: whole[k] for k in AX})
            p = ops["full"]
        else:
            p, stats_ = mixed(a, layout, "cv4/" + tag + "/" + str(f) + "/" + layout)
            ops = dict(
                full=p,
                text=m.ad.replace(
                    p, m.pe.backup(a.net, p["positions"]), list(range(4, 12))
                ),
            )
        if sel is None:
            sel = stats_["probe_idx"]
        assert np.array_equal(sel, stats_["probe_idx"]) and len(sel) == 512
        assert np.isin(sel, tr["idx"]).all()
        folder = out / layout
        save(folder / "moments.npz", **stats_)
        if layout != "dedicated":
            chosen, ix = select(pm, arr, p, folder)
            ops.update({"sel_" + u: b for u, b in chosen.items()})
            selected[layout] = ix
        for key, patch in ops.items():
            m.pe.persist(folder, key, patch)
        assert m.pe.is_back(a.net, original) and not torch.is_grad_enabled()
        print(
            ykey, f, layout, "fit and selection", len(pm.ok), time.asctime(), flush=True
        )
    assert a.state == m.parameter_sha(a.net)
    save(out / "train_idx.npz", idx=tr["idx"], group=tr["group"])
    digest_table = {
        str(f.relative_to(out)): sha(f) for f in sorted(out.glob("**/*")) if f.is_file()
    }
    manifest = dict(
        hashes=digest_table,
        fold=f,
        tag=tag,
        encoder=a.state,
        train=len(tr["y"]),
        refit_max_diff=refcheck,
        n_selection=len(pm.ok),
        n_selection_sources=len(set(pm.te["group"])),
        n_calibration=len(sel),
        chosen=selected,
        slots=M["slots"],
        date_utc=time.strftime("%FT%TZ", time.gmtime()),
    )
    dump(out / "locked.json", manifest)


def verify_lock(folder):
    data = read(folder / "locked.json")
    for key, h in data["hashes"].items():
        assert sha(folder / key) == h
    return data


def eval_ops(a, inputs, ops):
    values = {}
    for k, p in ops.items():
        if k in ("text", "A", "V"):
            values[k] = m.logits(a, p)
        else:
            values[k] = e.score(a, inputs, p)
    return values


def shuffle(ykey, f, a, ops, data, out):
    if "humanT" not in a.te:
        return
    N = len(a.ok)
    orders = a.shuffle
    assert orders.shape == (499, N)
    assert np.array_equal(
        a.te["block"][orders], np.broadcast_to(a.te["block"], orders.shape)
    )
    for c in "AV":
        path = out / ("perm_" + c + ".npz")
        if path.exists():
            continue
        other = "A" if c == "V" else "V"
        av = m.pe.extra(a.te, "tav")
        col = (
            slice(a.te["a"].shape[1], None)
            if c == "V"
            else slice(None, a.te["a"].shape[1])
        )
        h = a.fe["pre"]
        saved = {}
        for k in ("full", c + "P", c):
            p = ops[k]
            vals = []
            with m.n.written(a.net, p):
                b = m.pe.read_fast(a.net, a.ix, h, p, av)
                expected = data[k] if data[k].ndim == 2 else data[k][0]
                assert abs(b - expected).max() < 0.001
                q = av.copy()
                for order in orders:
                    q[:, col] = av[order, col]
                    logits = m.pe.read_fast(a.net, a.ix, h, p, q)
                    vals.append(logits.astype(float) @ BASIS[:, 0] / 4)
            saved[k] = np.stack(vals)
        direct = saved["full"] - saved[c + "P"]
        shap = 0.5 * (
            saved["full"]
            + saved[c]
            - (data[other].astype(float) + data["text"].astype(float)) @ BASIS[:, 0] / 4
        )
        save(path, direct=direct, shap=shap, **saved)
    print(ykey, f, "499 within-source permutations", time.asctime(), flush=True)


def evaluate(ykey, ds, tag, f, a, out, loc, r2):
    lock = verify_lock(loc)
    if (out / "complete.json").exists():
        assert read(out / "complete.json")["lock"] == sha(loc / "locked.json")
        return
    tr = load(loc / "train_idx.npz")
    assert not set(tr["group"]) & set(a.te["group"])
    assert not set(tr["idx"]) & set(a.te["idx"])
    assert a.state == lock["encoder"]
    a.M = load(loc / "rule.npz")
    j, ok = m.rr.rearrange(ds, a.te, tag, f)
    a.ok = ok
    a.order = j[499:511]
    a.shuffle = j[:499]
    if r2:
        ref = load(D / "isolation" / tag / ("responses_" + str(f) + ".npz"))
        assert np.array_equal(a.order, ref["order"]) and np.array_equal(
            a.ok, ref["movable"]
        )
        assert np.array_equal(a.te["idx"], ref["index"]) and np.array_equal(
            a.te["group"], ref["group"]
        )
    assert a.te["proxy"].all()
    records = {
        k: v
        for k, v in a.te.items()
        if k in ("idx", "y", "group", "block", "humanA", "humanV", "humanT")
    }
    save(out / "meta.npz", **records, movable=ok, order=a.order, shuffle=a.shuffle)
    external = m.external(a)
    save(out / "external.npz", **external)
    if r2:
        base = load(D / "address" / tag / "fused.npz")
        used = base["fold"] == f
        assert np.array_equal(base["row"][used], a.te["idx"])
        assert np.max(abs((external["full"][0] - base["EAV"][used]) @ BASIS)) < 1e-7
    arr = e.make_data(a)
    audits = []
    for layout in LAYOUTS:
        ops = {
            p.stem: load_file(str(p))
            for p in sorted((loc / layout).glob("*.safetensors"))
        }
        values = eval_ops(a, arr, ops)
        save(out / (layout + ".npz"), **values)
        if layout == "dedicated":
            shuffle(ykey, f, a, ops, values, out)
        for u in ("full", "VP" if layout == "dedicated" else "sel_VP"):
            with m.n.written(a.net, ops[u]):
                idx, b = m.pe.direct(
                    a.net, a.t, a.lang, a.ix, a.te, ops[u], arr[1], count=8
                )
            comp = values[u][0, idx]
            delta = float(abs(comp - b).max())
            assert delta < 0.005
            audits.append(
                dict(
                    layout=layout,
                    action=u,
                    n=len(idx),
                    max_difference=delta,
                    different=int((pred(b) != pred(comp)).sum()),
                )
            )
    assert a.state == m.parameter_sha(a.net) and not torch.is_grad_enabled()
    dump(
        out / "complete.json",
        dict(
            lock=sha(loc / "locked.json"),
            test=len(ok),
            movable=int(ok.sum()),
            sources=int(len(set(a.te["group"]))),
            max_raw_diff=max(d["max_difference"] for d in audits),
            native=audits,
        ),
    )
    print(ykey, f, "test complete", len(ok), ok.sum(), time.asctime(), flush=True)


@torch.inference_mode()
def run(ykey):
    ds, policy = TASKS[ykey]
    r2 = ykey != "sims2_group5"
    tag = m.pe.ident(ds, 3, policy, "confirm")
    z, h = m.pe.data_for(ds, 3, "confirm", policy)
    net, t, lang, ix = m.pe.prepare(ds)
    state = m.parameter_sha(net)
    assert state == read(D / "inputs" / f"{ds}_confirm_encoder.json")["sha256_state"]
    core = dict(
        key=ykey,
        net=net,
        t=t,
        lang=lang,
        ix=ix,
        state=state,
        tag=tag,
        transfer=False,
        legacy=False,
    )
    assert not torch.is_grad_enabled()
    print(
        ykey, time.asctime(), "start", len(z["idx"]), len(set(z["group"])), m.hardware()
    )
    heldout = set()
    sources = set()
    folds = list(m.pe.split_indices(ds, z, policy, "confirm"))
    for f, train, test in folds:
        assert not sources & set(z["group"][test])
        assert not heldout & set(z["idx"][test])
        sources.update(z["group"][test])
        heldout.update(z["idx"][test])
        assert not set(z["group"][train]) & set(z["group"][test])
        loc = patches / "cv" / ykey / str(f)
        a = NS(**core, tr=part(z, train), ft=part(h, train))
        fit(ykey, ds, tag, f, a, loc, r2)
    assert sources == set(z["group"]) and heldout == set(z["idx"])
    print(ykey, "all folds locked", time.asctime(), flush=True)
    for f, train, test in folds:
        loc = patches / "cv" / ykey / str(f)
        a = NS(**core, te=part(z, test), fe=part(h, test))
        out = out4 / "cv" / ykey / str(f)
        evaluate(ykey, ds, tag, f, a, out, loc, r2)
    print(ykey, "all folds evaluated", time.asctime(), flush=True)


if __name__ == "__main__":
    for task in sys.argv[1:]:
        run(task)
