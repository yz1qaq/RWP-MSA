"""Frozen-code implementation of R with direct in-place BERT writes and explicit channel withdrawal."""

from encoding import *
from safetensors.torch import save_file, load_file
from contextlib import contextmanager
from sklearn.model_selection import GroupKFold
from itertools import chain


def data_for(ds, k, mode, policy="standard"):
    z, h = features(ds, mode)
    if ds == "sims2" and policy == "metadata":
        index = permitted(ds, readcache(ds), mode)
        z.update(part(load(C / "sims2_meta.npz"), index))
    ids = np.arange(len(z["reg"]))
    q = np.ones(len(ids), bool)
    if "complete" in z and policy != "alltext":
        q &= z["complete"]
    if "proxy" in z:
        q &= z["proxy"] | ((z["split"] != "train") & z["opposite"])
    if policy == "new5":
        q &= z["new"]
    if policy == "drop0":
        q &= np.max(abs(z["v"]), axis=1) > 0
    if policy == "drop01":
        labels = load(C / "sims2_meta.npz")["reg"]
        q &= abs(labels[permitted(ds, readcache(ds), mode)]) != 0.1
    if k == 2 and ds not in ("sims", "sims2"):
        q &= z["reg"] != 0
    z = part(z, q)
    h = part(h, q)
    z["idx"] = ids[q]
    z["y"] = (z["reg"] > 0).astype(int) if k == 2 else np.sign(z["reg"]).astype(int) + 1
    if "proxy" not in z:
        z["proxy"] = np.ones(len(z["y"]), bool)
    z["group"] = factor(z["grp"] if ds == "mustard" else z["source"])
    z["block"] = factor(z["grp"])
    return z, h


def split_indices(ds, z, policy, mode):
    ids = np.arange(len(z["y"]))
    if policy == "five":
        for j in range(5):
            yield j, ids[z["fold"] != j], ids[z["fold"] == j]
    elif policy == "new5" or policy == "group5":
        for f, (a, b) in enumerate(GroupKFold(5).split(ids, groups=z["group"])):
            assert not set(z["group"][a]) & set(z["group"][b])
            yield f, a, b
    else:
        sp = (
            "valid"
            if mode == "open" and ds in ("sims2", "meld", "mvsam", "mvsa")
            else "test"
        )
        yield 0, ids[z["split"] == "train"], ids[z["split"] == sp]


def task_ids(t, lang, k):
    ix = n.labels(t, lang)
    return [ix[0], ix[-1]] if k == 2 else ix


def covariate(z, h, m):
    return h["pre"] if m == "t" else z[m]


def fit_components(net, t, lang, k, tr, h, mods):
    assert np.all(tr["proxy"])
    s = n.centerall("host", len(tr["y"]))
    b = n.basis(k)
    x = h["pre"]
    ix = task_ids(t, lang, k)
    slots, V, stat = n.synthesize_axis(net, t, lang, k, x[s])
    old = n.matfit(
        x,
        n.select(h["logits"], k) @ b if h["logits"].shape[1] == 3 else h["logits"] @ b,
        0.05,
    )
    neg, plain = n.counterexamples(net, t, tr["text"][s])
    w, o = n.affine(
        np.vstack([x[s], neg, plain]),
        np.r_[np.ones(len(s)), -np.ones(len(neg) + len(plain))],
        0.25,
    )
    g = np.r_[w, o].astype("f4")
    M = dict(slots=np.asarray(slots), V=V, old=old, G=g, B=b)
    Y = np.eye(k)[tr["y"]]
    for m in mods:
        q = covariate(tr, h, m)
        W = n.matfit(q, Y, 1.0, m != "t")
        if m != "t":
            W[-1] -= Y.mean(0)
        M[m] = W
    assert len(ix) == k
    return M, stat


def pick(M, mods, variant, ga=0.5, gv=0.5):
    return {
        c: M[c]
        * (1.0 if c == "t" else (ga if c == "a" else gv) if c in variant else 0.0)
        for c in mods
    }


def patch(M, F):
    return n.write(M["slots"].tolist(), M["V"], M["old"], F, M["B"], M["G"], scale=4.0)


def score_ref(z, h, F):
    return sum(n.ev(covariate(z, h, c), w) for c, w in F.items())


def extra(z, mods):
    return (
        np.hstack([z[m] for m in mods if m != "t"]).astype("f4")
        if mods != "t"
        else np.empty((len(z["y"]), 0), dtype="f4")
    )


def teacher(h, k):
    return h["logits"] if h["logits"].shape[1] == k else h["logits"][:, [0, 2]]


def persist(folder, key, p):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (key + ".safetensors")
    obj = {k: v.detach().contiguous().cpu() for k, v in p.items()}
    if not path.exists():
        save_file(obj, str(path))
    back = load_file(str(path))
    assert set(back) == set(obj) and all(torch.equal(obj[k], back[k]) for k in back)
    return back


def backup(net, slots):
    I, O, _ = n.modules(net)
    s = list(map(int, slots))
    return dict(
        positions=torch.tensor(s),
        W1=I.weight[s].cpu().clone(),
        b1=I.bias[s].cpu().clone(),
        W2=O.weight[:, s].cpu().clone(),
    )


def read_fast(net, ix, h, p, av):
    return np.concatenate(
        [
            n.score_native(
                net, ix, h[j : j + 512], p, av[j : j + 512] if av.shape[1] else None
            )
            for j in range(0, len(h), 512)
        ]
    )


def direct(net, t, lang, ix, te, p, av, count=8):
    """Materialize padded columns, run the full encoder on a fixed audit subset and read tied vocabulary logits."""
    sel = np.linspace(0, len(te["y"]) - 1, min(count, len(te["y"])), dtype=int)
    vals = np.empty((len(sel), len(ix)), dtype="f4")
    layer = net.bert.encoder.layer[-1]
    I = layer.intermediate.dense
    cols = av.shape[1]
    if cols:
        widened = torch.nn.Linear(
            I.in_features + cols,
            I.out_features,
            device=I.weight.device,
            dtype=I.weight.dtype,
        )
        widened.requires_grad_(False).eval()
        widened.weight.zero_()
        widened.weight[:, : I.in_features].copy_(I.weight)
        widened.bias.copy_(I.bias)
        widened.weight[p["positions"].tolist(), I.in_features :] = p["avRows"].to(
            I.weight
        )
        layer.intermediate.dense = widened
    try:
        for ii, x, mask, pos in n.enc(t, te["text"][sel], lang, 0, bs=8):
            if cols:
                features = n.as32(av[sel[ii]], net)

                def attach(m, args):
                    h = args[0]
                    e = h.new_zeros((*h.shape[:2], cols))
                    e[pos] = features
                    return (torch.cat([h, e], dim=-1),)

                hook = widened.register_forward_pre_hook(attach)
            try:
                vals[ii] = (
                    net(input_ids=x, attention_mask=mask)
                    .logits[pos][:, ix]
                    .cpu()
                    .numpy()
                )
            finally:
                if cols:
                    hook.remove()
    finally:
        layer.intermediate.dense = I
    return sel, vals


def is_back(net, b):
    a = backup(net, b["positions"])
    return all(torch.equal(v, b[k]) for k, v in a.items())


def compact(z, k, sp):
    d = dict(
        y=z["y"],
        row=z["idx"],
        block=z["block"],
        group=z["group"],
        eligible=z["proxy"],
        fold=np.full(len(z["y"]), sp),
    )
    for name in (
        "humanA",
        "humanV",
        "humanT",
        "new",
        "reused_id",
        "opposite",
        "complete",
        "exact",
    ):
        if name in z:
            d[name] = z[name]
    return d


def check_common(net, t, lang, ix, tr, te, ft, fe, M, folder, mods, k):
    undo = persist(folder, "undo", backup(net, M["slots"]))
    av = extra(te, mods)
    original = teacher(fe, k)
    baseline = teacher(ft, k)
    out = {
        "base": original,
        "prior": original
        - baseline.mean(0)
        + np.log(np.bincount(tr["y"], minlength=k) / len(tr["y"])),
    }
    audit = {}
    variants = {"t": "T", "ta": "A", "tv": "V", "tav": "AV"}
    for variant, suffix in variants.items():
        if any(c not in mods for c in variant):
            continue
        F = pick(M, mods, variant)
        p = persist(folder, "write_" + suffix, patch(M, F))
        out["E" + suffix] = score_ref(te, fe, F)
        with n.written(net, p):
            y = read_fast(net, ix, fe["pre"], p, av)
            sel, observed = direct(
                net, t, lang, ix, te, p, av if suffix != "T" else av[:, :0]
            )
            diff = np.abs(observed - y[sel]).max()
            audit[suffix] = dict(
                n=len(sel),
                max_error=diff,
                changed=int((observed.argmax(1) != y[sel].argmax(1)).sum()),
            )
            assert diff < 0.005, (suffix, diff)
            out["I" + suffix] = y
            out["full" + suffix] = observed
        assert is_back(net, undo)
        # A second installation from disk must be exact on the entire held-out set.
        reloaded = load_file(str(folder / ("write_" + suffix + ".safetensors")))
        n.install(net, reloaded)
        y2 = read_fast(net, ix, fe["pre"], reloaded, av)
        assert np.array_equal(y2, y), suffix
        n.install(net, undo)
        assert is_back(net, undo)
    # Compare original path after last undo with BERT's pre-edit logits.
    after = read_fast(net, ix, fe["pre"], {}, av[:, :0])
    assert np.max(abs(after - original)) < 0.005
    audit["undo"] = dict(
        max_error=float(np.max(abs(after - original))),
        changes=int((after.argmax(1) != original.argmax(1)).sum()),
    )
    audit["rows"] = sel
    out["after"] = after
    return out, audit


def merge(payload):
    assert all(set(d) == set(payload[0]) for d in payload)
    return {k: np.concatenate([d[k] for d in payload]) for k in payload[0]}


def modecheck(mode):
    check(("01", "src", "01b", "01c"))
    if mode == "confirm":
        check(("03",))
    else:
        assert mode == "open"


def ident(ds, k, policy, mode):
    return "_".join(
        [
            ds + str(k),
            policy,
            (
                "dev"
                if mode == "open" and ds in ("sims2", "meld", "mvsam", "mvsa")
                else "test"
            ),
        ]
    )


@torch.inference_mode()
def run(ds, k, policy, mode):
    modecheck(mode)
    tag = ident(ds, k, policy, mode)
    result = D / "fixed" / (tag + ".npz")
    if result.exists():
        print(tag, "already evaluated")
        return
    z, h = data_for(ds, k, mode, policy)
    net, t, lang, _ = prepare(ds)
    ix = task_ids(t, lang, k)
    start = parameter_sha(net)
    assert start == read(D / "inputs" / f"{ds}_{mode}_encoder.json")["sha256_state"]
    mods = "t" if policy == "alltext" else "tav" if z["a"].shape[1] else "tv"
    tests = []
    info = []
    auditraw = {}
    for f, a, b in split_indices(ds, z, policy, mode):
        assert not set(a) & set(b) and len(b) and set(z["y"][a]) == set(range(k))
        tr, te = part(z, a), part(z, b)
        ft, fe = part(h, a), part(h, b)
        folder = P / "fixed" / tag / str(f)
        print(tag, f, len(a), len(b), mods, flush=True)
        M, diag = fit_components(net, t, lang, k, tr, ft, mods)
        save(folder / "coeff.npz", **M)
        M = load(folder / "coeff.npz")
        y, audit = check_common(net, t, lang, ix, tr, te, ft, fe, M, folder, mods, k)
        for name in list(y):
            if name.startswith("full"):
                auditraw[f"{name}_{f}"] = y.pop(name)
        auditraw[f"rows_{f}"] = audit["rows"]
        tests.append(dict(**compact(te, k, f), **y))
        training = set(norm(x) for x in tr["text"])
        info.append(
            dict(
                f=f,
                mods=mods,
                ntrain=len(a),
                neval=len(b),
                slot=M["slots"],
                gate_norm=float(np.linalg.norm(M["G"])),
                heldout_groups=len(set(te["group"])),
                source_overlap=len(set(te["group"]) & set(tr["group"])),
                n_duplicate=int(sum(norm(s) in training for s in te["text"])),
                probe=diag,
                full=audit,
            )
        )
        tests[-1]["text_repeated"] = np.array([norm(s) in training for s in te["text"]])
        assert parameter_sha(net) == start
    out = merge(tests)
    assert len(set(out["row"])) == len(out["row"])
    dump(
        result.with_suffix(".json"),
        dict(protocol="R1-fixed-localgate", parameters=start, ix=ix, folds=info),
    )
    save(D / "audit" / (tag + ".npz"), **auditraw)
    save(result, **out)
    print("complete", tag, flush=True)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        d, p = job.split(":")
        run(d[:-1], int(d[-1]), p, sys.argv[1])
