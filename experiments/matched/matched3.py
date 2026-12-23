"""Functional deletion and physical two-cell restoration under equal probes.
Scores in native files are raw uncentered logits. Divide by 4 before comparing with external logits.
"""

from base3 import *
import forward_columns as fc
import bias_edit as bi
import program_edit as pe
import addresses as ad
import reassign_r2 as rr
from encoding import torch, n, parameter_sha
from safetensors.torch import load_file
from scipy.linalg import solve
from contextlib import nullcontext
from types import SimpleNamespace


def inputs(key):
    checklock(Q3 / "plan.lock")
    if key not in ["sims2", "meld"]:
        from extend3 import extended

        return extended(key)
    net, t, lang, ix, tag, mods, tr, te, ft, fe, M, state = fc.data(key, "original")
    ref = load(D / "isolation" / tag / "responses_0.npz")
    J, ok = rr.rearrange(key, te, tag, 0)
    assert np.array_equal(J[499:511], ref["order"]) and np.array_equal(
        ok, ref["movable"]
    )
    assert np.array_equal(te["idx"], ref["index"]) and np.array_equal(
        ref["group"], te["group"]
    )
    assert np.array_equal(ref["eligible"], te["proxy"]) and te["proxy"].all()
    assert np.array_equal(J, load(D / "mismatch" / tag / "orders.npz")["order"])
    cv = load(D / "bias" / tag / "oof_0.npz")
    assert np.array_equal(cv["index"], tr["idx"]) and np.array_equal(cv["y"], tr["y"])
    assert np.array_equal(
        M["slots"][:4],
        load_file(str(P / "fixed" / tag / "0/write_AV.safetensors"))["positions"],
    )
    return SimpleNamespace(
        key=key,
        net=net,
        t=t,
        lang=lang,
        ix=ix,
        tag=tag,
        tr=tr,
        te=te,
        ft=ft,
        fe=fe,
        M=M,
        state=state,
        order=J[499:511],
        shuffle=J[:499],
        ok=ok,
        offset=bi.qshift(cv["external"], tr["y"]),
        legacy=True,
        transfer=False,
    )


def shallow(p):
    return {k: v.clone() for k, v in p.items()}


def projection(M, mode):
    if mode == "compact":
        return pe.patch(dict(M, slots=M["slots"][:4]), pe.pick(M, "tav", "tav"))
    if mode in ["dedicated", "parallel"]:
        return ad.bank(M, "tav")
    raise ValueError(mode)


def actions(M, mode, net, control="normal", offset=0.0):
    p = projection(M, mode)
    if offset:
        p = bi.insert_two(p, 1, offset * np.sqrt(2 / 3))
    undo = pe.backup(net, p["positions"])
    out = {"full": p}
    slices = {
        m: v
        for m, v in [
            ("a", slice(None, len(M["a"]) - 1)),
            ("v", slice(len(M["a"]) - 1, None)),
        ]
    }
    if mode == "compact":
        for active, name in [("t", "text"), ("ta", "A"), ("tv", "V")]:
            keep = pe.patch(dict(M, slots=M["slots"][:4]), pe.pick(M, "tav", active))
            if offset:
                keep = bi.insert_two(keep, 1, offset * np.sqrt(2 / 3))
            out[name] = keep
        for i, u in enumerate(AX):
            j = i % 2
            idx = [2 * j, 2 * j + 1]
            m = u[0].lower()
            kept = out["V" if m == "a" else "A"]
            if control == "whole":
                out[u] = ad.replace(p, undo, idx)
                continue
            q = shallow(p)
            q["avRows"][idx, slices[m]] = 0
            assert torch.equal(q["avRows"][idx], kept["avRows"][idx])
            if control == "normal":
                q["b1"][idx] = kept["b1"][idx]
            elif control != "no_bias":
                raise ValueError(control)
            out[u] = q
    else:
        for u, where in [
            ("text", list(range(4, 12))),
            ("A", list(range(8, 12))),
            ("V", list(range(4, 8))),
        ] + [(u, [4 + 2 * i, 5 + 2 * i]) for i, u in enumerate(AX)]:
            if mode == "parallel":
                q = shallow(p)
                q["W2"][:, where] = 0.0
            else:
                q = ad.replace(p, undo, where)
            out[u] = q
    return out


def branch_state(net, h, av, p):
    x = n.as32(h, net)
    w, b, u, z = (p[k].to(x) for k in ("W1", "b1", "W2", "avRows"))
    y = n.F.linear(x, w, b) + n.as32(av, net) @ z.T
    return n.residual(net, x) + n.F.gelu(y) @ u.T


def calibrate(a, mode):
    net, M, ix = a.net, a.M, a.ix
    s = n.centerall("host", len(a.tr["y"]))
    h = a.ft["pre"][s]
    av = pe.extra(part(a.tr, s), "tav")
    patches = actions(M, mode, net)
    state = branch_state if mode == "parallel" else fc.installed_states
    x = torch.cat([state(net, h, av, patches[key]) for key in ("text", "full")])
    if x.shape[-1] == 768:
        A = fc.probes(net, ix, M, x)
    else:
        from extend3 import smallprobes

        A = smallprobes(net, ix, M, x)
    N = len(A)
    V = M["V"]
    U = np.mean(A, 0).T
    H = A.reshape(-1, V.shape[0])
    G = H.T @ H / N
    K = U.T @ V
    assert np.linalg.cond(K) < 100
    lam = 0.001 / np.sum(V * V)
    t0 = G.copy()
    t0.flat[:: V.shape[0] + 1] += lam
    solutions = dict(
        initial=V,
        mean=V @ np.linalg.inv(K),
        ridge=solve(t0, U + lam * V, assume_a="pos"),
    )
    diag = {}
    for name, v in solutions.items():
        E = A @ v - np.eye(2)
        r = np.sum(E * E) / N
        diag[name] = dict(
            mean=U.T @ v,
            mse=r,
            objective=r + lam * np.sum((v - V) ** 2),
            norm=np.linalg.norm(v),
        )
    assert diag["ridge"]["objective"] <= diag["initial"]["objective"] + 1e-10
    record = dict(
        gram=G,
        cross=U,
        ridge=np.array(lam),
        probe_idx=a.tr["idx"][s],
        mean_solution=solutions["mean"],
        regularized_solution=solutions["ridge"],
    )
    return (
        solutions,
        record,
        dict(
            N=N,
            probes=2 * N * V.shape[0],
            penalty=lam,
            condition=float(np.linalg.cond(K)),
            states=digest(x.cpu().numpy()),
            results=diag,
        ),
    )


def external(a, offset=0):
    M, z, h = a.M, a.te, a.fe
    B = M["B"]
    assert np.allclose(B, BASIS)
    F = pe.pick(M, "tav", "tav")
    t = n.ev(h["pre"], F["t"]) + np.array([0.0, offset, 0.0])
    A = n.ev(z["a"], F["a"])
    V = n.ev(z["v"], F["v"])
    Z = t + A + V
    out = dict(text=t, A=t + A, V=t + V)
    for i, u in enumerate(["full"] + AX):
        values = []
        for m in ("none", "a", "v"):
            v = A[None, :, :] if m != "a" else A[a.order]
            w = V[None, :, :] if m != "v" else V[a.order]
            v = v @ B
            w = w @ B
            if i in [1, 2]:
                v[:, :, i - 1] = 0
            if i in [3, 4]:
                w[:, :, i - 3] = 0
            values.append((t[None, :, :] @ B + v + w) @ B.T)
        out[u] = np.concatenate(values)
    assert np.max(abs((out["full"][0] - Z) @ B)) < 1e-11 and np.array_equal(
        Z.argmax(1), out["full"][0].argmax(1)
    )
    return out


def logits(a, p, m="dedicated", h=None, av=None):
    h = a.fe["pre"] if h is None else h
    av = pe.extra(a.te, "tav") if av is None else av
    if m != "parallel":
        return ad.run_patch(a.net, a.ix, h, p, av)
    L = n.modules(a.net)[-1]
    return np.concatenate(
        [
            n.lm(
                a.net, L(branch_state(a.net, h[j : j + 512], av[j : j + 512], p)), a.ix
            )
            .cpu()
            .numpy()
            for j in range(0, len(h), 512)
        ]
    )


def all_scores(a, ops, mode):
    net, ix = a.net, a.ix
    h = a.fe["pre"]
    z = a.te
    av = pe.extra(z, "tav")
    ret = {}
    for k, p in ops.items():
        if k in ("A", "V", "text"):
            ret[k] = logits(a, p, mode)
            continue
        if mode != "parallel":
            full, w = fc.responses(net, ix, h, z, "tav", a.order, p)
            ret[k] = np.concatenate([full[None], w["A"], w["V"]])
        else:
            blocks = [logits(a, p, mode)]
            for m in ("a", "v"):
                for o in a.order:
                    z2 = dict(z)
                    z2[m] = z[m][o]
                    blocks.append(logits(a, p, mode, av=pe.extra(z2, "tav")))
            ret[k] = np.stack(blocks)
    return ret


def check_legacy(a, name, out):
    key = a.key
    if (
        name.count("_") == 1
        and name.startswith("dedicated_")
        and name.split("_")[1] in ("initial", "mean", "ridge")
    ):
        title = name.split("_")[1]
        ref = load(
            D
            / "columns"
            / (key + "_original")
            / (("original" if title == "initial" else title) + ".npz")
        )
        pairs = [("full", "full")] + [(u, u) for u in AX]
        assert np.array_equal(out["text"], ref["text"])
    elif name in ("compact_initial", "whole_initial"):
        ref = load(D / "isolation" / a.tag / "responses_0.npz")
        pairs = [("full", "shared")] + [
            (u, ("project_" + u if name.startswith("compact") else "both_" + u[1]))
            for u in AX
        ]
    elif name == "external":
        ref = load(D / "address" / a.tag / "fused.npz")
        assert np.max(abs((out["full"][0] - ref["EAV"]) @ BASIS)) < 1.0e-9
        return 0.0
    elif name == "dedicated_initial_bias":
        ref = load(D / "bias" / a.tag / "scores.npz")
        assert np.array_equal(out["full"][0], ref["Iq"])
        return 0.0
    else:
        return None
    comparisons = []
    for u, v in pairs:
        x = np.concatenate([ref[v][None], ref[v + "__A"], ref[v + "__V"]])
        comparisons.append(float(np.abs(out[u] - x).max()))
        assert np.array_equal(x, out[u]), (name, u, comparisons[-1])
    return max(comparisons)


def vectors(a):
    solutions = {}
    meta = {}
    key = a.key
    if a.transfer:
        for mode in ("dedicated", "compact", "parallel"):
            solutions[mode] = load(P3 / "meld" / ("directions_" + mode + ".npz"))
        return solutions, dict(transport="meld", solves=0, queries=0)
    probe = None
    for mode in ("dedicated", "compact", "parallel"):
        start = sec()
        v, mom, diag = calibrate(a, mode)
        print(key, "calibrated", mode, round(sec() - start, 3), "sec", flush=True)
        if probe is None:
            probe = mom["probe_idx"]
        assert np.array_equal(mom["probe_idx"], probe)
        if a.legacy and mode == "dedicated":
            old = load(D / "columns" / (key + "_original") / "moments.npz")
            delta = {k: float(np.max(np.abs(mom[k] - old[k]))) for k in mom}
            assert max(delta.values()) < 1.0e-8, delta
            diag.update(R2_diff=delta)
        save(P3 / key / ("directions_" + mode + ".npz"), **v)
        save(P3 / key / ("moments_" + mode + ".npz"), **mom)
        solutions[mode] = v
        meta[mode] = diag
    assert len({(x["probes"], x["penalty"]) for x in meta.values()}) == 1
    return solutions, meta


def branch_check(a, p):
    ix, net = a.ix, a.net
    idx = np.linspace(0, len(a.te["y"]) - 1, 8, dtype=int)
    out = np.zeros((8, 3), "f4")
    I, O, L = n.modules(net)
    w, b, z, u = (p[k].cuda() for k in ("W1", "b1", "W2", "avRows"))
    for ii, x, mask, pos in n.enc(a.t, a.te["text"][idx], a.lang, 0, bs=8):
        av = n.as32(pe.extra(part(a.te, idx[ii]), "tav"), net)
        saved = []

        def stash(m, args, o):
            saved.append(args[0])

        def plus(m, args, o):
            h = saved[0]
            y = n.F.linear(h, w, b)
            y[pos] += av @ u.T
            return o + n.F.gelu(y) @ z.T

        one = I.register_forward_hook(stash)
        two = O.register_forward_hook(plus)
        try:
            out[ii] = (
                net(input_ids=x, attention_mask=mask).logits[pos][:, ix].cpu().numpy()
            )
        finally:
            one.remove()
            two.remove()
    return idx, out


def compare_on_raw(a, name, mode, ops, values):
    diag = {}
    data = {}
    for op in ("full", "VP"):
        p = ops[op]
        if mode == "parallel":
            index, actual = branch_check(a, p)
        else:
            with n.written(a.net, p):
                index, actual = pe.direct(
                    a.net, a.t, a.lang, a.ix, a.te, p, pe.extra(a.te, "tav"), 8
                )
        comp = values[op][0, index]
        err = float(np.max(abs(actual - comp)))
        assert err < 0.005, (name, op, err)
        diag[op] = dict(
            max_diff=err,
            label_differences=int((actual.argmax(1) != comp.argmax(1)).sum()),
            n=len(index),
        )
        data.update(index=index, **{op: actual})
    save(D3 / a.key / "fullchecks" / (name + ".npz"), **data)
    return diag


@torch.inference_mode()
def go(key):
    print("start", key, time.asctime(), flush=True)
    a = inputs(key)
    meta = dict(
        key=key,
        state=a.state,
        hardware=hardware(),
        offset=a.offset,
        token_ids=a.ix,
        words=n.WORDS[a.lang],
        prompt=n.PROMPTS[a.lang][0],
        train=len(a.tr["y"]) if not a.transfer else 0,
        test=len(a.te["y"]),
        movable=int(a.ok.sum()),
        sources=len(np.unique(a.te["group"])),
        transfer=a.transfer,
    )
    z = a.te
    storage = P3 / key
    save(storage / "rule.npz", **a.M)
    undo = pe.persist(storage, "undo", pe.backup(a.net, a.M["slots"]))
    gate = n.ev(a.fe["pre"], a.M["G"])
    fields = {
        k: v
        for k, v in z.items()
        if k
        in (
            "idx",
            "group",
            "block",
            "y",
            "humanT",
            "humanA",
            "humanV",
            "new",
            "regTie",
            "humanATie",
            "humanVTie",
            "quality",
        )
    }
    save(
        ofile(key, "meta"),
        **fields,
        order=a.order,
        movable=a.ok,
        shuffle=a.shuffle,
        gate=gate
    )
    sol, solmeta = vectors(a)
    meta["calibration"] = solmeta
    records = {}
    for bias in (False, True):
        name = "external" + ("_bias" if bias else "")
        out = external(a, a.offset if bias else 0)
        if a.legacy:
            check_legacy(a, name, out)
        save(ofile(key, name), **out)
        records[name] = dict(implementation="external", units="external", offset=bias)
    for mode in ("dedicated", "compact", "parallel"):
        for case in (
            ("initial", "mean", "ridge", "shared")
            if mode != "parallel"
            else ("initial", "mean", "ridge")
        ):
            if case == "shared":
                v = sol["compact" if mode == "dedicated" else "dedicated"]["ridge"]
            else:
                v = sol[mode][case]
            M = dict(a.M, V=v)
            controls = ["normal"]
            if mode == "compact" and case in ("initial", "ridge"):
                controls += ["whole", "no_bias"]
            for control in controls:
                for bias in (
                    [False, True]
                    if control == "normal" and case in ("initial", "ridge")
                    else [False]
                ):
                    name = (
                        (mode if control == "normal" else control)
                        + "_"
                        + case
                        + ("_bias" if bias else "")
                    )
                    start = sec()
                    ops = actions(M, mode, a.net, control, a.offset if bias else 0)
                    for op, p in ops.items():
                        if control == "normal" or op in AX:
                            pe.persist(storage / name, op, p)
                    out = all_scores(a, ops, mode)
                    raw = compare_on_raw(a, name, mode, ops, out)
                    delta = check_legacy(a, name, out) if a.legacy else None
                    if a.transfer:
                        for op in ops:
                            if control == "normal" or op in AX:
                                prev = load_file(
                                    str(P3 / "meld" / name / (op + ".safetensors"))
                                )
                                assert all(
                                    torch.equal(v, prev[k]) for k, v in ops[op].items()
                                ), (name, op)
                    save(ofile(key, name), **out)
                    assert pe.is_back(a.net, undo)
                    records[name] = dict(
                        implementation=mode,
                        calibration=case,
                        control=control,
                        offset=bias,
                        R2_maxabs=delta,
                        checks=raw,
                    )
                    print(
                        key,
                        name,
                        round(sec() - start, 3),
                        raw["full"]["max_diff"],
                        delta,
                        flush=True,
                    )
    assert parameter_sha(a.net) == a.state
    dump(
        D3 / key / "matched.json",
        dict(**meta, variants=records, original_restored=True),
    )
    print("verified", key, len(records), flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        go(key)
