"""Matched P0 baselines and trained-column controls. Inputs and all writes stay on the host."""

from lib5 import *
import torch, matched3 as m, engineering as eg, build3 as b3
from safetensors.torch import save_file, load_file
import gc


def data(key):
    if key in ("sims2", "meld"):
        a = m.inputs(key)
    elif key == "mosei":
        net, t, lang, ix = m.pe.prepare(key)
        z, h = m.pe.data_for(key, 3, "open", "standard")
        ii = z["split"] == "train"
        jj = z["split"] == "test"
        tr, te = part(z, ii), part(z, jj)
        ft, fe = part(h, ii), part(h, jj)
        tag = "mosei3_standard_test"
        base = m.parameter_sha(net)
        assert base == read(D / "inputs/mosei_open_encoder.json")["sha256_state"]
        M = load(P / "address" / tag / "0/fused/coeff.npz")
        test = data5(key, "test")
        a = SimpleNamespace(
            net=net,
            t=t,
            lang=lang,
            ix=ix,
            state=base,
            key=key,
            tag=tag,
            tr=tr,
            te=te,
            ft=ft,
            fe=fe,
            M=M,
            order=test["order"],
            ok=test["movable"],
        )
    else:
        raise ValueError(key)
    for tag, q in [("train", a.tr), ("test", a.te)]:
        check = data5(key, tag)
        for k in ("idx", "group", "y", "block"):
            assert np.array_equal(q[k], check[k])
        if tag == "test":
            assert np.array_equal(a.order, check["order"]) and np.array_equal(
                a.ok, check["movable"]
            )
    assert np.allclose(a.M["B"], BASIS)
    assert not torch.is_grad_enabled()
    return a


def store_patch(file, p):
    file.parent.mkdir(parents=True, exist_ok=True)
    if not file.is_file():
        save_file({k: v.contiguous().cpu() for k, v in p.items()}, str(file))
    saved = load_file(str(file))
    assert set(p) == set(saved) and all(
        torch.equal(v.cpu(), saved[k]) for k, v in p.items()
    )
    return file.stat().st_size


def patchset(a, mode, root):
    V, rec, details = m.calibrate(a, mode)
    M = dict(a.M, V=V["ridge"])
    q = m.actions(M, mode, a.net)
    for op, p in q.items():
        store_patch(root / (op + ".safetensors"), p)
    save(root / "calibration.npz", **rec)
    record(root / "condition.json", details)
    return q


def rawcheck(a, ops, values, mode, folder, count=64):
    tests = []
    arr = {}
    for name, p in ops.items():
        if name not in ["text", "full"] + AX:
            continue
        if mode == "parallel":
            idx, out = m.branch_check(a, p)
        else:
            with m.n.written(a.net, p):
                idx, out = m.pe.direct(
                    a.net, a.t, a.lang, a.ix, a.te, p, m.pe.extra(a.te, "tav"), count
                )
        ref = values[name]
        want = (ref[0] if ref.ndim == 3 else ref)[idx]
        tests.append(
            dict(
                dataset=a.key,
                method=mode,
                action=name,
                n=len(idx),
                differences=int(np.sum(pred(want) != pred(out))),
                max_abs=float(abs(want - out).max()),
            )
        )
        assert tests[-1]["max_abs"] < 0.005, tests[-1]
        arr.update(idx=idx, **{name: out})
    save(folder / (mode + "_native.npz"), **arr)
    return tests


def compute(a, mode):
    root = PATCH / "program" / a.key
    res = OUT / "program" / a.key
    prev = a.key in ("sims2", "meld")
    if mode == "external":
        M = m.external(a)
        if prev:
            old = load(ofile(a.key, "external"))
            assert all(np.allclose(M[k], x, rtol=0, atol=1e-12) for k, x in old.items())
            M = old
        return None, M
    if prev:
        src = P3 / a.key / (mode + "_ridge")
        ops = {
            k: load_file(str(src / (k + ".safetensors")))
            for k in ["text", "A", "V", "full"] + AX
        }
        raw = load(ofile(a.key, mode + "_ridge"))
        for k in ("full", "text", "VP"):
            score = m.logits(a, ops[k], mode)
            ref = raw[k] if raw[k].ndim == 2 else raw[k][0]
            assert np.array_equal(score, ref)
    else:
        ops = patchset(a, mode, root / mode)
        raw = m.all_scores(a, ops, mode)
    return ops, raw


def run_program(a):
    key = a.key
    res = OUT / "program" / key
    rows = []
    stats = []
    opsbank = {}
    values = {}
    for k in ["external", "dedicated", "compact", "parallel"]:
        ops, raw = compute(a, k)
        if ops is not None:
            rows.extend(rawcheck(a, ops, raw, k, res))
            opsbank[k] = ops
        vals = units(raw, k)
        values[k] = vals
        save(res / (k + ".npz"), **vals)
        q = quick(a.te["y"], vals["full"][0])
        qt = quick(a.te["y"], vals["text"])
        stats.append(
            dict(dataset=key, mode=k, **q, text_f1=qt["f1"], text_acc=qt["acc"])
        )
        print(key, k, len(a.te["y"]), q["f1"], q["acc"], qt["f1"], qt["acc"])
    assert m.parameter_sha(a.net) == a.state
    tab5(key + "/program_checks", rows)
    tab5(key + "/programs", stats)
    return opsbank, values


def eraser(X, y):
    # Rank-one LEACE on TRAIN-STANDARDIZED X. P = I - C (C' Sigma+ C)^-1 C' Sigma+.
    # Store factors, never reuse test distributions. y is one real scalar.
    X = X.astype(float)
    mu, sd = norm5(X)
    H = (X - mu) / sd
    yc = y.astype(float) - np.mean(y)
    C = H.T @ yc / len(H)
    ev, U = np.linalg.eigh(H.T @ H / len(H))
    keep = ev > max(ev.max() * 1e-10, 1e-15)
    q = U[:, keep] @ ((U[:, keep].T @ C) / ev[keep])
    denom = float(C @ q)
    assert denom > 1.0e-12, denom
    w = q / denom
    err = np.linalg.norm((H - (H @ w)[:, None] * C).T @ yc / len(H)) / np.linalg.norm(C)
    assert abs(w @ C - 1) < 1e-9 and err < 1e-8
    return dict(mu=mu, sd=sd, read=w, write=C), dict(
        d=len(mu),
        rank=int(keep.sum()),
        cutoff=float(ev.max() * 1e-10),
        relative_train_covariance=err,
        concept_variance=yc.var(),
        removed_variance=denom,
    )


def transform(X, p):
    h = (X.astype(float) - p["mu"]) / p["sd"]
    return X.astype(float) - np.outer(h @ p["read"], p["write"] * p["sd"])


def leace(a, patch, values):
    key = a.key
    res = OUT / "erasure" / key
    records = []
    weights = {}
    for concept in ("score", "label"):
        dd = {}
        ext = {}
        base = values["dedicated"]["full"]
        for j, u in enumerate(AX):
            ch = "a" if j < 2 else "v"
            train = a.tr[ch]
            label = (np.eye(3)[a.tr["y"]] @ BASIS)[:, j % 2]
            t = m.n.ev(train, a.M[ch]) @ BASIS[:, j % 2] * 0.5
            z = t if concept == "score" else label
            begin = time.perf_counter()
            p, diag = eraser(train, z)
            dt = time.perf_counter() - begin
            weights.update({concept + "_" + u + "_" + k: v for k, v in p.items()})
            te = dict(a.te)
            te[ch] = transform(te[ch], p)
            v, alt = m.fc.responses(a.net, a.ix, a.fe["pre"], te, "tav", a.order, patch)
            dd[u] = np.concatenate([v[None], alt["A"], alt["V"]]).astype(float) / 4
            # The complete external forward pass with projected inputs; no deletion of a second term.
            ext[u] = m.external(SimpleNamespace(**{**vars(a), "te": te}))["full"]
            rr = te[ch]
            raw = a.te[ch]
            out = m.n.ev(rr, a.M[ch]) @ BASIS[:, j % 2] * 0.5
            x = m.n.ev(raw, a.M[ch]) @ BASIS[:, j % 2] * 0.5
            records.append(
                dict(
                    dataset=key,
                    concept=concept,
                    action=u,
                    **diag,
                    fit_s=dt,
                    pre_sd=x.std(),
                    post_sd=out.std(),
                    change_rms=np.sqrt(((rr - raw) ** 2).mean()),
                    intercept=t.mean(),
                    storage_B=sum(z.nbytes for z in p.values())
                )
            )
        save(res / (concept + ".npz"), **dd)
        save(res / ("ext_" + concept + ".npz"), **ext)
    save(PATCH / "erasure" / key / "maps.npz", **weights)
    tab5(key + "/erasure", records)
    print(
        key,
        "concepts fitted",
        max(x["relative_train_covariance"] for x in records),
        now(),
    )


def profile(a, ops):
    root = PATCH / "packages" / a.key
    rows = []
    traces = []
    # Repeat R3 construction in a new destination. Count persistent weights plus stored rollback.
    for i in range(8):
        for mode in np.random.default_rng(753 + i).permutation(
            ["external", "compact", "parallel", "dedicated"]
        ):
            torch.cuda.reset_peak_memory_stats()
            loaded = torch.cuda.memory_allocated()
            start = sec()
            if mode == "external":
                M = eg.external(a.tr, a.ft, "tav")
                initial = sec()
                p = b3.ext(M)
                cal = sec()
            else:
                m0, _ = m.pe.fit_components(a.net, a.t, a.lang, 3, a.tr, a.ft, "tav")
                M = m.ad.routed_mat(m0, a.net, a.tr, a.ft, 3, "tav")
                initial = sec()
                V, _, _ = m.calibrate(SimpleNamespace(**{**vars(a), "M": M}), mode)
                cal = sec()
                p = m.projection(dict(M, V=V["ridge"]), mode)
            x, b = b3.packed(a, p, mode)
            with (
                m.n.written(a.net, p)
                if mode in ["compact", "dedicated"]
                else m.nullcontext()
            ):
                size = eg.pack(x)
                undo = eg.pack(b) if b else 0
            end = sec()
            peak = torch.cuda.max_memory_allocated()
            for key in "tav":
                assert np.allclose(M[key], a.M[key], rtol=0, atol=1.0e-9)
            if mode != "external":
                for k, val in p.items():
                    assert torch.equal(ops[mode]["full"][k], val), (mode, k)
            if i == 0:
                assert size == store_patch(root / (mode + ".safetensors"), x)
                if b:
                    assert undo == store_patch(root / (mode + "_undo.safetensors"), b)
            traces.append(
                dict(
                    dataset=a.key,
                    method=mode,
                    trial=i,
                    fit_s=initial - start,
                    cal_s=cal - initial,
                    pack_s=end - cal,
                    build_s=end - start,
                    initial_MiB=loaded / 2**20,
                    extra_MiB=(peak - loaded) / 2**20,
                    peak_MiB=peak / 2**20,
                    payload_B=size,
                    undo_B=undo,
                )
            )
    for mode in ["external", "compact", "parallel", "dedicated"]:
        ts = [r for r in traces if r["trial"] and r["method"] == mode]
        x = dict(dataset=a.key, method=mode, n=len(a.tr["idx"]), backward=0)
        for metric in list(ts[0])[3:]:
            vals = np.percentile([r[metric] for r in ts], [25, 50, 75])
            x.update(dict(zip((metric + "_q1", metric, metric + "_q3"), vals)))
        rows.append(x)
    tab5(a.key + "/cost_traces", traces)
    tab5(a.key + "/cost", rows)
    # Text pass from the same raw transcripts. Excludes base-model loading and audiovisual extraction.
    ft = []
    n = m.n
    for s in range(4):
        torch.cuda.reset_peak_memory_stats()
        start = sec()
        pre = n.feats(a.net, a.t, a.lang, a.tr["text"], temp=0, features=True, bs=64)
        elapsed = sec() - start
        ft.append(
            dict(
                dataset=a.key,
                trial=s,
                n=len(a.tr["idx"]),
                extract_s=elapsed,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                max_pre_error=float(np.max(abs(pre["pre"] - a.ft["pre"]))),
                argmax_changes=int((pred(pre["logits"]) != pred(a.ft["logits"])).sum()),
            )
        )
        del pre
    tab5(a.key + "/text_cost", ft)
    print(
        a.key,
        "profiles",
        [(r["method"], round(float(r["build_s"]), 4)) for r in rows],
        now(),
    )


@torch.inference_mode()
def run(key, steps):
    eg.guards()
    a = data(key)
    ops, values = run_program(a)
    if "erasure" in steps:
        leace(a, ops["dedicated"]["full"], values)
    if "timing" in steps:
        profile(a, ops)
    assert m.parameter_sha(a.net) == a.state
    print(key, "original restored", now())


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or ["erasure", "timing"])
