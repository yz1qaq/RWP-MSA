"""Independent full-network replay, tensor-precision audit and post-hoc score-scale sweep."""

from qwen_program5 import *
import gc

QD = OUT / "qwen_diagnostics"


def sha_model(net):
    h = hashlib.sha256()
    for name, p in net.named_parameters():
        assert p.dtype == torch.bfloat16 and not p.requires_grad
        h.update(name.encode("utf8"))
        for b in p.detach().reshape(-1).split(2**23):
            h.update(b.view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def check_protocol():
    for l in (F5 / "protocol/precision.lock").read_text().splitlines()[1:]:
        code, name = l.split()
        assert sha(F5 / name) == code


def factorpatch(M, source, scale):
    q = {k: v.clone() for k, v in source.items()}
    for j in range(6):
        group = j // 2
        axis = j % 2
        if group == 0:
            spec = scale * M["t"] @ BASIS[:, axis] - M["compensation"][:, axis]
            gate = spec[:-1] + spec[-1] * M["carrier"]
        else:
            ch = "a" if group == 1 else "v"
            spec = 0.5 * scale * M[ch] @ BASIS[:, axis]
            gate = spec[-1] * M["carrier"]
            q["side"][2 * j : 2 * j + 2] *= scale / 4
        for idx, sign in [(j * 2, 1), (j * 2 + 1, -1)]:
            q["gate"][idx] = torch.as_tensor(sign * gate)
    if scale == 4:
        assert all(torch.equal(t, q[k]) for k, t in source.items())
    return q


def set_dtype(net, mlp, norm):
    net.model.layers[-1].mlp.to(dtype=mlp)
    net.model.norm.to(dtype=norm)


def measure(z, ext, scores, scale, name, arm, extra=None):
    q = {k: v.astype("f8") / scale for k, v in scores.items()}
    t = ext["full"]
    f = q["full"][0]
    y = z.z["y"]
    group = z.z["group"]
    ok = z.z["movable"]
    ideal = {a: f - (t - ext[a]) for a in AX}
    ef = diagnostic(q, y, ok, q["full"], ideal)
    tag = dict(mode=name, arm=arm, scale=scale, n=len(y), movable=ok.sum())
    rec = dict(
        **tag,
        max_E=max(r["E"] for r in ef.values()),
        vp_E=ef["VP"]["E"],
        gaps=sum(r["disagreements"] for r in ef.values()),
        denominator=4 * len(y),
        gap=np.mean([r["gap"] for r in ef.values()]),
        ext_disagreement=100 * np.mean(pred(t) != pred(f)),
        score_rms=np.sqrt(np.mean(((f - t) @ BASIS) ** 2)),
        **quick(y, f),
        **{"text_" + k: v for k, v in quick(y, q["text"]).items()}
    )
    if extra is not None:
        rec.update(extra)
    by, W = draw5(group, "qwen5/base")
    a, b, _ = per_metrics(by, W, y, pred(f))
    c, d, _ = per_metrics(by, W, y, pred(q["text"]))
    for k in ("f1", "acc"):
        rec.update(bounds("gain_" + k, a[k] - c[k], b[k] - d[k]))
    miss = np.stack([pred(q[k][0]) != pred(ideal[k]) for k in AX], axis=1).mean(1) * 100
    rec.update(bounds("gap", rec["gap"], weightmean(W, by, miss)))
    by, W = draw5(group[ok], "qwen5/paired")
    base = dresp(q["full"])
    u = W @ grouptotal(by, np.mean(base[:, ok] ** 2, axis=0))
    rr = []
    for j, k in enumerate(AX):
        yb = dresp(q[k])
        de = yb - base
        de[..., j] = yb[..., j]
        v = W @ grouptotal(by, np.mean(de[:, ok] ** 2, axis=0))
        e = 100 * np.sqrt(v / u).max(1)
        rr.append(e)
        ef[k].update(bounds("E", ef[k]["E"], e))
    rec.update(bounds("max_E", rec["max_E"], np.max(rr, axis=0)))
    print(
        name,
        arm,
        scale,
        "E",
        round(rec["max_E"], 5),
        "miss",
        rec["gaps"],
        "F1",
        round(rec["f1"], 2),
        "acc",
        round(rec["acc"], 2),
        now(),
    )
    return rec, [dict(**tag, **r) for r in ef.values()]


def timed_scores(net, z, src, orig, scale, stage, M):
    # A common sequence of increasingly low-precision stages. Compute each target in fixed 256-clip batches.
    b = torch.bfloat16
    f = torch.float32
    m_dtype = f if stage in ["fp32last", "parameters"] else b
    n_dtype = b if stage in ["norm", "bf16"] else f
    set_dtype(net, m_dtype, n_dtype)
    Q = factorpatch(M, src, scale)
    if stage == "parameters":
        for k in ["gate", "up", "down"]:
            Q[k] = Q[k].to(b).float()
    final = {}
    rstats = []
    for act in ["text", "full"] + AX:
        p = change(Q, orig, act)
        write5(net, p)
        results = []
        idx = p["slots"].tolist()
        ff = net.model.layers[-1].mlp
        for j, a in enumerate(versions(z, act)):
            v = []
            for i in batch5(len(z.x), 256):
                h = dev(z.x[i], m_dtype)
                r = dev(z.r[i], m_dtype)
                g = ff.gate_proj(h)
                up = ff.up_proj(h)
                g[:, idx] += fn.linear(dev(a[i]), dev(p["side"]), dev(p["bias"])).to(g)
                up[:, idx] += dev(p["up_bias"], m_dtype)
                s = ff.down_proj(ff.act_fn(g) * up)
                x = s.float() + r.float() if stage == "projection" else s + r
                if act == "full" and j == 0:
                    rstats.append(convert(x.float().square().mean(1).sqrt()))
                lo = logits(net, x, stage)
                v.append(convert(lo))
            results.append(np.vstack(v))
        final[act] = results[0] if act == "text" else np.stack(results)
    write5(net, orig)
    rms = np.concatenate(rstats)
    extra = dict(
        output_rms_mean=rms.mean(),
        output_rms_sd=rms.std(),
        relative_norm_error=np.sqrt(np.mean((M["c"] / rms - 1) ** 2)),
    )
    if scale == 4 and stage in PRECISION:
        ref = load(QOUT / "projected" / (stage + ".npz"))
        assert all(np.array_equal(v, ref[k]) for k, v in final.items())
    save(QD / "scale" / stage / (str(scale) + ".npz"), **final, normalizer=rms)
    return final, extra


def precision(net, z, M, ext, orig):
    src = load_file(str(QP / "projected.safetensors"))
    summary = []
    details = []
    for stage in ["fp32last", "parameters", "projection", "residual", "norm", "bf16"]:
        for scale in ([4, 2, 8, 16, 32, 64, 128] if stage in PRECISION else [4]):
            q, r = timed_scores(net, z, src, orig, scale, stage, M)
            u, v = measure(z, ext, q, scale, "projected", stage, r)
            summary.append(u)
            details += v
            if stage == "fp32last" and scale == 4:
                q1 = {k: convert(dev(v, torch.bfloat16)) for k, v in q.items()}
                save(QD / "scale/rounded/4.npz", **q1)
                u, v = measure(z, ext, q1, scale, "projected", "rounded", r)
                summary.append(u)
                details += v
    tab5("qwen_stages", summary)
    tab5("qwen_effects", details)


def shape_scores(net, z, act, p, prec, batches):
    # Reconstruct the exact final token computation at the native padded shape. Other positions are immaterial
    # after the final self-attention block. Repeat the three pointwise linears at their original shapes.
    write5(net, p)
    ff = net.model.layers[-1].mlp
    dtype = ff.gate_proj.weight.dtype
    slots = p["slots"].tolist()
    programs = versions(z, act) if act not in ("text", "rollback") else z.av[None]
    logits_all = np.empty((len(programs), len(z.x), 3), "f4")
    for i in batches:
        _, _, pos = batch5q(z.t["tokens"], z.t["length"], i)
        length = int(z.t["length"][i].max())
        size = len(i)
        h = torch.zeros((size, length, 4096), dtype=dtype, device="cuda")
        h[pos] = dev(z.x[i], dtype)
        r = dev(z.r[i], dtype)
        gate0 = ff.gate_proj(h)[pos]
        up = ff.up_proj(h)[pos]
        up[:, slots] += dev(p["up_bias"], dtype)
        payload = dev(p["side"])
        intercept = dev(p["bias"])
        # Retain vector shapes even at the final, short minibatch. The LM projection is positionwise.
        buf = h.new_zeros((size, length, ff.down_proj.in_features))
        results = []
        for av in programs[:, i]:
            gate = gate0.clone()
            gate[:, slots] += fn.linear(dev(av), payload, intercept).to(gate)
            buf[pos] = ff.act_fn(gate) * up
            residual = ff.down_proj(buf)[pos] + r
            results.append(logits(net, residual, prec))
        logits_all[:, i] = convert(torch.stack(results))
    return logits_all[0] if act in ("text", "rollback") else logits_all


def lengths(net, z, M, ext, orig):
    by = qbatches(z.t["length"])
    subset = [by[j] for j in np.linspace(0, len(by) - 2, 8, dtype=int)]
    summary = []
    details = []
    records = []
    for prec in PRECISION:
        dtype = torch.float32 if prec == "fp32last" else torch.bfloat16
        set_dtype(net, dtype, dtype)
        for mode in MODES:
            patch = load_file(str(QP / (mode + ".safetensors")))
            cached = load(QOUT / mode / (prec + ".npz"))
            shaped = {}
            folder = QD / "native" / mode / prec
            for act in APPLY:
                p = change(patch, orig, act)
                vals = shape_scores(net, z, act, p, prec, by)
                shaped[act] = vals
                saved = cached[act]
                assert saved.shape == vals.shape
                for rep in ([0] if act in ("text", "rollback") else [0, 1, 13]):
                    # Whole test set on the true inputs, and evenly spaced batches for the first A and V replacements.
                    av = versions(z, act)[rep] if rep else z.av
                    alt = SimpleNamespace(**{**vars(z), "av": av})
                    idx, trip, full, gap = nativecheck(
                        net, alt, p, prec, by if rep == 0 else subset
                    )
                    assert gap == 0
                    q1 = (vals if vals.ndim == 2 else vals[rep])[idx]
                    q2 = (saved if saved.ndim == 2 else saved[rep])[idx]

                    def diag(other, tag):
                        return {
                            tag + "_abs": abs(other - full).max(),
                            tag + "_diff": (pred(other) != pred(full)).sum(),
                        }

                    records.append(
                        dict(
                            precision=prec,
                            mode=mode,
                            action=act,
                            order=rep,
                            n=len(idx),
                            prefix_abs=gap,
                            **diag(trip, "three"),
                            **diag(q1, "shaped"),
                            **diag(q2, "fixed"),
                            fixed_shape_max=abs(saved - vals).max(),
                            fixed_shape_diff=(pred(saved) != pred(vals)).sum(),
                            size=np.prod(vals.shape[:-1])
                        )
                    )
                    save(
                        folder / (act + "_" + str(rep) + ".npz"),
                        idx=idx,
                        triplet=trip,
                        vocabulary=full,
                        shaped=q1,
                        fixed=q2,
                    )
                print(mode, prec, act, "replayed", now())
            snap = snapshot(net, orig["slots"].tolist(), z.av.shape[1])
            assert all(torch.equal(v, snap[k]) for k, v in orig.items())
            save(folder / "scores.npz", **shaped)
            rec, eff = measure(z, ext, shaped, 4, mode, "shape_" + prec)
            summary.append(rec)
            details += eff
            fixed, fx = measure(z, ext, cached, 4, mode, "fixed_" + prec)
            summary.append(fixed)
            details += fx
    tab5("qwen_native", records)
    tab5("qwen_shapes", summary)
    tab5("qwen_shape_effects", details)


def verify(net, z, original):
    set_dtype(net, torch.bfloat16, torch.bfloat16)
    write5(net, original)
    u = np.zeros_like(z.t["logits"])
    for i in qbatches(z.t["length"]):
        b = batch5q(z.t["tokens"], z.t["length"], i)
        r, h, lo = geth(net, *b)
        assert np.array_equal(convert(r), z.r[i]) and np.array_equal(convert(h), z.x[i])
        u[i] = convert(lo)
    assert np.array_equal(u, z.t["logits"])
    return sha_model(net)


@torch.inference_mode()
def main():
    qinit()
    check_protocol()
    net = loadmodel()
    z = arrays("test")
    M = load(QP / "coeff.npz")
    digest0 = sha_model(net)
    ext = external(z, M)
    orig = load_file(str(QP / "original.safetensors"))
    assert all(
        torch.equal(x, orig[k])
        for k, x in snapshot(net, M["slot"].tolist(), z.av.shape[1]).items()
    )
    if len(sys.argv) == 1 or "precision" in sys.argv:
        precision(net, z, M, ext, orig)
    if len(sys.argv) == 1 or "native" in sys.argv:
        lengths(net, z, M, ext, orig)
    digest1 = verify(net, z, orig)
    assert digest0 == digest1
    record(
        CHECK / ("qwen_rollback" + "".join("_" + k for k in sys.argv[1:]) + ".json"),
        dict(
            before=digest0,
            after=digest1,
            unchanged=digest0 == digest1,
            unedited_labels_and_logits_exact=len(z.t["logits"]),
            token_forward=True,
            precision="original BF16",
            grad=torch.is_grad_enabled(),
            parameters=sum(x.numel() for x in net.parameters()),
            test_scores=digest(z.t["logits"]),
        ),
    )
    print("exact original reload", digest1, now())


if __name__ == "__main__":
    main()
