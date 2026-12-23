"""Program actual final gate/up/down projections. No generation, gradients or fine-tuning.
The first four slots carry two text contrasts; the next four audio and the last four vision.
For (SiLU(z)-SiLU(-z))*u exactly z*u, the carrier u is a fitted near-one projection
or a supplied constant. Signed sides enter only the last MLP at the final prompt token.
"""

from qwen_cache5 import *
from scipy.linalg import solve
from safetensors.torch import load_file, save_file
from scoring import affine, centerall

MODES = ("projected", "constant")
PRECISION = ("fp32last", "bf16")
APPLY = {
    "full": [],
    "text": list(range(4, 12)),
    **{act: [4 + 2 * j, 5 + 2 * j] for j, act in enumerate(AX)},
    "rollback": list(range(12)),
}


def dev(x, dtype=torch.float32):
    return torch.as_tensor(x, device="cuda", dtype=dtype)


def snapshot(net, indices, da):
    ff = net.model.layers[-1].mlp
    return dict(
        slots=torch.as_tensor(indices, dtype=torch.int64),
        gate=ff.gate_proj.weight[indices].float().cpu().clone(),
        up=ff.up_proj.weight[indices].float().cpu().clone(),
        down=ff.down_proj.weight[:, indices].float().T.cpu().contiguous(),
        side=torch.zeros(len(indices), da),
        bias=torch.zeros(len(indices)),
        up_bias=torch.zeros(len(indices)),
    )


def write5(net, p):
    ff = net.model.layers[-1].mlp
    idx = p["slots"].tolist()
    for layer, k in [
        (ff.gate_proj, "gate"),
        (ff.up_proj, "up"),
        (ff.down_proj, "down"),
    ]:
        v = p[k].to(layer.weight)
        if k == "down":
            layer.weight[:, idx] = v.T
        else:
            layer.weight[idx] = v


def change(p, old, key):
    now = {k: v.clone() for k, v in p.items()}
    mask = APPLY[key]
    if mask:
        for k, v in now.items():
            v[mask] = old[k][mask]
    return now


def arrays(split):
    z = data5("sims2", split)
    t = load(QF / (split + ".npz"))
    assert np.array_equal(t["idx"], z["idx"])
    raw = part(readcache("sims2"), z["idx"])
    assert np.all(z["y"] == np.sign(raw["reg"]) + 1)
    return SimpleNamespace(
        z=z,
        t=t,
        x=t["h"],
        r=t["r"],
        raw=raw,
        av=np.column_stack([raw["a"], raw["v"]]).astype("f4"),
    )


def internal(net, H, R, p, A, precision):
    ff = net.model.layers[-1].mlp
    dtype = ff.up_proj.weight.dtype
    h = dev(H, dtype)
    r = dev(R, dtype)
    g = ff.gate_proj(h)
    u = ff.up_proj(h)
    if p is not None:
        idx = p["slots"].tolist()
        g[:, idx] += fn.linear(dev(A), dev(p["side"]), dev(p["bias"])).to(g)
        u[:, idx] += dev(p["up_bias"], dtype)
    y = r + ff.down_proj(ff.act_fn(g) * u)
    return y


def logits(net, y, precision):
    feat = net.model.norm(y)
    if precision == "bf16":
        # Backend only needs the three vocabulary rows. A complete vocabulary comparison is separate.
        return fn.linear(feat, net.lm_head.weight[QIDS]).float()
    return fn.linear(feat.float(), net.lm_head.weight[QIDS].float())


def mat(x, y, lam=1.0, norm=False):
    w, b = affine(x, y, lam, normalize=norm)
    return np.vstack([w, b])


def ev(x, w):
    return x @ w[:-1] + w[-1]


def train(net):
    assert not torch.is_grad_enabled()
    tr = arrays("train")
    h = tr.x.astype("f8")
    Y = np.eye(3)[tr.z["y"]]
    s = centerall("host", len(h))
    ff = net.model.layers[-1].mlp
    ff.float()
    net.model.norm.float()
    x = dev(h[s])
    strength = (ff.act_fn(ff.gate_proj(x)) * ff.up_proj(x)).square().mean(
        0
    ).sqrt() * ff.down_proj.weight.norm(dim=0)
    slots = strength.argsort()[:12].cpu().numpy()
    old = snapshot(net, slots.tolist(), tr.av.shape[1])
    after = np.concatenate(
        [
            convert(internal(net, tr.x[j], tr.r[j], None, None, "fp32last"))
            for j in batch5(len(h), 128)
        ]
    ).astype("f8")
    rms = np.sqrt((after**2).mean(-1) + net.model.norm.variance_epsilon)
    c = float(rms.mean())
    readout = (convert(net.lm_head.weight[QIDS]).T @ BASIS) * convert(
        net.model.norm.weight
    )[:, None]
    V = c * readout @ np.linalg.inv(readout.T @ readout)
    assert np.max(abs(readout.T @ V / c - np.eye(2))) < 1.0e-10
    base = after @ readout / c
    T = mat(h, Y)
    compensation = mat(h, base, 0.05)
    m = {}
    for ch in "av":
        A = mat(tr.raw[ch], Y, 1.0, True)
        A[-1] -= Y.mean(0)
        m[ch] = A
    match = load(P / "address" / "sims23_standard_test" / "0" / "fused" / "coeff.npz")
    assert max(np.max(abs(m[ch] - match[ch])) for ch in "av") < 1e-10
    carrier = h.T @ solve(
        h @ h.T + 0.001 * np.mean((h * h).sum(1)) * np.eye(len(h)),
        np.ones(len(h)),
        assume_a="pos",
    )
    formula = dict(
        t=T,
        a=m["a"],
        v=m["v"],
        compensation=compensation,
        carrier=carrier,
        V=V,
        readout=readout,
        c=c,
        slot=slots,
        impact=convert(strength)[slots],
        basis=BASIS,
        probe_idx=tr.z["idx"][s],
        scale=4.0,
    )
    save(QP / "coeff.npz", **formula)

    def export(name, tens):
        filename = QP / (name + ".safetensors")
        if filename.is_file():
            check = load_file(filename)
            assert set(check) == set(tens) and all(
                torch.equal(t, check[k]) for k, t in tens.items()
            )
        else:
            save_file({k: t.contiguous() for k, t in tens.items()}, str(filename))
        return sha(filename)

    checks = {"original": export("original", old)}
    for mode in MODES:
        q = {k: torch.zeros_like(v) for k, v in old.items()}
        q["slots"] = old["slots"].clone()
        for j in range(6):
            block = j // 2
            i = j % 2
            if block == 0:
                v = 4 * T @ BASIS[:, i] - compensation[:, i]
                gx = v[:-1].copy()
                intercept = v[-1]
                side = np.zeros(tr.av.shape[1])
            else:
                ch = "a" if block == 1 else "v"
                v = 2 * m[ch] @ BASIS[:, i]
                gx = np.zeros(h.shape[1])
                intercept = v[-1]
                side = np.zeros(tr.av.shape[1])
                begin = 0 if ch == "a" else len(m["a"]) - 1
                side[begin : begin + len(v) - 1] = v[:-1]
            if mode == "projected":
                gx += intercept * carrier
            for sign, t in ((1, 2 * j), (-1, 2 * j + 1)):
                q["gate"][t] = torch.as_tensor(sign * gx)
                q["up"][t] = torch.as_tensor(carrier) if mode == "projected" else 0.0
                q["down"][t] = torch.as_tensor(sign * V[:, i])
                q["side"][t] = torch.as_tensor(sign * side)
                if mode == "constant":
                    q["bias"][t] = sign * intercept
                    q["up_bias"][t] = 1.0
        for k in ("gate", "side", "down", "bias"):
            assert torch.equal(q[k][::2], -q[k][1::2])
        assert torch.equal(q["up"][::2], q["up"][1::2])
        if mode == "projected":
            assert not q["bias"].any() and not q["up_bias"].any()
        checks[mode] = export(mode, q)
    print(
        "parameters locked 1-based",
        slots + 1,
        "mean rms",
        c,
        "training carrier RMS error",
        np.mean((h @ carrier - 1) ** 2) ** 0.5,
        now(),
    )
    if (QP / "locked.json").exists():
        assert read(QP / "locked.json")["patches"] == checks
    else:
        record(
            QP / "locked.json",
            dict(
                time=now(),
                patches=checks,
                coeff_sha=sha(QP / "coeff.npz"),
                n=len(h),
                up_rms_train=np.mean((h @ carrier - 1) ** 2) ** 0.5,
                readout_condition=np.linalg.cond(readout),
                mean_rms=c,
                train_compensation_rmse=np.mean((base - ev(h, compensation)) ** 2)
                ** 0.5,
                checkpoint=sha(QF / "model.json"),
                train=sha(QF / "train.npz"),
                autograd=torch.is_grad_enabled(),
            ),
        )


def external(z, M):
    t = ev(z.x, M["t"]) @ BASIS
    av = [0.5 * ev(z.raw[ch], M[ch]) @ BASIS for ch in "av"]
    out = {"text": t @ BASIS.T}
    for j, key in enumerate(AX + ["full"]):
        w = av[0].copy()
        v = av[1].copy()
        if j < 4:
            (w if j < 2 else v)[:, j % 2] = 0.0
        out[key] = (t + w + v) @ BASIS.T
    return out


def versions(z, key):
    AV = z.av
    if key == "text":
        return AV[None]
    return np.stack(
        [AV]
        + [np.column_stack((z.raw["a"][j], z.raw["v"])) for j in z.z["order"]]
        + [np.column_stack((z.raw["a"], z.raw["v"][j])) for j in z.z["order"]]
    ).astype("f4")


def calc(net, z, A, p, prec):
    write5(net, p)
    y = []
    for j in range(len(A)):
        L = []
        for b in batch5(len(z.x), 256):
            r = internal(net, z.x[b], z.r[b], p, A[j, b], prec)
            L.append(convert(logits(net, r, prec)))
        y.append(np.vstack(L))
    return np.stack(y)


def nativecheck(net, z, p, prec, used):
    write5(net, p)
    ff = net.model.layers[-1].mlp
    ids = p["slots"].tolist()
    rows = []
    vec = []
    full = []
    inter = []
    for i in used:
        x, m, pos = batch5q(z.t["tokens"], z.t["length"], i)
        side = fn.linear(dev(z.av[i]), dev(p["side"]), dev(p["bias"]))

        def gate(module, args, output):
            value = output[pos]
            value[:, ids] += side.to(value)
            output[pos] = value

        def up(module, args, output):
            value = output[pos]
            value[:, ids] += p["up_bias"].to(value)
            output[pos] = value

        def check(module, args, output):
            inter.append(np.max(abs(convert(output[pos]) - z.x[i])))

        handles = [
            ff.gate_proj.register_forward_hook(gate),
            ff.up_proj.register_forward_hook(up),
            net.model.layers[-1].post_attention_layernorm.register_forward_hook(check),
        ]
        if prec == "fp32last":
            handles.append(
                ff.register_forward_pre_hook(lambda mod, args: (args[0].float(),))
            )
        try:
            state = net.model(
                input_ids=x, attention_mask=m, use_cache=False
            ).last_hidden_state[pos]
            U = net.lm_head.weight
            # Project the full vocabulary in chunks at the same precision as the designated readout.
            q = torch.cat(
                [fn.linear(state, matrix.to(state)) for matrix in U.split(8192)], 1
            )
            lo = fn.linear(state, U[QIDS].to(state))
            vec.append(convert(lo))
            full.append(convert(q[:, QIDS]))
            rows.append(i)
        finally:
            for e in handles:
                e.remove()
    return np.concatenate(rows), np.vstack(vec), np.vstack(full), float(max(inter))


def evaluate(net):
    lock = read(QP / "locked.json")
    assert lock["coeff_sha"] == sha(QP / "coeff.npz") and not lock["autograd"]
    M = load(QP / "coeff.npz")
    z = arrays("test")
    external_test = external(z, M)
    save(QOUT / "external.npz", **external_test)
    y = z.z["y"]
    ok = z.z["movable"]
    print("teacher", quick(y, external_test["full"]))
    orig = load_file(str(QP / "original.safetensors"))
    active = M["slot"].tolist()
    chosen = qbatches(z.t["length"])
    # Keep whole, evenly spaced batches so the frozen prefix sees the same shapes as in extraction.
    used = [chosen[i] for i in np.linspace(0, len(chosen) - 2, 8, dtype=int)]
    info = []
    checks = []
    rows = []
    for prec in PRECISION:
        dtype = torch.float32 if prec == "fp32last" else torch.bfloat16
        net.model.layers[-1].mlp.to(dtype=dtype)
        net.model.norm.to(dtype=dtype)
        write5(net, orig)
        current = snapshot(net, active, z.av.shape[1])
        assert all(torch.equal(v, current[k]) for k, v in orig.items())
        base = calc(net, z, z.av[None], orig, prec)[0]
        for mode in MODES:
            src = QP / (mode + ".safetensors")
            assert sha(src) == lock["patches"][mode]
            p = load_file(str(src))
            scores = {}
            for act in APPLY:
                q = change(p, orig, act)
                A = versions(z, act) if act not in ("text", "rollback") else z.av[None]
                values = calc(net, z, A, q, prec)
                if act in ("text", "rollback"):
                    values = values[0]
                scores[act] = values
                idx, triple, full, mx = nativecheck(net, z, q, prec, used)
                ref = (values if values.ndim == 2 else values[0])[idx]
                gap = np.max(abs(ref - full))
                diff = np.count_nonzero(pred(full) != pred(ref))
                checks.append(
                    dict(
                        precision=prec,
                        mode=mode,
                        action=act,
                        n=len(idx),
                        prefix_abs=mx,
                        max_abs_full=gap,
                        different=diff,
                        vocab_difference=np.max(abs(full - triple)),
                        vocab_labels=np.count_nonzero(pred(full) != pred(triple)),
                    )
                )
                save(
                    QOUT / mode / prec / (act + "_native.npz"),
                    idx=idx,
                    triplet=triple,
                    full=full,
                    ref=ref,
                )
            assert np.array_equal(scores["rollback"], base)
            snap = snapshot(net, active, z.av.shape[1])
            assert all(torch.equal(v, snap[k]) for k, v in orig.items())
            save(QOUT / mode / (prec + ".npz"), **scores)
            scaled = {k: v.astype(float) / 4 for k, v in scores.items()}
            ideal = {
                k: scaled["full"][0] - (external_test["full"] - external_test[k])
                for k in AX
            }
            details = diagnostic(scaled, y, ok, scaled["full"], ideal)
            for k, row in details.items():
                rows.append(
                    dict(precision=prec, mode=mode, n=len(y), movable=ok.sum(), **row)
                )
            item = dict(
                precision=prec,
                mode=mode,
                n=len(y),
                movable=ok.sum(),
                carrier_rmse=(
                    np.sqrt(np.mean((z.x @ M["carrier"] - 1) ** 2))
                    if mode == "projected"
                    else 0.0
                ),
                max_E=max(r["E"] for r in details.values()),
                vp_E=details["VP"]["E"],
                gaps=sum(d["disagreements"] for d in details.values()),
                total=4 * len(y),
                external_mismatch=(
                    pred(scores["full"][0]) != pred(external_test["full"])
                ).sum(),
                base_label_difference=np.count_nonzero(
                    pred(base) != pred(z.t["logits"])
                ),
                rollback_difference=np.count_nonzero(
                    pred(scores["rollback"]) != pred(base)
                ),
                **quick(y, scores["full"][0]),
                **{"text_" + k: v for k, v in quick(y, scores["text"]).items()}
            )
            info.append(item)
            print(
                mode,
                prec,
                {
                    k: round(float(item[k]), 5)
                    for k in (
                        "carrier_rmse",
                        "max_E",
                        "vp_E",
                        "gaps",
                        "f1",
                        "acc",
                        "text_f1",
                        "text_acc",
                        "base_label_difference",
                    )
                },
                now(),
            )
    tab5("qwen_decisions", info)
    tab5("qwen_responses", rows)
    tab5("qwen_reload", checks)
    print(
        "reload items",
        sum(q["n"] for q in checks),
        "differences",
        sum(q["different"] for q in checks),
        "prefix abs",
        max(q["prefix_abs"] for q in checks),
    )


if __name__ == "__main__":
    qinit()
    with torch.inference_mode():
        net = loadmodel()
        if len(sys.argv) == 1 or sys.argv[1] == "run":
            train(net)
        evaluate(net)
