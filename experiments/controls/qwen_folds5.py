"""Fixed-fold extension with identical cached prefixes and the original final-layer weights.
This is a held-out evaluation of a new fitted rule in each fold. Use qwen_diagnostics5 for full token checks.
"""

from qwen_program5 import *
from folds5 import *
from safetensors import safe_open
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm
from transformers import AutoConfig


def assemble():
    index = read(QROOT / "model.safetensors.index.json")["weight_map"]
    cfg = AutoConfig.from_pretrained(str(QROOT), local_files_only=True)
    assert cfg.num_hidden_layers == 36 and cfg.model_type == "qwen3"

    def codeword(k):
        with safe_open(str(QROOT / index[k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k).to("cuda")

    with torch.device("meta"):
        ff = Qwen3MLP(cfg)
        norm = Qwen3RMSNorm(4096, eps=cfg.rms_norm_eps)
    ff.load_state_dict(
        {k: codeword("model.layers.35.mlp." + k) for k in ff.state_dict()}, assign=True
    )
    ff.eval().requires_grad_(False)
    norm.load_state_dict({"weight": codeword("model.norm.weight")}, assign=True)
    norm.eval().requires_grad_(False)
    net = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(mlp=ff)], norm=norm),
        lm_head=SimpleNamespace(weight=codeword("lm_head.weight")),
    )
    return net


def change_type(net, prec):
    dtype = torch.float32 if prec == "fp32last" else torch.bfloat16
    net.model.layers[-1].mlp.to(dtype=dtype)
    net.model.norm.to(dtype=dtype)


def derive(net, z, reference):
    ff = net.model.layers[-1].mlp
    change_type(net, "fp32last")
    h = z.x.astype(float)
    r = z.r
    y = np.eye(3)[z.z["y"]]
    sel = centerall("host", len(h))
    x = dev(h[sel])
    impact = (ff.act_fn(ff.gate_proj(x)) * ff.up_proj(x)).square().mean(
        0
    ).sqrt() * ff.down_proj.weight.norm(dim=0)
    slots = impact.argsort()[:12].cpu().numpy()
    old = snapshot(net, slots.tolist(), z.av.shape[1])
    aft = np.vstack(
        [
            convert(internal(net, z.x[i], z.r[i], None, None, "fp32last"))
            for i in batch5(len(h), 128)
        ]
    ).astype(float)
    c = float(np.sqrt((aft**2).mean(-1) + net.model.norm.variance_epsilon).mean())
    D = (convert(net.lm_head.weight[QIDS]).T @ BASIS) * convert(net.model.norm.weight)[
        :, None
    ]
    V = c * D @ np.linalg.inv(D.T @ D)
    assert np.max(abs(D.T @ V / c - np.eye(2))) < 1.0e-10
    base = aft @ D / c
    T = mat(h, y)
    oldhat = mat(h, base, 0.05)
    carrier = h.T @ solve(
        h @ h.T + 0.001 * np.mean((h * h).sum(1)) * np.eye(len(h)),
        np.ones(len(h)),
        assume_a="pos",
    )
    m = {}
    for ch in "av":
        W = mat(z.raw[ch], y, 1.0, True)
        W[-1] -= y.mean(0)
        assert np.max(abs(W - reference[ch])) < 1e-9
        m[ch] = W
    M = dict(
        t=T,
        **m,
        compensation=oldhat,
        carrier=carrier,
        V=V,
        readout=D,
        c=c,
        slot=slots,
        impact=convert(impact)[slots],
        basis=BASIS,
        probe_idx=z.z["idx"][sel],
        scale=4.0
    )
    q = {k: torch.zeros_like(v) for k, v in old.items()}
    q["slots"] = old["slots"].clone()
    for j in range(6):
        arm = j // 2
        i = j % 2
        av = np.zeros(z.av.shape[1])
        if arm == 0:
            vec = 4 * T @ BASIS[:, i] - oldhat[:, i]
            gate = vec[:-1] + vec[-1] * carrier
        else:
            a = "a" if arm == 1 else "v"
            vec = 2 * m[a] @ BASIS[:, i]
            gate = vec[-1] * carrier
            start = 0 if arm == 1 else len(m["a"]) - 1
            av[start : start + len(vec) - 1] = vec[:-1]
        for s, k in [(1, 2 * j), (-1, 2 * j + 1)]:
            q["gate"][k] = torch.as_tensor(s * gate)
            q["up"][k] = torch.as_tensor(carrier)
            q["down"][k] = torch.as_tensor(s * V[:, i])
            q["side"][k] = torch.as_tensor(s * av)
    return M, old, q


def evaluate_one(net, z, M, orig, p, prec):
    change_type(net, prec)
    d = {}
    for key in APPLY:
        v = change(p, orig, key)
        r = calc(
            net,
            z,
            versions(z, key) if key not in ("text", "rollback") else z.av[None],
            v,
            prec,
        )
        d[key] = r[0] if key in ("text", "rollback") else r
    v = snapshot(net, M["slot"].tolist(), z.av.shape[1])
    assert all(torch.equal(v[k], orig[k]) for k in v)
    return d


def reproduce(net):
    ref = load(QP / "coeff.npz")
    M, orig, p = derive(net, arrays("train"), ref)
    exact = {}
    for k in M:
        exact[k] = float(np.max(abs(M[k] - ref[k])))
        assert exact[k] < 1e-9, (k, exact[k])
    for name, tensor in [("projected", p), ("original", orig)]:
        archive = load_file(str(QP / (name + ".safetensors")))
        assert all(torch.equal(val, archive[key]) for key, val in tensor.items())
    z = arrays("test")
    for prec in PRECISION:
        d = evaluate_one(net, z, M, orig, p, prec)
        stored = load(QOUT / "projected" / (prec + ".npz"))
        assert all(np.array_equal(v, stored[k]) for k, v in d.items())
        exact[prec] = True
    record(CHECK / "folds_replication.json", exact)
    print("reference reproduced", now())


def build_z(q):
    x = part(readcache("sims2"), q["idx"])
    return SimpleNamespace(
        z=q,
        x=q["hidden"],
        r=q["residual"],
        raw=x,
        av=np.column_stack([x["a"], x["v"]]).astype("f4"),
    )


def archive(root, name, data):
    root.mkdir(parents=True, exist_ok=True)
    f = root / (name + ".safetensors")
    if not f.exists():
        save_file({k: v.contiguous() for k, v in data.items()}, str(f))
    chk = load_file(str(f))
    assert all(torch.equal(v, chk[k]) for k, v in data.items())
    return sha(f)


@torch.inference_mode()
def main():
    qinit()
    validate_plan()
    net = assemble()
    reproduce(net)
    z = pool("sims2")
    p = [load(QF / (s + ".npz")) for s in SPLITS]
    ids = np.concatenate([q["idx"] for q in p])
    order = ids.argsort()
    assert np.array_equal(z["idx"], ids[order])
    for src, dst in [("h", "hidden"), ("r", "residual")]:
        z[dst] = np.concatenate([q[src] for q in p])[order]
    summary = []
    for i in range(5):
        tr, te = subset("sims2", i, z, False)
        s, r = build_z(tr), build_z(te)
        _, _, ref, _ = pick_fold("sims2", i)
        folder = PATCH / "folds/sims2" / str(i) / "qwen"
        out = OUT / "folds/sims2" / str(i) / "qwen"
        M, orig, prog = derive(net, s, load(ref / "rule.npz"))
        save(folder / "coeff.npz", **M)
        h = archive(folder, "projected", prog)
        o = archive(folder, "original", orig)
        record(
            folder / "locked.json",
            dict(
                idx=digest(tr["idx"]),
                coeff=sha(folder / "coeff.npz"),
                patch=h,
                old=o,
                training=len(tr["idx"]),
                overlap=0,
            ),
        )
        x = external(r, M)
        save(out / "external.npz", **x)
        y = te["y"]
        ok = te["movable"]
        for prec in PRECISION:
            d = evaluate_one(net, r, M, orig, prog, prec)
            save(out / (prec + ".npz"), **d)
            scaled = units(d, "program")
            ideal = {k: scaled["full"][0] - (x["full"] - x[k]) for k in AX}
            row = diagnostic(scaled, y, ok, scaled["full"], ideal)
            summary.append(
                dict(
                    fold=i,
                    precision=prec,
                    n=len(y),
                    sources=len(set(te["group"])),
                    movable=ok.sum(),
                    c=M["c"],
                    carrier_rmse=np.mean((r.x @ M["carrier"] - 1) ** 2) ** 0.5,
                    **quick(y, d["full"][0]),
                    max_E=max(rr["E"] for rr in row.values()),
                    ideal_pct=np.mean([v["gap"] for v in row.values()]),
                    text_f1=quick(y, d["text"])["f1"],
                    text_acc=quick(y, d["text"])["acc"]
                )
            )
            print(i, prec, "F1", summary[-1]["f1"], "E", summary[-1]["max_E"], now())
        save(
            out / "metadata.npz",
            idx=te["idx"],
            group=te["group"],
            y=te["y"],
            movable=te["movable"],
            order=te["order"],
        )
    tab5("fold_qwen", summary)


if __name__ == "__main__":
    main()
