"""Projected common-score cancellation using one signed SwiGLU pair and fixed vocabulary rows.
Apply to the standard split or a prespecified source fold. No test-tuned parameters.
"""

from qwen_folds5 import *
from qwen_diagnostics5 import measure

CCOUT = OUT / "centering"
CCPATCH = PATCH / "centering"
ARMS = [
    "original12",
    "orthogonal12",
    "silent14",
    "constant14",
    "subtract14",
    "reverse14",
]


def guard():
    validate_plan()
    for ln in (F5 / "protocol/centering.lock").read_text().splitlines()[1:]:
        h, s = ln.split()
        assert sha(F5 / s) == h


def split_center(name):
    if name == "standard":
        return (
            arrays("train"),
            arrays("test"),
            QP,
            QOUT / "projected",
            QOUT / "external.npz",
        )
    f = int(name)
    z = pool("sims2")
    p = [load(QF / (s + ".npz")) for s in SPLITS]
    ids = np.concatenate([q["idx"] for q in p])
    order = ids.argsort()
    assert np.array_equal(z["idx"], ids[order])
    for src, dst in [("h", "hidden"), ("r", "residual")]:
        z[dst] = np.concatenate([q[src] for q in p])[order]
    tr, te = subset("sims2", f, z, False)
    source = PATCH / "folds/sims2" / name / "qwen"
    out = OUT / "folds/sims2" / name / "qwen"
    return build_z(tr), build_z(te), source, out, out / "external.npz"


def build(net, name, z, src):
    change_type(net, "fp32last")
    ff = net.model.layers[-1].mlp
    m = load(src / "coeff.npz")
    prog = load_file(str(src / "projected.safetensors"))
    orig = load_file(str(src / "original.safetensors"))
    h = z.x.astype(float)
    sel = centerall("host", len(h))
    assert np.array_equal(m["probe_idx"], z.z["idx"][sel])
    x = dev(h[sel])
    imp = (ff.act_fn(ff.gate_proj(x)) * ff.up_proj(x)).square().mean(
        0
    ).sqrt() * ff.down_proj.weight.norm(dim=0)
    slots = imp.argsort()[:14].tolist()
    assert np.array_equal(slots[:12], m["slot"])
    old = snapshot(net, slots, z.av.shape[1])
    assert all(torch.equal(v[:12], orig[k]) for k, v in old.items())
    U = (
        convert(net.lm_head.weight[QIDS]).T.astype(float)
        * convert(net.model.norm.weight)[:, None]
    )
    D = U @ BASIS
    assert np.max(abs(D - m["readout"])) < 1e-10
    a = U.mean(1)
    c = float(m["c"])
    V = m["V"]
    H = np.column_stack([D, a])
    inv = c * H @ np.linalg.inv(H.T @ H)
    w = inv[:, -1]
    perp = V - np.outer(w, a @ V / c)
    assert np.max(abs(H.T @ inv / c - np.eye(3))) < 1e-10
    assert abs(perp - inv[:, :2]).max() < 1.0e-10
    assert abs(U.T @ w / c - 1).max() < 1.0e-10
    assert abs(U.T @ perp / c - BASIS).max() < 1.0e-10
    r = np.vstack(
        [
            convert(internal(net, z.x[b], z.r[b], None, None, "fp32last"))
            for b in batch5(len(h), 128)
        ]
    ).astype(float)
    assert (
        abs(c - np.sqrt((r * r).mean(-1) + net.model.norm.variance_epsilon).mean())
        < 1e-10
    )
    true = (r @ a[:, None]) / c
    trainmean = float(true.mean())
    estimate = mat(h, true, 0.05)
    assert np.max(abs(mat(h, r @ D / c, 0.05) - m["compensation"])) < 1.0e-8
    u = m["carrier"]
    gate = -(estimate[:-1, 0] + estimate[-1, 0] * u)
    detail = dict(
        c=c,
        a=a,
        common_train=trainmean,
        common_sd=true.std(),
        V=V,
        perp=perp,
        w=w,
        M=estimate,
        mean_condition=np.linalg.cond(H),
        old_condition=np.linalg.cond(D),
        indices=slots,
        train=z.z["idx"],
        train_error=np.mean((true - ev(h, estimate)) ** 2) ** 0.5,
        physical_error=np.mean((true[:, 0] + (h @ gate) * (h @ u)) ** 2) ** 0.5,
        direction_error=abs(U.T @ w / c - 1).max(),
        readout_error=abs(U.T @ perp / c - BASIS).max(),
    )
    out = {"original12": prog}
    for arm in ARMS[1:]:
        n = 12 if arm.endswith("12") else 14
        q = {k: torch.zeros_like(v[:n]) for k, v in old.items()}
        for k in prog:
            q[k][:12] = prog[k]
        q["slots"] = old["slots"][:n].clone()
        for j in range(6):
            for k, sign in ((2 * j, 1), (2 * j + 1, -1)):
                q["down"][k] = torch.as_tensor(sign * perp[:, j % 2])
        if n == 14:
            for idx, sgn in [(12, 1), (13, -1)]:
                q["gate"][idx] = torch.as_tensor(
                    sgn * (gate if arm != "constant14" else -trainmean * u)
                )
                q["up"][idx] = torch.as_tensor(u)
                if arm != "silent14":
                    q["down"][idx] = torch.as_tensor(
                        (-sgn if arm == "reverse14" else sgn) * w
                    )
        for k in ("gate", "up", "bias", "up_bias", "side"):
            assert torch.equal(q[k][:12], prog[k])
        for k in ("gate", "down", "side"):
            assert torch.equal(q[k][::2], -q[k][1::2])
        assert torch.equal(q["up"][::2], q["up"][1::2])
        out[arm] = q
    for k in out["subtract14"]:
        add = out["reverse14"][k].clone()
        if k == "down":
            add[-2:] *= -1
        assert torch.equal(add, out["subtract14"][k])
    folder = CCPATCH / name
    save(folder / "terms.npz", **detail)
    hashes = {arm: archive(folder, arm, q) for arm, q in out.items()}
    hashes["pretrained"] = archive(folder, "pretrained", old)
    record(
        folder / "locked.json",
        dict(
            terms=sha(folder / "terms.npz"),
            patches=hashes,
            protocol=sha(F5 / "protocol/centering.lock"),
            original=sha(src / "coeff.npz"),
            raw=sha(src / "projected.safetensors"),
            autograd=torch.is_grad_enabled(),
        ),
    )
    print(
        name,
        "locked",
        np.round(
            [
                detail[k]
                for k in (
                    "common_train",
                    "common_sd",
                    "physical_error",
                    "direction_error",
                )
            ],
            6,
        ),
        now(),
    )
    return m, old, out


def edit(q, old, act):
    n = len(q["slots"])
    if act == "rollback":
        return {k: v[:n].clone() for k, v in old.items()}
    v = change(q, old, act)
    if n == 14:
        assert all(torch.equal(a[-2:], q[k][-2:]) for k, a in v.items())
    return v


def run_part(name):
    net = assemble()
    z, r, src, basepath, xpath = split_center(name)
    m, old, programs = build(net, name, z, src)
    dest = CCOUT / name
    ext = external(r, m)
    x = load(xpath)
    assert all(np.array_equal(x[k], a) for k, a in ext.items())
    save(
        dest / "meta.npz",
        **{k: r.z[k] for k in ("idx", "y", "group", "movable", "order")}
    )
    save(dest / "external.npz", **x)
    hashes = {}
    for prec in ("bf16", "fp32last"):
        change_type(net, prec)
        orig = load(basepath / (prec + ".npz"))
        for arm, q in programs.items():
            loc = dest / arm / (prec + ".npz")
            if loc.is_file():
                d = load(loc)
            else:
                d = {}
                for key in APPLY:
                    v = edit(q, old, key)
                    val = calc(
                        net,
                        r,
                        (
                            versions(r, key)
                            if key not in ("text", "rollback")
                            else r.av[None]
                        ),
                        v,
                        prec,
                    )
                    d[key] = val[0] if key in ("text", "rollback") else val
                chk = snapshot(net, old["slots"].tolist(), r.av.shape[1])
                assert all(torch.equal(a, old[k]) for k, a in chk.items())
                assert np.array_equal(d["rollback"], orig["rollback"])
                if arm == "original12":
                    assert all(np.array_equal(a, orig[k]) for k, a in d.items())
                save(loc, **d)
            hashes[arm + "_" + prec] = sha(loc)
            raw = d["full"][0].astype(float)
            qq = units(d, "program")
            ideal = {k: raw / 4 - (x["full"] - x[k]) for k in AX}
            test = diagnostic(qq, r.z["y"], r.z["movable"], qq["full"], ideal)
            print(
                name,
                prec,
                arm,
                "mean_abs E F1 gaps",
                round(abs(raw.mean(1)).mean(), 3),
                round(max(v["E"] for v in test.values()), 5),
                round(quick(r.z["y"], raw)["f1"], 3),
                sum(v["disagreements"] for v in test.values()),
                now(),
            )
    record(
        dest / "complete.json",
        dict(lock=sha(CCPATCH / name / "locked.json"), hashes=hashes),
    )


@torch.inference_mode()
def main():
    qinit()
    guard()
    for name in sys.argv[1:] or ["standard", "0", "1", "2", "3", "4"]:
        run_part(name)


if __name__ == "__main__":
    main()
