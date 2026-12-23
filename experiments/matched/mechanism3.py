"""A forward-only accounting identity. No attention masks or labels are used to choose a direction.
All component effects are in external contrast units. Centered finite differences only.
"""

from matched3 import *
import torch.nn.functional as F


def decoder64(net, ix):
    L = n.modules(net)[2]
    pred = net.cls.predictions
    P = pred.transform

    def norm(z):
        return (z.weight.double(), z.bias.double(), z.eps)

    def layer(x, v):
        return F.layer_norm(x, (len(v[0]),), *v)

    first = norm(L)
    second = norm(P.LayerNorm)
    w, b = P.dense.weight.double(), P.dense.bias.double()
    W, d = pred.decoder.weight[ix].double(), pred.bias[ix].double()
    B = torch.as_tensor(BASIS, device=W.device)

    def g(x):
        y = F.linear(layer(x, first), w, b)
        return F.linear(layer(F.gelu(y), second), W, d) @ B

    return g


def localJ(net, ix, M, x):
    # Batches of coordinate probes from the original algorithm.
    if x.shape[-1] == 768:
        A = fc.probes(net, ix, M, x)
    else:
        from extend3 import smallprobes

        A = smallprobes(net, ix, M, x)
    return A


@torch.inference_mode()
def one(a, name):
    key = a.key
    p0 = D3 / key / "mechanism"
    path = p0 / (name + ".npz")
    if path.exists():
        return
    net, ix, M, z = a.net, a.ix, a.M, a.te
    mode = "dedicated_" + name
    d = load(ofile(key, mode))
    p = load_file(str(P3 / key / mode / "full.safetensors"))
    I, O, L = n.modules(net)
    g = decoder64(net, ix)
    x = n.as32(a.fe["pre"], net)
    old = F.gelu(I(x))
    slots = p["positions"].tolist()
    A0 = torch.stack(
        [
            old[:, slots[j : j + 2]].double() @ O.weight[:, slots[j : j + 2]].double().T
            for j in range(4, 12, 2)
        ],
        dim=1,
    )
    V = p["W2"][:, :4:2].to(x).double() / 2
    assert torch.equal(p["W2"][:, 4:8], p["W2"][:, :4]) and torch.equal(
        p["W2"][:, 8:], p["W2"][:, :4]
    )
    vec = V.cpu().numpy()
    ng = int(a.ok.sum())
    calls = np.concatenate([np.arange(len(x))[None], a.order, a.order], 0)
    audio = 2 * n.ev(z["a"], M["a"]) @ BASIS
    visual = 2 * n.ev(z["v"], M["v"]) @ BASIS
    design = np.concatenate([audio, visual], axis=1)
    out = {
        k: []
        for k in [
            "JV",
            "tight",
            "amplitude",
            "desired",
            "silent",
            "old",
            "actual",
            "full_gap",
            "full_d",
            "half_gap",
            "old_norm",
        ]
    }
    err = 0.0
    hj = 0.0
    t0 = sec()
    for row, order in enumerate(calls):
        which = None if not row else "a" if row <= 12 else "v"
        zz = dict(z)
        want = design.copy()
        if which:
            zz[which] = z[which][order]
            col = slice(None, 2) if which == "a" else slice(2, None)
            want[:, col] = design[order, col]
        av = pe.extra(zz, "tav")
        with n.written(net, p):
            u = I(x)
            u[:, slots] += n.as32(av, net) @ p["avRows"].to(x).T
            act = F.gelu(u)
            state = x + O(act)
            pair = act[:, slots[4:]].double().reshape(len(x), 4, 2)
            alpha = 2 * (pair[..., 0] - pair[..., 1])
        JV = localJ(net, ix, M, state) @ vec
        r = state.double()
        pre = g(r)
        q = d["full"][row].astype(float) @ BASIS
        gap = pre.cpu().numpy() - q
        err = max(err, float(abs(gap).max()))
        assert err < 0.002, err
        silent = []
        old_effect = []
        measured = []
        tight = []
        half_gap = []
        for j in (0, 1):
            v = V[:, j]
            h = 0.001 / v.norm()

            def probe(e):
                return (g(r + e * v) - g(r - e * v)) / (2 * e)

            g1 = probe(h)
            g2 = probe(h * 0.5)
            tight.append(g1)
            half_gap.append(g1 - g2)
            hj = max(hj, float(abs(g1 - g2).max()))
        for i, u in enumerate(AX):
            off = r - alpha[:, i : i + 1] * V[:, i % 2]
            qs = g(off)
            rest = g(off + A0[:, i])
            silent.append((pre - qs) / 4)
            old_effect.append((qs - rest) / 4)
            measured.append((q - d[u][row].astype(float) @ BASIS) / 4)
        out["JV"].append(JV)
        out["tight"].append(torch.stack(tight, axis=-1).cpu().numpy())
        out["half_gap"].append(torch.stack(half_gap, axis=-1).cpu().numpy())
        out["amplitude"].append(alpha.cpu().numpy() / 4)
        out["desired"].append(want / 4)
        out["silent"].append(torch.stack(silent, axis=1).cpu().numpy())
        out["old"].append(torch.stack(old_effect, axis=1).cpu().numpy())
        out["actual"].append(np.stack(measured, axis=1))
        out["full_gap"].append(gap / 4)
        out["full_d"].append(q / 4)
        out["old_norm"].append(A0.norm(dim=-1).cpu().numpy())
        if row % 8 == 0:
            print(key, name, row, round(sec() - t0, 2), flush=True)
    out = {k: np.stack(v) for k, v in out.items()}
    noise = np.max(abs(out["actual"] - out["silent"] - out["old"]))
    assert noise < 0.001 and hj < 1.0e-4
    save(path, **out)
    dump(
        path.with_suffix(".json"),
        dict(
            max_decoder_gap=float(err),
            max_half_step_gap=float(hj),
            max_numeric=float(noise),
            n=len(x),
            ngood=ng,
            states=25 * len(x),
            coordinate_probes=25 * len(x) * 2 * x.shape[1],
        ),
    )
    print("accounted", key, name, noise, hj, flush=True)


@torch.inference_mode()
def go(key):
    a = inputs(key)
    for name in ["initial", "mean", "ridge"]:
        one(a, name)
    assert parameter_sha(a.net) == a.state


if __name__ == "__main__":
    for key in sys.argv[1:]:
        go(key)
