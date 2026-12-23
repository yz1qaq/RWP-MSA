"""Read and write two near-silent feed-forward units. The original output head remains tied."""

from scoring import *
from heads import edited, specify
from safetensors.torch import load_file, save_file


def modules(net):
    layer = net.bert.encoder.layer[-1]
    return layer.intermediate.dense, layer.output.dense, layer.output.LayerNorm


def as32(x, net):
    return torch.as_tensor(x, dtype=torch.float32, device=next(net.parameters()).device)


def residual(net, x):
    I, O, L = modules(net)
    return x + O(F.gelu(I(x)))


def read_margin(net, p, ix):
    z = lm(net, modules(net)[2](p), ix)
    return z[:, 2] - z[:, 0]


def design(net, t, lang, x):
    # x = residual stream *after* attention, before the last FFN, at the [MASK] slot.
    ix = labels(t, lang)
    I, O, L = modules(net)
    h = as32(x, net)
    a = F.gelu(I(h))
    rms = a.square().mean(0).sqrt() * O.weight.norm(dim=0)
    pick = rms.argsort()[:2].tolist()
    p = residual(net, h)
    # Write in a direction obtained by reading pretrained semantic contrasts through the decoder matrices.
    # Gain comes from a single fixed-size forward calibration, no loss, updates or automatic derivatives.
    pred = net.cls.predictions
    T = pred.transform
    w = (pred.decoder.weight[ix[2]] - pred.decoder.weight[ix[0]]) * T.LayerNorm.weight
    v = (T.dense.weight.T @ w) * L.weight
    v = v - v.mean()
    v = v / v.norm()
    m = read_margin(net, p, ix)
    shift = read_margin(net, p + v, ix) - m
    k = shift.mean().item()
    assert k > 0.001 and torch.isfinite(shift).all(), k
    meta = dict(
        pick=pick,
        gain=k,
        shift_std=shift.std().item(),
        median_rms=rms.median().item(),
        rms=rms[pick].tolist(),
        org_in=I.weight[pick, :6].tolist(),
        org_out=O.weight[:6, pick].T.tolist(),
        org_bias=I.bias[pick].tolist(),
        dir=v[:6].tolist(),
        base_std=m.std().item(),
        outnorm=O.weight[:, pick].norm(dim=0).tolist(),
        vecnorm=p.norm(dim=-1).mean().item(),
    )
    return meta, (v / k).cpu().numpy()


def fit_direction(n, train, trfeat, idx, kind, lam=1):
    y = train["y"][idx].astype("f8")
    Y = 2 * y / (n - 1) - 1
    X = trfeat["pre"][idx] if kind == "t" else train[kind][idx]
    w, b = affine(X, Y, lam, normalize=kind != "t")
    # Scale fixed over support scores. Never normalize using validation or test.
    a = X @ w + b
    den = max(a.std(), 1e-6)
    return np.r_[w / den, (b - a.mean()) / den].astype("f4")


def lin(x, w):
    return x @ w[:-1] + w[-1]


def prep(net, t, lang, ds, n, tag, idx, feats_tr, tr, anchor):
    # Dataset-independent write direction and neuron slots, recomputed per backbone only.
    meta, v = anchor
    c = moment(feats_tr["logits"], idx)
    channels = {"t": fit_direction(n, tr, feats_tr, idx, "t")}
    if ds in ("mosi", "sims"):
        for z in ("a", "v"):
            channels[z] = fit_direction(n, tr, feats_tr, idx, z, lam=1.0)
    return dict(meta=meta, v=v, center=c, ch=channels)


def material(net, program, gains):
    meta = program["meta"]
    v = program["v"]
    c = program["center"]
    ch = program["ch"]
    a, b = meta["pick"]
    I, O, L = modules(net)
    gt, ga, gv = gains
    vv = as32(v, net) * c[1]
    # GELU(x)-GELU(-x)=x. Two opposite neurons implement a signed additive path.
    w = as32(ch["t"][:-1], net)
    inp = torch.stack((w, -w))
    out = torch.stack((vv, -vv), dim=1)
    bias = float(ch["t"][-1]) * gt
    av = []
    for k, g in [("a", ga), ("v", gv)]:
        if k in ch:
            av.append(as32(ch[k][:-1], net) * g)
            bias += float(ch[k][-1]) * g
    av = torch.cat(av) if av else vv.new_zeros(0)
    return dict(
        positions=torch.tensor([a, b]),
        W1=(inp * gt).contiguous(),
        b1=vv.new_tensor([bias, -bias]),
        W2=out.contiguous(),
        Wav=av.contiguous(),
    )


def install(net, patch):
    I, O, L = modules(net)
    i = patch["positions"].tolist()
    I.weight[i, :] = patch["W1"].to(I.weight)
    I.bias[i] = patch["b1"].to(I.weight)
    O.weight[:, i] = patch["W2"].to(O.weight)


def read_patch(net, ix, h, patch=None, av=None):
    x = as32(h, net)
    I, O, L = modules(net)
    y = I(x)
    if patch is not None and av is not None and patch["Wav"].numel():
        sig = as32(av, net) @ patch["Wav"].to(y)
        a, b = patch["positions"].tolist()
        y[:, a] += sig
        y[:, b] -= sig
    return read_margin(net, x + O(F.gelu(y)), ix).detach().cpu().numpy()


def stat_probe():
    for lang, ds in [("en", "sst"), ("zh", "sims")]:
        net, t = fresh(lang)
        for tag in ["base", "H"]:
            with edited(net, specify(lang)["both_full"] if tag == "H" else []):
                tr = corpus(ds, "train", 3)
                idx = centerall(ds, len(tr["ix"]))
                feat = getfeat(ds, "train", tr, 0, tag, ["pre", "logits"])
                a, v = design(net, t, lang, feat["pre"][idx])
                m = read_patch(net, labels(t, lang), feat["pre"][idx])
                dif = abs(m - gap(feat["logits"][idx]))
                a["replay_max"] = float(dif.max())
                assert dif.max() < 0.002
                print(
                    lang,
                    tag,
                    {
                        z: a[z]
                        for z in [
                            "pick",
                            "gain",
                            "shift_std",
                            "rms",
                            "median_rms",
                            "org_bias",
                            "base_std",
                            "replay_max",
                        ]
                    },
                )
                dump(R / ("bridge_" + lang + "_" + tag + ".json"), a)
                np.save(A / f"write_axis_{lang}_{tag}.npy", v)
        del net, t


if __name__ == "__main__":
    stat_probe()
