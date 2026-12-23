"""All six paired MELD/CREMA checkpoints. Finite changes from a no-slot reference.
No correction below is fitted to a held-out label or included in reported test predictions.
"""

from lib5 import *
import mechanism3 as mech, matched3 as m, torch, engineering as eg
from safetensors.torch import load_file


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def margin(sc):
    q = np.sort(sc, -1)
    return q[..., 2] - q[..., 1]


def quant(tag, x):
    a, b, c = np.quantile(x, [0.05, 0.5, 0.95])
    return {tag + "_05": a, tag + "_50": b, tag + "_95": c}


def gain(g, z, V):
    # Per-sample Jacobian applied to the two installed directions. FP64, ±.001 displacement norm.
    def diff(h, v):
        return (g(z + h * v) - g(z - h * v)) / (2 * h)

    jac = []
    err = []
    for v in V.T:
        h = 0.001 / v.norm()
        val = diff(h, v)
        jac.append(val.cpu().numpy())
        err.append(float((val - diff(h / 2, v)).abs().max()))
    return np.stack(jac, -1), max(err)


def summary_J(A, tag):
    s = np.linalg.svd(A, compute_uv=False)
    return {
        **quant(tag + "_condition", s[:, 0] / s[:, 1]),
        **quant(tag + "_smin", s[:, 1]),
        **quant(tag + "_smax", s[:, 0]),
    }


def scoregap(p, r):
    return 100 * np.mean(pred(p) != pred(r))


def point(key, which, a, r0, base, func, ext, raw, oldhat, J):
    path = P3 / key / ("dedicated_" + which)
    p = load_file(str(path / "full.safetensors"))
    I, O, L = m.n.modules(a.net)
    h = m.n.as32(a.fe["pre"], a.net)
    input_av = m.pe.extra(a.te, "tav")
    ix = p["positions"].tolist()
    V = p["W2"][:, :4:2].to(h).double() / 2
    assert torch.equal(p["W2"][:, 4:8], p["W2"][:, :4]) and torch.equal(
        p["W2"][:, 8:], p["W2"][:, :4]
    )
    with m.n.written(a.net, p):
        u = I(h)
        u[:, ix] += m.n.as32(input_av, a.net) @ p["avRows"].to(h).T
        act = m.n.F.gelu(u)
        end = h + O(act)
        factors = act[:, ix].double().reshape(len(h), 3, 2, 2)
        amplitudes = 2 * (factors[:, :, :, 0] - factors[:, :, :, 1])
    shift = amplitudes.sum(1)
    assert (r0 + shift @ V.T - end.double()).abs().max() < 0.002
    G, half = gain(func, r0, V)
    G1, half1 = gain(func, end.double(), V)
    assert max(half, half1) < 1.0e-4
    u = units(load(ofile(key, "dedicated_" + which)), "dedicated")
    full = u["full"][0]
    target = ext["full"][0]
    observed = (full - target) @ BASIS
    end64 = func(end.double()).cpu().numpy()
    tight = func(r0 + shift @ V.T).cpu().numpy()
    f0 = func(r0).cpu().numpy()
    original = func(base.double()).cpu().numpy()
    amp = shift.cpu().numpy()
    term0 = original - oldhat
    term1 = f0 - original
    term2 = amp - (4 * target @ BASIS - oldhat)
    term3 = np.einsum("nij,nj->ni", G - np.eye(2), amp)
    term4 = tight - f0 - amp - term3
    noise = 4 * full @ BASIS - tight
    arr = np.stack([term0, term1, term2, term3, term4, noise]) / 4.0
    assert (
        max(
            abs(original - raw).max(),
            abs(end64 - 4 * full @ BASIS).max(),
            abs(noise).max(),
        )
        < 0.003
    )
    assert np.max(abs(arr.sum(0) - observed)) < 1e-10
    basegap = pred(full) != pred(target)
    report = dict(
        key=key,
        setting=which,
        n=len(full),
        hidden=V.shape[0],
        proj=a.net.cls.predictions.transform.dense.weight.shape[0],
        d_RMS=rms(4 * target @ BASIS - oldhat),
        amp_RMS=rms(amp),
        half_step=max(half, half1),
        gain_err=rms(G - np.eye(2)),
        gain_written=rms(G1 - np.eye(2)),
        old_unedited_error=rms(raw - oldhat) / 4,
        **summary_J(J, "jac"),
        **summary_J(G, "gain"),
        **summary_J(G1, "written"),
        **quant("norm_delta", torch.norm(shift @ V.T, dim=-1).cpu().numpy()),
        **quant("margin_ext", margin(target)),
        **quant("margin_internal", margin(full)),
        pre=basegap.sum(),
        pre_pct=100 * basegap.mean(),
        full_rms=rms(observed),
        full_max_abs=np.abs(observed).max()
    )
    for i, k in enumerate(["old", "slots", "gating", "linear", "curvature", "noise"]):
        report[k + "_RMS"] = rms(arr[i])
        report[k + "_cov_pct"] = 100 * np.sum(observed * arr[i]) / np.sum(observed**2)
        report["without_" + k] = scoregap(full - arr[i] @ BASIS.T, target)
    assert abs(sum(v for k, v in report.items() if k.endswith("_cov_pct")) - 100) < 1e-9
    dc = []
    post = []
    summary = []
    tr = 0
    for j, k in enumerate(AX):
        ideal = full - (target - ext[k][0])
        pr = u[k][0]
        miss = pred(pr) != pred(ideal)
        dd = (pr - ideal) @ BASIS
        dc.append(dd)
        post.append((pr - ext[k][0]) @ BASIS)
        mar = margin(ideal)
        gap = pred(pr) != pred(ext[k][0])
        row = dict(
            key=key,
            setting=which,
            action=k,
            n=len(full),
            pre=int(basegap.sum()),
            post=gap.sum(),
            resolved=(basegap & ~gap).sum(),
            introduced=(~basegap & gap).sum(),
            initial_gap=100 * basegap.mean(),
            external_gap=100 * gap.mean(),
            ideal_gap=100 * miss.mean(),
            ideal_count=miss.sum(),
            inc_rms=rms(dd),
            post_rms=rms(post[-1]),
            **quant("ideal_margin", mar),
            below_05=(mar < 0.05).sum(),
            below_miss=(miss & (mar < 0.05)).sum(),
            max_miss_margin=mar[miss].max(initial=0.0),
            **quant("offset", np.linalg.norm(dd, axis=1))
        )
        tr += miss.sum()
        summary.append(row)
    report.update(
        inc_rms=rms(dc),
        post_rms=rms(post),
        ideal_pct=100 * tr / (4 * len(full)),
        joint_pre=basegap.sum() * 4,
        joint_post=sum(z["post"] for z in summary),
        joint_introduced=sum(z["introduced"] for z in summary),
        joint_resolved=sum(z["resolved"] for z in summary),
        joint_misses=tr,
    )
    save(
        OUT / "geometry" / key / (which + ".npz"),
        idx=a.te["idx"],
        errors=arr,
        observed=observed,
        increment=np.stack(dc),
        post=np.stack(post),
        gain0=G,
        gain_full=G1,
        spectrum=np.linalg.svd(J, compute_uv=False),
        margin=margin(target),
        amp=amp,
    )
    print(
        key,
        which,
        "RMS",
        [(k, round(float(v), 5)) for k, v in report.items() if k.endswith("_RMS")],
        "gap",
        report["pre_pct"],
        now(),
    )
    return report, summary


@torch.inference_mode()
def run(key):
    eg.guards()
    a = m.inputs(key)
    ext = load(ofile(key, "external"))
    net = a.net
    I, O, L = m.n.modules(net)
    x = m.n.as32(a.fe["pre"], net)
    slot = a.M["slots"].tolist()
    assert len(slot) == 12
    r = m.n.residual(net, x)
    act = m.n.F.gelu(I(x))
    p = r.double() - act[:, slot].double() @ O.weight[:, slot].double().T
    raw = a.fe["logits"].astype(float) @ BASIS
    old = m.n.ev(a.fe["pre"], a.M["old"])
    func = mech.decoder64(net, a.ix)
    J = mech.localJ(net, a.ix, a.M, p.float())
    rows = []
    allacts = []
    for variant in ["initial", "ridge"]:
        v, acts = point(key, variant, a, p, r, func, ext, raw, old, J)
        rows.append(v)
        allacts += acts
    assert m.parameter_sha(net) == a.state
    tab5(key + "/geometry", rows)
    tab5(key + "/increments", allacts)


if __name__ == "__main__":
    for key in sys.argv[1:] or [
        "meld",
        "crema",
        "meld_distil",
        "crema_distil",
        "meld_electra",
        "crema_electra",
    ]:
        run(key)
