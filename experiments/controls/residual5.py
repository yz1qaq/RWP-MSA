"""One additional linear solve on text alone. Frozen ridge directions and frozen side pairs.
This post hoc test is motivated by geometry5. It never feeds back into the original results.
"""

from program5 import *
from geometry5 import gain, rms, scoregap
import mechanism3 as mech
from scipy.linalg import solve


def update(a, V, source):
    ft = a.ft["pre"]
    y = m.n.ev(ft, a.M["t"]) @ BASIS
    func = mech.decoder64(a.net, a.ix)
    t = source["text"]
    pieces = []
    deltas = []
    checks = []
    for sl in batch5(len(y), 512):
        z = m.fc.installed_states(
            a.net, ft[sl], m.pe.extra(part(a.tr, sl), "tav"), t
        ).double()
        z0 = func(z).cpu().numpy()
        G, xd = gain(func, z, torch.as_tensor(V, device=z.device))
        pieces.append(G)
        deltas.append(4 * y[sl] - z0)
        checks.append(xd)
    assert max(checks) < 1.0e-4
    G = np.vstack(pieces)
    err = np.vstack(deltas)
    A = G.transpose(0, 2, 1)
    # Forward gain probes only. The normal equations are in the two-dimensional output coordinates.
    local = np.linalg.solve(A @ G + 0.01 * np.eye(2), A @ err[..., None])[..., 0]
    mean = np.zeros_like(a.M["old"])
    mean[-1] = err.mean(0)
    coeff = dict(
        prior=0 * mean,
        mean=mean,
        identity=m.n.matfit(ft, err, 0.05),
        local=m.n.matfit(ft, local, 0.05),
    )
    save(
        PATCH / "residual" / a.key / "coefficients.npz",
        indices=a.tr["idx"],
        gain=G,
        residual=err,
        delta=local,
        **coeff
    )
    return coeff


def generate(a, variant, base, mat, V):
    ops = m.actions(dict(a.M, V=V, old=a.M["old"] - mat), "dedicated", a.net)
    for k, p in ops.items():
        b = base[k]
        for name, x in p.items():
            y = b[name]
            if name in ["b1", "W1"] and variant != "prior":
                x = x[4:]
                y = y[4:]
            assert torch.equal(x, y), (k, name)
        if variant != "prior":
            store_patch(PATCH / "residual" / a.key / variant / (k + ".safetensors"), p)
    return ops


@torch.inference_mode()
def run1(key):
    eg.guards()
    path = F5 / "protocol/residual.lock"
    for ln in path.read_text().splitlines()[1:]:
        s, name = ln.split()
        assert sha(F5 / name) == s
    print(key, "start", now())
    a = m.inputs(key)
    y = a.te["y"]
    ok = a.ok
    folder = P3 / key / "dedicated_ridge"
    base = {
        k: load_file(str(folder / (k + ".safetensors")))
        for k in ["text", "full", "A", "V"] + AX
    }
    V = base["full"]["W2"][:, :4:2].numpy().astype(float) / 2.0
    mats = update(a, V, base)
    ops = {k: generate(a, k, base, u, V) for k, u in mats.items()}
    ext = load(ofile(key, "external"))
    by, W = draw5(a.te["group"], key + "/additional")
    rows = []
    actions = []
    audits = []
    ref = {}
    for variant, op in ops.items():
        raw = (
            load(ofile(key, "dedicated_ridge"))
            if variant == "prior"
            else m.all_scores(a, op, "dedicated")
        )
        if variant != "prior":
            save(OUT / "residual" / key / (variant + ".npz"), **raw)
        for name in ("text", "full", "VP"):
            p = op[name]
            with m.n.written(a.net, p):
                idx, obs = m.pe.direct(
                    a.net, a.t, a.lang, a.ix, a.te, p, m.pe.extra(a.te, "tav"), 32
                )
            want = (raw[name][0] if name != "text" else raw[name])[idx]
            e = abs(obs - want).max()
            assert e < 0.005
            audits.append(
                dict(
                    key=key,
                    setting=variant,
                    action=name,
                    n=len(idx),
                    diff=np.sum(pred(obs) != pred(want)),
                    error=e,
                )
            )
        d = units(raw, "dedicated")
        full = d["full"][0]
        t = ext["full"][0]
        txt = d["text"]
        target = ext["text"]
        want = {k: full - (t - ext[k][0]) for k in AX}
        eff = diagnostic(d, y, ok, d["full"], want)
        actions.extend([dict(key=key, setting=variant, **s) for s in eff.values()])
        report = dict(
            key=key,
            setting=variant,
            n=len(y),
            movable=ok.sum(),
            **quick(y, full),
            **{"text_" + k: v for k, v in quick(y, txt).items()},
            max_E=max(v["E"] for v in eff.values()),
            vp_E=eff["VP"]["E"],
            vp_ideal=eff["VP"]["gap"],
            vp_errors=eff["VP"]["disagreements"]
        )
        em = np.stack([pred(d[k][0]) != pred(want[k]) for k in AX], 1).mean(1) * 100
        A = dict(
            mismatch=(pred(full) != pred(t)) * 100.0,
            text_mismatch=(pred(txt) != pred(target)) * 100.0,
            ideal=em,
            full_rms=np.mean(((full - t) @ BASIS) ** 2, axis=1),
            text_rms=np.mean(((txt - target) @ BASIS) ** 2, axis=1),
        )
        for metric, x in A.items():
            b = weightmean(W, by, x)
            v = x.mean()
            if metric.endswith("_rms"):
                b = np.sqrt(b)
                v = np.sqrt(v)
            if variant == "prior":
                ref[metric] = (b, v)
            report.update(bounds(metric, v, b))
            report.update(
                bounds(metric + "_minus_prior", v - ref[metric][1], b - ref[metric][0])
            )
        rows.append(report)
        print(
            key,
            variant,
            [
                (k, round(float(report[k]), 5))
                for k in ["full_rms", "mismatch", "f1", "acc", "max_E", "ideal"]
            ],
            now(),
        )
    assert m.parameter_sha(a.net) == a.state
    tab5(key + "/corrections", rows)
    tab5(key + "/correction_actions", actions)
    tab5(key + "/correction_checks", audits)


if __name__ == "__main__":
    for key in sys.argv[1:] or [
        "meld_electra",
        "crema_electra",
        "meld",
        "crema",
        "meld_distil",
        "crema_distil",
        "sims2",
    ]:
        run1(key)
