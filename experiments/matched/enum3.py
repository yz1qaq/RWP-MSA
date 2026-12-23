"""All two-unit choices, including all six choices for the compact program."""

from matched3 import *
from itertools import combinations
from search_pairs import squares


def mixed(a, i, own):
    tag = a.tag if a.legacy else "crema3_actor_script"
    name = ("own" if own else "adj") + str(i)
    path = P3 / a.key / "mixed"
    p, meta = fc.mixed(a.M, "tav", a.tr, "split/" + tag + "/" + str(i))
    save(path / (f"partition_{i}.npz"), **meta)
    if a.legacy:
        original = load_file(
            str(
                P
                / "columns"
                / (a.key + "_original")
                / ("mix" + str(i) + ".safetensors")
            )
        )
        assert all(torch.equal(q, original[k]) for k, q in p.items())
    if own:
        h = a.ft["pre"]
        av = pe.extra(a.tr, "tav")
        sel = n.centerall("host", len(h))
        txt = ad.replace(p, pe.backup(a.net, p["positions"]), list(range(4, 12)))
        x = torch.cat(
            [fc.installed_states(a.net, h[sel], av[sel], q) for q in (txt, p)]
        )
        j = fc.probes(a.net, a.ix, a.M, x)
        N = len(x)
        U = j.mean(0).T
        H = j.reshape(-1, 768)
        gram = H.T @ H / N
        c = 0.001 / np.sum(a.M["V"] ** 2)
        sol = solve(gram + c * np.eye(768), U + c * a.M["V"], assume_a="pos")
        save(
            path / (name + "_fit.npz"), V=sol, gram=gram, cross=U, sel=a.tr["idx"][sel]
        )
        p["W2"] = ad.bank(dict(a.M, V=sol), "tav")["W2"]
    else:
        p["W2"] = load_file(str(P3 / a.key / "dedicated_ridge/full.safetensors"))["W2"]
    return pe.persist(path, name, p)


def make_data(a):
    h = n.as32(a.fe["pre"], a.net)
    av = pe.extra(a.te, "tav")
    d = a.te["a"].shape[1]
    vecs = (
        [av]
        + [np.c_[av[o, :d], av[:, d:]] for o in a.order]
        + [np.c_[av[:, :d], av[o, d:]] for o in a.order]
    )
    return h, av, n.as32(np.stack(vecs), a.net)


def score(a, inputs, p):
    h, av, bundle = inputs
    I, O, L = n.modules(a.net)
    ids = p["positions"].tolist()
    m = p["avRows"].to(h)
    N = len(h)
    with n.written(a.net, p):
        u = I(h)
        batches = []
        for j in range(0, len(bundle), 4):
            b = bundle[j : j + 4]
            u0 = u[None].expand(len(b), N, u.shape[-1]).clone()
            u0[:, :, ids] += b @ m.T
            q = L(h[None] + O(n.F.gelu(u0)))
            batches.append(n.lm(a.net, q, a.ix))
        return torch.cat(batches).cpu().numpy()


def go_case(a, x, name):
    key = a.key
    folder = D3 / key / "enumeration"
    out = folder / (name + ".json")
    if out.exists():
        rec = read(out)
        assert sha(folder / (name + "_raw.npz")) == rec["sha_raw"]
        return
    compact = name.startswith("compact")
    is_mix = name.startswith(("own", "adj"))
    reference = name if not is_mix else "dedicated_ridge"
    if is_mix:
        p = mixed(a, int(name[3:]), name.startswith("own"))
    else:
        p = load_file(str(P3 / key / name / "full.safetensors"))
    old = pe.backup(a.net, p["positions"])
    slots = p["positions"].numpy()
    choices = list(combinations(range(len(slots)), 2))
    assert len(choices) == (6 if compact else 66)
    full = score(a, x, p)
    ref = load(ofile(key, reference))
    check0 = abs(full - ref["full"]).max()
    delta = int((full[0].argmax(-1) != ref["full"][0].argmax(-1)).sum())
    if not is_mix:
        assert check0 < 0.001
    groups = np.where(a.ok, a.te["group"], -1)
    ng = np.unique(groups[groups >= 0])
    scores = []
    sums = []
    checks = []
    if compact:
        ref = load(ofile(key, name.replace("compact", "whole")))
    for i, pair in enumerate(choices):
        q = ad.replace(p, old, list(pair))
        vals = score(a, x, q)
        assert pe.is_back(a.net, old)
        if not is_mix:
            j = next(
                (
                    j
                    for j in range(4)
                    if pair == ((j % 2) * 2, (j % 2) * 2 + 1)
                    and compact
                    or pair == (4 + j * 2, 5 + j * 2)
                    and not compact
                ),
                None,
            )
            if j is not None:
                check = float(abs(vals - ref[AX[j]]).max())
                assert check < 0.001
                checks.append(
                    dict(
                        choice=i,
                        action=AX[j],
                        err=check,
                        changed=int((vals.argmax(-1) != ref[AX[j]].argmax(-1)).sum()),
                    )
                )
        if i in [0, len(choices) // 2, len(choices) - 1]:
            with n.written(a.net, q):
                sel, observed = pe.direct(
                    a.net, a.t, a.lang, a.ix, a.te, q, x[1], count=7
                )
            e = float(abs(observed - vals[0, sel]).max())
            assert e < 0.005
            checks.append(
                dict(
                    choice=i,
                    action="full_forward",
                    err=e,
                    changed=int((observed.argmax(1) != vals[0, sel].argmax(1)).sum()),
                )
            )
        scores.append(vals)
        sums.append(squares(vals, full, groups, ng))
    save(
        folder / (name + "_raw.npz"),
        full=full,
        outputs=np.array(scores),
        index=a.te["idx"],
    )
    save(
        folder / (name + ".npz"),
        slots=slots,
        selection=np.array(choices),
        squares=np.stack(sums),
        groups=ng,
    )
    dump(
        out,
        dict(
            sha_raw=sha(folder / (name + "_raw.npz")),
            sha_stats=sha(folder / (name + ".npz")),
            ref=reference,
            changed=delta,
            max_logit_gap=check0,
            checks=checks,
        ),
    )
    print(key, name, "done", len(choices), delta, round(float(check0), 6), flush=True)


@torch.inference_mode()
def go(key):
    a = inputs(key)
    x = make_data(a)
    cases = ["compact_initial", "compact_ridge"]
    if not a.legacy:
        cases += ["dedicated_initial", "dedicated_ridge"]
    if key in ("sims2", "meld", "crema"):
        cases += ["own" + str(i) for i in range(10)]
        if key == "crema":
            cases += ["adj" + str(i) for i in range(10)]
    for name in cases:
        go_case(a, x, name)
    assert a.state == parameter_sha(a.net)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        go(key)
