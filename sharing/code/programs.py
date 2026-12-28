"""Selection and fitting. The fit uses paired model contrasts without human labels."""

import hashlib

import numpy as np
import torch
from fit import bf, design, fp, pursuit
from mathops import assign, estimate, fit_predict, score, write_columns
from nativekit import SP, asdev, read, refy
from output_paths import OUT, B, P, load, put, rms, table

LAM = (1e-4, 0.001, 0.01, 0.1, 1.0)


def somp(x, y, k=64, standardize=True):
    # Vector SOMP, l2 over the two correlations, common residual projector.
    X = asdev(x, torch.float32)
    X /= X.norm(dim=0).clamp(min=1e-9)
    Y = asdev(y, torch.float32)
    if standardize:
        Y /= Y.norm(dim=0).clamp(min=1e-9)
    Q = X.new_zeros((len(x), k))
    used = torch.zeros(x.shape[1], device=X.device, dtype=torch.bool)
    sel = []
    for j in range(k):
        c = (X.T @ Y).square().sum(1)
        c[used] = -1
        idx = c.argmax().item()
        sel.append(idx)
        used[idx] = 1
        q = X[:, idx].clone()
        for _ in range(2):
            if j:
                q -= Q[:, :j] @ (Q[:, :j].T @ q)
        assert q.norm() > 1e-5
        q /= q.norm()
        Q[:, j] = q
        Y -= q[:, None] * (q @ Y)[None]
    return np.array(sel)


def owner(x, y, method="balanced"):
    # Training-only balanced assignment after shared support selection.
    if method == "alt":
        return np.arange(x.shape[1]) % 2 == 0
    a = x / rms(x, 0).clip(1e-10)
    b = y / rms(y, 0)
    v = estimate(a, b, 0.01)
    diff = v[:, 0] ** 2 - v[:, 1] ** 2
    if method == "unbalanced":
        return diff >= 0
    c = np.zeros(len(v), bool)
    c[np.argsort(-diff, kind="stable")[: len(v) // 2]] = True
    return c


def ridge(x, y, v, z, use, off=None):
    if off is None:
        return fit_predict(x, y, v, z, use)
    scale = rms(x, 0).clip(1e-10)
    X = x / scale
    G = X.T @ X / len(x)
    rhs = X.T @ y / len(x)
    options = {}
    for a in LAM:
        beta = (
            np.stack(
                [
                    np.linalg.solve(G + np.diag(a + off[:, j]), rhs[:, j])
                    for j in (0, 1)
                ],
                1,
            )
            / scale[:, None]
        )
        options[a] = (score(z, v @ beta), beta)
    key = min(options, key=lambda a: options[a][0])
    return options[key][1], dict(
        lam=key, valid_scores={a: q[0] for a, q in options.items()}
    )


def nativeprogram(vl, cols, beta, v, op=None, assign_kind="search"):
    orig = vl["D"][:, cols]
    D = fp(orig).astype(float)
    raw, H = write_columns(
        D, fp(vl["L"]).astype(float), fp(vl["gamma"]).astype(float), beta
    )
    stored = bf(raw)
    actual = (fp(stored).astype(float) - D).T @ H
    if op is None:
        if assign_kind == "search":
            op, _ = assign(v, actual)
        else:
            raise ValueError(assign_kind)
    return dict(cols=cols, orig=orig, D=stored, own=op, actual=actual, beta=beta)


def sharing(x, y, beta):
    b = beta * rms(x, 0)[:, None] / rms(y, 0)[None]
    return 100 * 2 * (b**2).min(1).sum() / (b**2).sum()


def cases(x, y, v, z, col, sel, curve=True, owner_kind=None):
    a = x[:, col].astype(float)
    b = v[:, col].astype(float)
    op = owner(a, y, owner_kind or ("alt" if sel == "alt" else "balanced"))
    sep = np.stack([op, ~op], 1)
    alluse = np.ones_like(sep)
    se, r1 = ridge(a, y, b, z, sep)
    jo, r2 = ridge(a, y, b, z, alluse)
    yield "separate", se, r1, op, op
    yield "joint", jo, r2, None, op
    if not curve:
        return
    for rate in (0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0):
        beta, r = ridge(a, y, b, z, alluse, rate * (~sep))
        yield "penalty_" + str(rate), beta, r, None, op


def base_inputs():
    vl = load("caches/vl.npz")
    modes = SP[:2]
    records = []
    eps = float(vl["eps"])
    for sp in modes:
        h = read(sp)
        records.append((design(h, eps), h["y"], h["idx"]))
        del h
    return vl, records


def savecase(path, vl, x, y, v, z, col, sel, key, beta, info, fixed, op):
    xx = x[:, col].astype(float)
    vv = v[:, col].astype(float)
    q = nativeprogram(vl, col, beta, vv, fixed)
    put(path, cols=col, own=q["own"], beta=beta, actual=q["actual"], initial=op)
    return dict(
        selection=sel,
        k=len(col),
        kind=key,
        coefficients=int((beta != 0).sum()),
        p_restore=int(q["own"].sum()),
        lam=info["lam"],
        valid=100 * score(z, vv @ beta),
        valid_stored=100 * score(z, vv @ q["actual"]),
        train=100 * score(y, xx @ beta),
        share=sharing(xx, y, beta),
        share_stored=sharing(xx, y, q["actual"]),
        changed_assignments=int((op != q["own"]).sum()),
        stored_sha=hashlib.sha256(q["D"].tobytes()).hexdigest(),
    )


def restore_program(vl, path):
    f = load(path)
    if "D" in f:
        return f
    z = nativeprogram(vl, f["cols"], f["beta"], None, f["own"])
    np.testing.assert_allclose(f["actual"], z["actual"], atol=2.0e-11, rtol=1.0e-11)
    z["initial"] = f["initial"]
    return z


def run(refs):
    """Fit the two matched endpoint pairs and the ten off-axis penalties per pair."""
    vl, recs = base_inputs()
    (x, y0, idx), (v, z0, iv) = recs
    for ref in refs:
        y, z = [(refy(ref, sp) - v0) @ B for v0, sp in zip([y0, z0], SP)]
        bank = P / "design" / ref
        paths = {"alt": pursuit(x, y, 256, "cuda"), "somp": somp(x, y, 256)}
        assert np.array_equal(
            paths["alt"], load(f"caches/fit/{ref}/support.npz")["cols"]
        )
        put(bank / "supports.npz", **paths, train_idx=idx, valid_idx=iv)
        details = []
        for sel, indices in paths.items():
            col = indices[:64]
            for key, beta, info, fixed, initial in cases(x, y, v, z, col, sel):
                target = bank / f"{sel}_64_{key}.npz"
                meta = savecase(
                    target, vl, x, y, v, z, col, sel, key, beta, info, fixed, initial
                )
                if sel == "alt" and key in ("separate", "joint"):
                    old = "distinct" if key == "separate" else "joint"
                    prev = load(f"caches/fit/{ref}/{old}64.npz")
                    assert np.array_equal(load(target)["own"], prev["own"])
                    assert (
                        meta["stored_sha"]
                        == hashlib.sha256(prev["D"].tobytes()).hexdigest()
                    )
                details.append(dict(ref=ref, **meta, file=target.name))
        assert len(details) == 24
        table(OUT / f"fit_{ref}.csv", details)


if __name__ == "__main__":
    with torch.inference_mode():
        run(("gray", "noimage"))
