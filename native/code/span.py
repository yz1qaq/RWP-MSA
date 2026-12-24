"""Analyze full-space versus in-span calibration on the saved training probes."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open


def analyze(A, V, W):
    n, r, h = A.shape
    eye = np.eye(r)
    lam = 0.001 / np.linalg.norm(V) ** 2
    Q = np.linalg.qr(V)[0]
    R = A @ Q
    C = R.reshape(-1, r)
    span = Q @ np.linalg.solve(C.T @ C / n + lam * eye, R.mean(0).T + lam * Q.T @ V)

    def stats(Z):
        gain = A @ Z
        mean = gain.mean(0)
        bias = np.sqrt(np.mean((mean - eye) ** 2))
        spread = np.sqrt(np.mean((gain - mean) ** 2))
        err = np.sqrt(np.mean((gain - eye) ** 2))
        assert np.isclose(bias**2 + spread**2, err**2)
        cost = r * r * err**2 + lam * np.linalg.norm(Z - V) ** 2
        return dict(
            gain=err,
            bias=bias,
            spread=spread,
            objective=cost,
            out_of_span=np.linalg.norm(Z - Q @ (Q.T @ Z)) / np.linalg.norm(Z),
        )

    result = dict(base=stats(V), span=stats(span), full=stats(W))
    assert result["full"]["objective"] <= result["span"]["objective"] + 1e-7
    assert result["span"]["objective"] <= result["base"]["objective"] + 1e-7
    return result


def run(root):
    out = {}
    for k in ("sims2", "mosei", "meld", "crema"):
        x = root / "calibration" / k / "exact"
        J = np.load(x / "jac.npz")["J"].astype(float)
        V = np.load(root / "matrix" / k / "0" / "fit" / "rule.npz")["V"].astype(float)
        W = np.load(x / "coeff.npz")["V"].astype(float)
        out["encoder_" + k] = analyze(J, V, W)
    for k in ("standard", "mosei", "meld"):
        x = root / "qbuild" / k
        h = np.load(x / "build.npz")
        with safe_open(str(x / "base12.safetensors"), framework="numpy") as f:
            V = f.get_tensor("down")[::2][:2].T.astype(float)
        with safe_open(str(x / "jac12.safetensors"), framework="numpy") as f:
            assert np.max(abs(f.get_tensor("down")[::2][:2].T - h["V"])) < 1.0e-5
        out["decoder_" + k] = analyze(h["A"].astype(float), V, h["V"].astype(float))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("matrix_runs", type=Path)
    obj = run(p.parse_args().matrix_runs)
    Path("results/span.json").write_text(json.dumps(obj, indent=2) + "\n")
    for k, row in obj.items():
        print(
            k,
            *[round(row[m]["gain"], 5) for m in row],
            round(row["full"]["out_of_span"], 4),
        )
