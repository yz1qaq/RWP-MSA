"""Train-only support search, validation selection and quantization for native editing."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mathops import (
    B,
    assign,
    fit_predict,
    mask_score,
    real_delta,
    rms,
    score,
    write_columns,
)


def cat(mode, split, fields, limit=None):
    ix = np.flatnonzero(np.load("data/index.npz")["split"] == split)
    fs = sorted((Path("caches") / mode / split).glob("*.npz"))
    if limit is not None:
        fs = fs[:limit]
    out = {k: [] for k in fields}
    rows = []
    for f in fs:
        with np.load(f) as h:
            rows.append(h["idx"])
            for k in out:
                out[k].append(h[k])
    got = np.concatenate(rows)
    assert np.array_equal(got, ix if limit is None else ix[: len(got)]), (
        mode,
        split,
        len(got),
        len(ix),
    )
    return {k: np.concatenate(v) for k, v in out.items()}


def fp(x):
    return torch.as_tensor(x).view(torch.bfloat16).float().numpy()


def bf(x):
    return torch.as_tensor(x).bfloat16().view(torch.int16).numpy()


def design(h, eps):
    scale = np.sqrt((fp(h["q"]) ** 2).mean(1, keepdims=True) + eps)
    return fp(h["a"]) / scale


def pursuit(x, y, k, dev):
    """Alternate tasks. Select by absolute normalized residual correlation. No intercept."""
    X = torch.as_tensor(x, device=dev, dtype=torch.float32)
    X /= X.norm(dim=0).clamp(min=1.0e-9)
    Y = torch.as_tensor(y, device=dev, dtype=torch.float32)
    if dev == "cpu":  # keep upstream arrays intact when tensors share host storage
        raise ValueError("Run support search on a CUDA device")
    path = []
    active = torch.zeros(X.shape[1], dtype=torch.bool, device=dev)
    Q = torch.zeros((2, len(x), k // 2), device=dev)
    Y = Y.clone()
    for i in range(k):
        j = i % 2
        arm = i // 2
        corr = (X.T @ Y[:, j]).abs()
        corr[active] = -1
        c = int(torch.argmax(corr))
        active[c] = True
        path.append(c)
        u = X[:, c].clone()
        if arm:
            basis = Q[j, :, :arm]
            for rep in range(2):
                u -= basis @ (basis.T @ u)
        assert u.norm().item() > 1.0e-5
        u /= u.norm()
        Q[j, :, arm] = u
        Y[:, j] -= u * (Y[:, j] @ u)
    return np.asarray(path)


def dump(file, meta):
    def norm(x):
        if isinstance(x, (np.integer, np.floating)):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x))

    Path(file).write_text(
        json.dumps(meta, default=norm, indent=2, allow_nan=False) + "\n"
    )


def main(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    vl = dict(np.load("caches/vl.npz"))
    split = ["train", "valid"]
    h = [cat("joint", sp, ["a", "q", "y"]) for sp in split]
    X, V = [design(a, float(vl["eps"])) for a in h]
    for v in h:
        del v["a"], v["q"]
    print("design", X.shape, V.shape, flush=True)
    for mode in args.references:
        targets = [(cat(mode, sp, ["y"])["y"] - v["y"]) @ B for sp, v in zip(split, h)]
        Y, Z = targets
        path = pursuit(X, Y, max(args.budgets), "cuda")
        folder = Path("caches") / "fit" / mode
        folder.mkdir(exist_ok=True, parents=True)
        np.savez(folder / "support.npz", cols=path)
        print(mode, "train/validation scale", rms(Y), rms(Z), flush=True)
        report = {
            "reference": mode,
            "valid_n": len(Z),
            "train_n": len(Y),
            "target_rms": rms(Z),
            "mean_error": score(Z, Y.mean(0)),
            "programs": {},
        }
        for k in args.budgets:
            cols = path[:k]
            x = X[:, cols].astype(float)
            v = V[:, cols].astype(float)
            D = fp(vl["D"][:, cols]).astype(float)
            for name in ("distinct", "joint", "random"):
                key = name + str(k)
                own = np.arange(k) % 2 == 0
                if name == "random":
                    np.random.default_rng(20261224 + k).shuffle(own)
                use = np.stack([own, ~own], 1)
                if name == "joint":
                    use[:] = True
                beta, info = fit_predict(x, Y, v, Z, use)
                raw, H = write_columns(
                    D, fp(vl["L"]).astype(float), fp(vl["gamma"]).astype(float), beta
                )
                stored = bf(raw)
                actual = real_delta(D, fp(stored).astype(float), H)
                if name == "joint":
                    own, stats = assign(v, actual)
                    info["assignment"] = stats
                info.update(
                    quantized_score=score(Z, v @ actual),
                    after_cast_ratio=rms(v @ (actual - beta)) / rms(v @ beta),
                    mask_score=mask_score(v, actual, own),
                    valid_corr=[
                        np.corrcoef(Z[:, i], (v @ actual)[:, i])[0, 1] for i in range(2)
                    ],
                )
                report["programs"][key] = info
                print(
                    mode,
                    key,
                    "penalty",
                    info["lam"],
                    "error",
                    round(info["quantized_score"], 4),
                    "restore",
                    round(info["mask_score"], 5),
                    "nP",
                    own.sum(),
                    flush=True,
                )
                np.savez(
                    folder / (key + ".npz"),
                    cols=cols,
                    own=own,
                    beta=beta,
                    D=stored,
                    orig=vl["D"][:, cols],
                    actual=actual,
                    mean=Y.mean(0),
                )
        dump("results/fit_" + mode + ".json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--references", nargs="+", default=["gray", "noimage"])
    p.add_argument("--budgets", type=int, nargs="+", default=[16, 64, 256])
    with torch.inference_mode():
        main(p.parse_args())
