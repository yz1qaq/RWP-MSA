"""Matched replay using the read-only native caches."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fit import bf, cat, fp
from output_paths import B, P, rms

torch.backends.cuda.matmul.allow_tf32 = False
SP = ["train", "valid", "test"]


def asdev(x, dtype=None):
    return torch.as_tensor(x, device="cuda", dtype=dtype)


def unpack(x):
    return asdev(x).view(torch.bfloat16)


def arr(x):
    return x.detach().cpu().numpy()


def pack(x):
    return arr(x.bfloat16().contiguous().view(torch.int16))


def state(vals):
    l = fp(vals["L"]).astype(float)
    g = fp(vals["gamma"]).astype(float)
    H = g[:, None] * (l.T @ B)
    return H, H @ np.linalg.inv(H.T @ H)


def aux(mode, sp, k):
    ids = np.flatnonzero(np.load("data/index.npz")["split"] == sp)
    folder = P / mode / sp
    fs = sorted(folder.glob("*.npz"))
    if len(fs) != (len(ids) + 15) // 16:
        raise FileNotFoundError(f"{folder} incomplete {len(fs)}")
    o = {key: [] for key in set(k) | {"idx"}}
    for f in fs:
        with np.load(f) as a:
            for key in o:
                o[key].append(a[key])
    o = {k: np.concatenate(v) for k, v in o.items()}
    assert np.array_equal(o["idx"], ids)
    return o


def read(sp, q2=False):
    return cat(
        "rewrite-joint" if q2 else "joint",
        sp,
        ["idx", "a", "q", "y", "len"] + (["p"] if sp == "test" else []),
    )


def refy(ref, sp, q2=False):
    return cat(("rewrite-" if q2 else "") + ref, sp, ["y"])["y"]


def watch(a, b):
    e = a.astype(float) - b
    return dict(
        entries=int((e != 0).sum()),
        rows=int((e != 0).any(1).sum()),
        max=float(abs(e).max()),
        rms=rms(e),
        decisions=int((a.argmax(1) != b.argmax(1)).sum()),
    )


def norm(x, y):
    return float(100 * rms(rms(x, 0) / rms(y, 0)))


def assess(delta, full, rp, rn):
    out = {}

    def parts(err, ref, name):
        a = 100 * rms(err, 0) / rms(ref, 0)
        out[name] = rms(a)
        out[name + "P"] = a[0]
        out[name + "N"] = a[1]

    parts(full - delta, delta, "fit")
    for j, label in enumerate("PN"):
        out["energy" + label] = 100 * rms(full[:, j]) / rms(delta[:, j])
        out["corr" + label] = np.corrcoef(full[:, j], delta[:, j])[0, 1]
        out["target_rms" + label] = rms(delta[:, j])
        out["written_rms" + label] = rms(full[:, j])
    for j, (ax, v) in enumerate(zip("PN", [rp, rn])):
        mask = np.eye(2)[1 - j]
        parts(v - mask * full, full, "undo" + ax)
        parts(v - mask * delta, delta, "hybrid" + ax)
    out["worst"] = max(out["undoP"], out["undoN"])
    return out


def evaluate(y, target, full, rp, rn):
    return assess(*[(a - y) @ B for a in (target, full, rp, rn)])


def digest(t):
    return hashlib.sha256(arr(t.contiguous().view(torch.uint8)).tobytes()).hexdigest()


def head():
    from safetensors import safe_open

    path = Path(os.environ["VL_MODEL"])
    f = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"][
        "lm_head.weight"
    ]
    with safe_open(str(path / f), framework="pt", device="cpu") as s:
        return s.get_tensor("lm_head.weight").to("cuda")


class Replay:
    """Fixed last-position FFN inputs. Restore original matmul dimensions by padding independent rows."""

    def __init__(self, vl, h, vocab=None, labels=None, bs=16, packed=True):
        self.W = unpack(vl["D"])
        self.E = unpack(vl["L"])
        self.g = unpack(vl["gamma"])
        self.eps = float(vl["eps"])
        self.a = unpack(h["a"])
        self.p = unpack(h["p"])
        self.q = unpack(h["q"])
        self.length = h["len"]
        self.bs = bs
        self.vocab = vocab
        self.labels = [42224, 59568, 30487] if labels is None else labels
        self.w = self.W.clone()
        if vocab is not None:
            assert torch.equal(vocab[self.labels], self.E)

    def norm(self, q):
        z = q.float()
        return (
            self.g
            * (z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + self.eps)).bfloat16()
        )

    def load(self, cols=None, installed=None):
        self.w.copy_(self.W)
        if cols is not None:
            self.w[:, cols.tolist()] = (
                installed if isinstance(installed, torch.Tensor) else unpack(installed)
            )

    def down(self, how="native"):
        if how == "fast":
            return F.linear(self.a, self.w)
        pieces = []
        for j in range(0, len(self.a), self.bs):
            a = self.a[j : j + self.bs]
            n = len(a)
            L = int(self.length[j : j + self.bs].max())
            if how == "native":
                z = a.new_zeros((n, L, a.shape[1]))
                z[:, -1] = a
                m = F.linear(z, self.w)[:, -1].contiguous()
            else:
                z = a.new_zeros((int(how), a.shape[1]))
                z[:n] = a
                m = F.linear(z, self.w)[:n]
            pieces.append(m)
        return torch.cat(pieces)

    def out(self, q, mode="full", digests=False):
        z = self.norm(q)
        if mode == "fast":
            return arr(F.linear(z, self.E).float())
        pieces = []
        h = []
        for j in range(0, len(z), self.bs):
            l = F.linear(z[j : j + self.bs], self.vocab if mode == "full" else self.E)
            if digests:
                h.append(digest(l))
            pieces.append(l[:, self.labels] if mode == "full" else l)
        y = arr(torch.cat(pieces).float())
        if digests:
            return y, np.array(h)
        return y

    def run(self, cols=None, installed=None, how="native", mode="full", digests=False):
        self.load(cols, installed)
        q = self.p + self.down(how)
        return self.out(q, mode, digests)

    def q64(self):
        return self.p.double() + F.linear(self.a.double(), self.W.double())


def mix(D, orig, fraction):
    return bf(
        fp(orig).astype(float)
        + (fp(D).astype(float) - fp(orig).astype(float)) * fraction[None]
    )


def patch(p, mask):
    if mask.dtype == bool:
        return np.where(mask[None], p["D"], p["orig"])
    return mix(p["D"], p["orig"], mask)


def draws(groups, ds=5000, seed=20261224):
    u, g = np.unique(groups, return_inverse=True)
    count = len(u)
    rng = np.random.default_rng(seed)
    return g, np.vstack(
        [
            rng.multinomial(count, np.ones(count) / count, size=min(ds - j, 100))
            for j in range(0, ds, 100)
        ]
    ).astype("i2")


def bootstrap(delta, full, rp, rn, g, w):
    st = np.column_stack(
        [
            z**2
            for z in [
                delta,
                full,
                full - delta,
                rp - full * [0, 1],
                rn - full * [1, 0],
                rp - delta * [0, 1],
                rn - delta * [1, 0],
            ]
        ]
    )
    S = np.zeros((w.shape[1], st.shape[1]))
    np.add.at(S, g, st)
    ag = (w @ S).reshape(len(w), -1, 2)
    fit, p, n, hp, hn = [
        100 * np.sqrt((ag[:, j] / ag[:, k]).mean(1))
        for j, k in [(2, 0), (3, 1), (4, 1), (5, 0), (6, 0)]
    ]
    return np.column_stack(
        [
            fit,
            p,
            n,
            np.maximum(p, n),
            hp,
            hn,
            100 * np.sqrt(ag[:, 2] / ag[:, 0]),
            100 * np.sqrt(ag[:, 1] / ag[:, 0]),
        ]
    )


BSKEYS = [
    "fit",
    "undoP",
    "undoN",
    "worst",
    "hybridP",
    "hybridN",
    "fitP",
    "fitN",
    "energyP",
    "energyN",
]
