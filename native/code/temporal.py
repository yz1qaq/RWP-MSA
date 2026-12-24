"""Three-class MulT-style control on unaligned CH-SIMS v2 features.
Independent implementation of directed cross-attention followed by temporal memory.
See Tsai et al., ACL 2019, doi:10.18653/v1/P19-1656. This is a task adaptation.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEVICE = "cuda"
WIDTH = 32
BS = 32
EPOCHS = 25
H = 4
SEEDS = (17, 31, 47)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, width * 2)
        self.read = nn.Linear(width, width)
        self.drop = nn.Dropout(0.1)
        self.map = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(4 * width, width),
        )

    def forward(self, x, src, keymask):
        b, l, w = x.shape
        t = self.norm1(x)

        def split(z):
            return z.reshape(b, -1, H, w // H).transpose(1, 2)

        q = split(self.q(t))
        k, v = self.kv(t if src is None else src).chunk(2, dim=-1)
        h = F.scaled_dot_product_attention(
            q,
            split(k),
            split(v),
            attn_mask=keymask,
            dropout_p=0.1 if self.training else 0.0,
        )
        y = x + self.drop(self.read(h.transpose(1, 2).reshape(b, l, w)))
        return y + self.drop(self.map(self.norm2(y)))


class Encoder(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.steps = nn.ModuleList([Block(w) for _ in range(2)])
        self.norm = nn.LayerNorm(w)

    def forward(self, x, memory, mask):
        for block in self.steps:
            x = block(x, memory, mask)
        return self.norm(x)


class Classifier(nn.Module):
    def __init__(self, keys):
        super().__init__()
        self.keys = keys
        size = {"t": 768, "a": 25, "v": 177}
        self.embed = nn.ModuleDict(
            {
                k: nn.Sequential(
                    nn.Linear(size[k], WIDTH, bias=False), nn.LayerNorm(WIDTH)
                )
                for k in keys
            }
        )
        self.cross = nn.ModuleDict(
            {k + c: Encoder(WIDTH) for k in keys for c in keys if k != c}
        )
        self.temporal = nn.ModuleDict({k: Encoder(2 * WIDTH) for k in keys})
        self.drop = nn.Dropout(0.2)
        out = len(keys) * 2 * WIDTH
        self.ffn = nn.Sequential(
            nn.Linear(out, out), nn.ReLU(), nn.Dropout(0.2), nn.Linear(out, out)
        )
        self.final = nn.Linear(out, 3)
        pos = (
            torch.arange(1024).float()[:, None]
            * torch.exp(-math.log(1.0e4) * torch.arange(0, WIDTH, 2) / WIDTH)[None]
        )
        self.register_buffer("pos", torch.stack([pos.sin(), pos.cos()], -1).flatten(1))

    def forward(self, x):
        projected = {
            k: self.drop(self.embed[k](seq) + self.pos[: seq.shape[1]])
            for k, (seq, mask, l) in x.items()
        }
        pooled = []
        for k in self.keys:
            t = projected[k]
            mask, l = x[k][1:]
            if len(self.keys) == 1:
                # The same text projection supplies both slots of the two-block temporal encoder.
                streams = [t, t]
            else:
                streams = [
                    self.cross[k + c](t, projected[c], x[c][1])
                    for c in self.keys
                    if c != k
                ]
            states = self.temporal[k](torch.cat(streams, dim=-1), None, mask)
            pooled.append(states[torch.arange(len(l), device=l.device), l - 1])
        z = torch.cat(pooled, dim=-1)
        return self.final(z + self.ffn(z))


def load_split(name, keys, stats):
    with np.load("data/seq_" + name + ".npz") as f:
        d = dict(
            y=torch.as_tensor(f["y"], device=DEVICE), index=f["idx"], groups=f["group"]
        )
        for k in keys:
            x = torch.as_tensor(f[k], device=DEVICE)
            l = f[k + "len"]
            if k not in stats:
                assert name == "train"
                mask = (
                    torch.arange(x.shape[1], device=DEVICE)[None]
                    < torch.as_tensor(l, device=DEVICE)[:, None]
                )
                z = x[mask]
                stats[k] = (z.mean(0), z.std(0, unbiased=False).clamp(min=1.0e-5))
            m, s = stats[k]
            d[k] = ((x - m) / s, l)
    return d


def batches(d, keys, rng=None):
    n = len(d["index"])
    which = max(keys, key=lambda k: d[k][0].shape[1])
    ids = np.arange(n)
    if rng is not None:
        ids = rng.permutation(ids)
    chunks = []
    for start in range(0, n, BS * 12):
        group = ids[start : start + BS * 12]
        order = group[np.argsort(d[which][1][group], kind="stable")]
        chunks.extend(order[b : b + BS] for b in range(0, len(order), BS))
    if rng is not None:
        rng.shuffle(chunks)
    for i in chunks:
        x = {}
        ix = torch.as_tensor(i, device=DEVICE)
        for k in keys:
            features, l = d[k]
            mx = int(l[i].max())
            length = torch.as_tensor(l[i], device=DEVICE)
            allowed = (
                torch.arange(mx, device=DEVICE)[None, None, None, :]
                < length[:, None, None, None]
            )
            x[k] = (features[ix, :mx], allowed, length)
        yield x, d["y"][ix], i


def measures(y, pred):
    cm = np.bincount(y * 3 + pred, minlength=9).reshape(3, 3)
    f = 200 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))
    return dict(
        macro=float(f.mean()),
        accuracy=100 * float(np.mean(y == pred)),
        confusion=cm.tolist(),
    )


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    logits = np.zeros((len(data["index"]), 3))
    for x, y, i in batches(data, model.keys):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits[i] = model(x).float().cpu().numpy()
    assert np.isfinite(logits).all()
    return measures(data["y"].cpu().numpy(), logits.argmax(1)), logits


def run(keys, seed, steps):
    name = keys + "-" + str(seed)
    dest = Path("caches/temporal") / name
    dest.mkdir(parents=True, exist_ok=True)
    log = Path("results") / ("temporal-" + name + ".json")
    if log.exists():
        obj = json.loads(log.read_text())
        assert obj["epochs"] == steps
        print(name, "complete", flush=True)
        return
    begin = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    stats = {}
    train = load_split("train", keys, stats)
    dev = load_split("valid", keys, stats)
    model = Classifier(keys).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=3
    )
    best = -1
    hist = []
    for epoch in range(steps):
        model.train()
        loss_all = 0
        for x, y, _ in batches(train, keys, rng):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            loss_all += float(loss.detach()) * len(y)
        trial, _ = evaluate(model, dev)
        metric = trial["macro"]
        schedule.step(metric)
        hist.append(
            dict(
                epoch=epoch + 1,
                lr=opt.param_groups[0]["lr"],
                loss=loss_all / len(train["index"]),
                **trial,
            )
        )
        if metric > best:
            best = metric
            chosen = epoch + 1
            torch.save(model.state_dict(), dest / "best.pt")
        print(
            name,
            epoch + 1,
            round(metric, 3),
            round(best, 3),
            round(time.time() - begin, 2),
            flush=True,
        )
    test = load_split("test", keys, stats)
    model.load_state_dict(torch.load(dest / "best.pt", weights_only=True))
    test_scores, logits = evaluate(model, test)
    np.savez(
        dest / "test.npz",
        logits=logits,
        y=test["y"].cpu().numpy(),
        idx=test["index"],
        grp=test["groups"],
    )
    log.write_text(
        json.dumps(
            dict(
                name=name,
                seed=seed,
                epochs=steps,
                n=len(logits),
                best_epoch=chosen,
                parameters=sum(p.numel() for p in model.parameters()),
                dev=hist,
                test=test_scores,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--keys", nargs="+", choices=["t", "tav"], default=["t", "tav"])
    p.add_argument("--seed", nargs="+", type=int, default=SEEDS)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for seed in args.seed:
        for keys in args.keys:
            run(keys, seed, args.epochs)
