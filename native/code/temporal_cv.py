"""Fixed 15 epochs per outer fold. No source overlap and no development choice."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from temporal import DEVICE, SEEDS, Classifier, batches, evaluate


def combine(root):
    with np.load("data/seq_train.npz") as f:
        allkeys = tuple(f.files)
    joint = {}
    for sp in ("train", "valid", "test"):
        with np.load("data/seq_" + sp + ".npz") as f:
            for k in allkeys:
                v = f[k]
                joint.setdefault(k, []).append(v)
    for key, values in joint.items():
        if key in ("t", "a", "v"):
            width = max(a.shape[1] for a in values)
            values = [
                np.pad(v, [(0, 0), (0, width - v.shape[1]), (0, 0)]) for v in values
            ]
        joint[key] = np.concatenate(values)
    assert np.array_equal(joint["idx"], np.arange(4403))
    ids = []
    for fold in range(5):
        path = root / "sims2_group5" / str(fold)
        tr = np.load(path / "fit/input.npz")["train_ids"]
        test = np.load(path / "test/test.npz")
        te = test["idx"]
        assert np.array_equal(test["y"], joint["y"][te])
        assert not set(joint["group"][tr]) & set(joint["group"][te])
        assert len(set(tr) | set(te)) == 4403 and len(tr) + len(te) == 4403
        ids.append((tr, te))
    assert np.array_equal(
        np.sort(np.concatenate([te for _, te in ids])), np.arange(4403)
    )
    return joint, ids


def take(ix, keys, arrays, stats):
    data = dict(
        index=ix,
        groups=arrays["group"][ix],
        y=torch.as_tensor(arrays["y"][ix], device=DEVICE),
    )
    for k in keys:
        x = torch.as_tensor(arrays[k], device=DEVICE)[
            torch.as_tensor(ix, device=DEVICE)
        ]
        l = arrays[k + "len"][ix]
        if k not in stats:
            valid = (
                torch.arange(x.shape[1], device=DEVICE)[None]
                < torch.as_tensor(l, device=DEVICE)[:, None]
            )
            v = x[valid]
            stats[k] = (v.mean(0), v.std(0, unbiased=False).clamp(min=1.0e-5))
        m, s = stats[k]
        data[k] = ((x - m) / s, l)
    return data


def fitcv(keys, seed, fold, arrays, tr, te):
    name = f"cv{fold}-{keys}-{seed}"
    directory = Path("caches/temporal") / name
    directory.mkdir(parents=True, exist_ok=True)
    path = Path("results") / ("temporal-" + name + ".json")
    if path.exists():
        assert (directory / "test.npz").is_file()
        return
    started = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    stats = {}
    train = take(tr, keys, arrays, stats)
    model = Classifier(keys).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=3.0e-5)
    loss_history = []
    for epoch in range(15):
        model.train()
        total = 0
        for x, y, _ in batches(train, keys, rng):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(y)
        loss_history.append(total / len(tr))
        schedule.step()
    torch.save(model.state_dict(), directory / "last.pt")
    test = take(te, keys, arrays, stats)
    scores, logits = evaluate(model, test)
    np.savez(
        directory / "test.npz",
        idx=te,
        grp=test["groups"],
        y=test["y"].cpu().numpy(),
        logits=logits,
    )
    path.write_text(
        json.dumps(
            dict(
                name=name,
                seed=seed,
                epochs=15,
                fold=fold,
                n=len(te),
                training_loss=loss_history,
                test=scores,
            ),
            indent=2,
        )
        + "\n"
    )
    print(name, len(te), round(time.time() - started, 2), flush=True)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arrays, ids = combine(Path(sys.argv[1]))
    for i in map(int, sys.argv[2:]) if len(sys.argv) > 2 else range(5):
        for seed in SEEDS:
            for keys in ["t", "tav"]:
                fitcv(keys, seed, i, arrays, *ids[i])
