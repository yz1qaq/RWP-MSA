"""Run frozen 64-column programs on the same words with exchanged test photographs."""

import time
from pathlib import Path

import numpy as np
import torch
from exchange_stats import ARMS, REFS, TAGS, mapping, summarize
from forward import digest
from native import Runner, atomic, pack, rows, unpack


@torch.inference_mode()
def run():
    root = Path("caches/exchange")
    parts = root / "batches"
    parts.mkdir(parents=True, exist_ok=True)
    d, batches = rows("test")
    all_ids = np.concatenate(batches)
    ij, m = mapping(d["grp"][all_ids])
    assert len(ij) == 1748 and len(all_ids) == 4088
    donor = np.arange(len(d["ids"]))
    donor[all_ids] = all_ids[m]
    runner = Runner(observe=False)
    assert not runner.observers
    layer = runner.layer.weight
    original = digest(layer)
    plans = {}
    for ref in REFS:
        for arm in ARMS:
            fit = dict(np.load(Path("caches/fit") / ref / (arm + ".npz")))
            ids = fit["cols"].tolist()
            old = layer[:, ids].clone()
            assert np.array_equal(pack(old), fit["orig"]) and len(set(ids)) == 64
            restore = fit["own"]
            stored = unpack(fit["D"])
            for tag, mask in zip(TAGS, [np.zeros(64, bool), restore, ~restore]):
                ix = torch.as_tensor(mask, device=old.device)
                new = stored.clone()
                new[:, ix] = old[:, ix]
                plans[ref + "_" + arm + "_" + tag] = (ids, old, new)

    def predict(x):
        s = runner.run(x)
        y = s[:, runner.lab].float().cpu().numpy()
        assert np.isfinite(y).all()
        return y, digest(s)

    names = ["original", *plans, "back"]
    files = []
    start = time.monotonic()
    for j, idx in enumerate(batches):
        file = parts / ("%05d.npz" % idx[0])
        files.append(file)
        if not file.exists():
            x = runner.inputs(d, idx, "joint", donor[idx])
            base = predict(x)
            results = [base]
            for k, (ids, old, new) in plans.items():
                assert torch.equal(layer[:, ids], old)
                try:
                    layer[:, ids] = new
                    assert torch.equal(layer[:, ids], new)
                    results.append(predict(x))
                finally:
                    layer[:, ids] = old
                assert torch.equal(layer[:, ids], old)
            back = predict(x)
            assert back[1] == base[1] and np.array_equal(back[0], base[0])
            results.append(back)
            y, hashes = zip(*results)
            atomic(
                file,
                idx=idx,
                donor=donor[idx],
                names=np.array(names),
                y=np.stack(y),
                digest=np.array(hashes),
            )
        if j % 10 == 0 or j + 1 == len(batches):
            print(j + 1, len(batches), round(time.monotonic() - start, 1), flush=True)
    assert digest(layer) == original
    merged = []
    for file, idx in zip(files, batches):
        block = dict(np.load(file))
        assert np.array_equal(block["idx"], idx) and np.array_equal(
            block["donor"], donor[idx]
        )
        assert (
            list(block["names"]) == names and block["digest"][0] == block["digest"][-1]
        )
        merged.append(block)
    for a, k in enumerate(names):
        y = np.concatenate([block["y"][a] for block in merged])
        hashes = np.array([block["digest"][a] for block in merged])
        atomic(
            root / (k + ".npz"), idx=all_ids, donor=donor[all_ids], y=y, digest=hashes
        )
    summarize()


if __name__ == "__main__":
    run()
