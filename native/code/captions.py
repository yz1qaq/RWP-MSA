"""Run two native checks after loading the same model once. Never log decoded text."""

from pathlib import Path

import numpy as np
import torch
from exchange_stats import ARMS, REFS
from fit import dump
from forward import digest
from native import BS, Runner, atomic, pack, rows, unpack
from recover import run as rebuild
from transformers import GenerationConfig

SEED = 260913
N = 128
LENGTH = 16
PROMPT = "Describe the picture in one sentence."


def sample():
    meta, batches = rows("test")
    idx = np.concatenate(batches)
    _, first = np.unique(meta["grp"][idx], return_index=True)
    assert len(first) == 3497
    chosen = np.random.default_rng(SEED).permutation(idx[first])[:N]
    assert len(set(meta["grp"][chosen])) == len(chosen) == N
    return meta["ids"][chosen].astype(int), chosen


def inputs(engine, ids):
    text = engine.proc.apply_chat_template(
        [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": PROMPT}],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    x = engine.proc(
        text=[text] * len(ids),
        images=[engine.image(i) for i in ids],
        padding=True,
        return_tensors="pt",
    )
    assert (x.image_grid_thw == torch.tensor([1, 16, 16])).all()
    assert x.attention_mask.all()
    return x.to(engine.dev)


def generate(engine, x):
    pad = 151643
    stops = [151645, 151643]
    assert engine.model.generation_config.eos_token_id == stops
    cfg = GenerationConfig(
        bos_token_id=pad,
        pad_token_id=pad,
        eos_token_id=stops,
        do_sample=False,
        num_beams=1,
        max_new_tokens=LENGTH,
        use_cache=True,
        return_dict_in_generate=True,
        output_logits=True,
    )
    output = engine.model.generate(**x, generation_config=cfg, use_model_defaults=False)
    tokens = output.sequences[:, x.input_ids.shape[1] :]
    assert tokens.size(1) == len(output.logits)
    done = torch.zeros(len(tokens), dtype=torch.bool, device=tokens.device)
    arr = np.full((len(tokens), LENGTH), -1, dtype=np.int64)
    for j, raw in enumerate(output.logits):
        active = ~done
        token = tokens[:, j]
        assert torch.equal(raw.argmax(-1)[active], token[active])
        arr[active.cpu().numpy(), j] = token[active].cpu().numpy()
        done = done | (token == stops[0]) | (token == stops[1])
    assert tokens.size(1) == LENGTH or bool(done.all())
    first = output.logits[0]
    assert first.shape[0] == len(tokens) and torch.isfinite(first).all()
    prob = first.cpu().double().softmax(-1).numpy()
    return arr, prob, digest(first)


def compare(before, after):
    first = before[0][:, 0] != after[0][:, 0]
    changed = (before[0] != after[0]).any(axis=1)
    tv = np.abs(before[1] - after[1]).sum(axis=1) / 2
    assert np.all(tv >= 0) and np.all(tv <= 1 + 1e-14)
    return np.column_stack((first, changed & ~first, changed, tv))


def controls(engine):
    image_ids, idx = sample()
    layer = engine.layer.weight
    initial = digest(layer)
    patches = {}
    for ref in REFS:
        for arm in ARMS:
            with np.load(f"caches/fit/{ref}/{arm}.npz") as fit:
                cols = fit["cols"].tolist()
                old = layer[:, cols].clone()
                assert len(set(cols)) == 64 and np.array_equal(pack(old), fit["orig"])
                patches[ref + "_" + arm] = (cols, old, unpack(fit["D"]))
    names = ["original", *patches, "rollback"]
    counts = {k: [] for k in names[1:]}
    folder = Path("caches/captions")
    folder.mkdir(exist_ok=True)
    assert N % BS == 0
    for i in range(0, N, BS):
        x = inputs(engine, image_ids[i : i + BS])
        original = generate(engine, x)
        generated = [original[0]]
        hashes = [original[2]]
        for k, (cols, saved, patch) in patches.items():
            assert torch.equal(layer[:, cols], saved)
            try:
                layer[:, cols] = patch
                assert torch.equal(layer[:, cols], patch)
                candidate = generate(engine, x)
                generated.append(candidate[0])
                hashes.append(candidate[2])
                counts[k].append(compare(original, candidate))
            finally:
                layer[:, cols] = saved
            assert digest(layer) == initial
        back = generate(engine, x)
        assert original[2] == back[2] and np.array_equal(original[0], back[0])
        counts["rollback"].append(compare(original, back))
        generated.append(back[0])
        hashes.append(back[2])
        atomic(
            folder / f"{i:03d}.npz",
            idx=idx[i : i + BS],
            names=np.array(names),
            tokens=np.stack(generated),
            digests=np.array(hashes),
            changes=np.stack([counts[k][-1] for k in names[1:]]),
        )
        print("Verified caption inputs", i + BS, flush=True)
    assert digest(layer) == initial
    result = dict(
        n=N, seed=SEED, batches=N // BS, length=LENGTH, layer_rollback=True, rows={}
    )
    for k in names[1:]:
        a = np.vstack(counts[k])
        assert a.shape == (N, 4)
        r = result["rows"][k] = dict(
            first=int(a[:, 0].sum()),
            later=int(a[:, 1].sum()),
            changed=int(a[:, 2].sum()),
            mean_tv=float(a[:, 3].mean()),
        )
        assert r["first"] + r["later"] == r["changed"]
        if k == "rollback":
            assert not a.any()
        print(k, r, flush=True)
    dump("results/captions.json", result)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--with-projection", action="store_true")
    args = p.parse_args()
    with torch.inference_mode():
        engine = Runner(observe=False)
        assert not engine.observers
        if args.with_projection:
            report = {ref: rebuild(engine, ref) for ref in REFS}
            dump("results/projection.json", report)
        controls(engine)
