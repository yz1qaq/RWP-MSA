"""Replay one held-out input in a trusted local workspace. This prints no input text."""

import argparse
import json
import os
import sys
from pathlib import Path

from workspace import namespace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--dataset", choices=["sims2", "meld", "crema"], default="sims2")
    p.add_argument(
        "--row",
        type=int,
        default=0,
        help="Zero-based position within the filtered test split",
    )
    p.add_argument("--pair", choices=["AP", "AN", "VP", "VN"], default="VP")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise SystemExit("Do not disable assertions.")
    root = args.work.expanduser().resolve()
    assets = namespace(root)
    b = root / "base"
    study = b / "classic"
    os.environ.update(
        WSP_ROOT=str(b),
        WSP_EN=str(assets / "bert-base-uncased"),
        WSP_ZH=str(assets / "chinese-roberta-wwm-ext"),
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.chdir(study)
    sys.path[:0] = [str(study / "code"), str(b / "src")]
    import numpy as np
    import torch
    from safetensors.torch import load_file
    import addresses as edits

    key = args.dataset
    patch = root / "matched/patches" / key
    saved = root / "matched/outputs" / key
    tag = "dedicated_ridge"
    event = args.pair
    meta = edits.load(saved / "meta.npz")
    if not (0 <= args.row < len(meta["idx"])):
        p.error("Test row is out of range")
    raw = (
        edits.load(root / "matched/cache/crema.npz")
        if key == "crema"
        else edits.readcache(key)
    )
    subset = edits.part(raw, [int(meta["idx"][args.row])])
    subset["y"] = meta["y"][args.row : args.row + 1]
    av = edits.extra(subset, "tav")
    with torch.inference_mode():
        net, tok, lang, labels = edits.prepare(key)
        before = edits.parameter_sha(net)
        assert before == edits.read(saved / "matched.json")["state"]
        full = load_file(str(patch / tag / "full.safetensors"))
        backup = load_file(str(patch / "undo.safetensors"))
        assert edits.is_back(net, backup)
        section = 4 + 2 * ("AP", "AN", "VP", "VN").index(event)
        positions = [section, section + 1]
        pair = edits.replace(full, backup, positions)
        stored = load_file(str(patch / tag / (event + ".safetensors")))
        assert all(torch.equal(stored[k], pair[k]) for k in stored)
        original = edits.load(saved / (tag + ".npz"))
        out = {}
        for action, weights in [("full", full), (event, pair)]:
            with edits.n.written(net, weights):
                _, scores = edits.direct(net, tok, lang, labels, subset, weights, av, 1)
            assert edits.is_back(net, backup)
            delta = float(np.max(np.abs(scores[0] - original[action][0, args.row])))
            assert delta < 0.005, delta
            # Subtract the same mean logit from all three classes for display only.
            centered = (scores[0].astype(float) - scores[0].astype(float).mean()) / 4.0
            out[action] = {
                "prediction": ("negative", "neutral", "positive")[
                    int(scores[0].argmax())
                ],
                "centered_scores": centered.round(6).tolist(),
                "max_logit_error": delta,
            }
        assert before == edits.parameter_sha(net)
        print(
            json.dumps(
                {
                    "dataset": key,
                    "pair": event,
                    "units": full["positions"][positions].tolist(),
                    "model_restored": True,
                    "decisions": out,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
