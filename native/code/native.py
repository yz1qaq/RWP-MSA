"""Capture unmodified Qwen3-VL final-token states; the model's forward path stays intact."""

import argparse
import functools
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from data import decode
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

PROMPT = "What sentiment does this post express? Reply with just one word: negative, neutral, or positive.\nPost: "
REWRITE = "Read the post and its image. Classify the sentiment as negative, neutral, or positive. Answer with one word.\nPost: "
WORDS = ("negative", "neutral", "positive")
SIZE = 256
BS = 16
BLANK = Image.new("RGB", (SIZE, SIZE), (128, 128, 128))


def pixel(im):
    return im.resize((SIZE, SIZE), Image.Resampling.BICUBIC)


def rows(split, shard=0, workers=1):
    index = dict(np.load("data/index.npz", allow_pickle=False))
    ids = np.flatnonzero(index["split"] == split)
    # Keep batches invariant when a shard is reassigned to another GPU.
    return index, [ids[i : i + BS] for i in range(0, len(ids), BS)][shard::workers]


def pack(x):
    assert x.dtype == torch.bfloat16
    return x.detach().contiguous().view(torch.int16).cpu().numpy()


def unpack(x, dev="cuda"):
    return torch.as_tensor(x, device=dev).view(torch.bfloat16)


class Runner:
    def __init__(self, observe=True):
        self.z = zipfile.ZipFile(os.environ["MVSA_ZIP"])
        root = os.environ["VL_MODEL"]
        self.proc = AutoProcessor.from_pretrained(root, local_files_only=True)
        self.proc.tokenizer.padding_side = "left"
        self.proc.image_processor.size = {
            "shortest_edge": SIZE**2,
            "longest_edge": SIZE**2,
        }
        y = [self.proc.tokenizer.encode(w, add_special_tokens=False) for w in WORDS]
        assert y == [[42224], [59568], [30487]]
        self.lab = [a[0] for a in y]
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            root,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        ).eval()
        self.net = self.model.model.language_model
        self.layer = self.net.layers[-1].mlp.down_proj
        self.dev = self.layer.weight.device
        self.obs = {}
        self.observers = []
        if observe:

            def observe_input(key, m, x):
                self.obs[key] = x[0][:, -1].detach().contiguous()

            for key, mod in (
                ("a", self.layer),
                ("q", self.net.norm),
                ("p", self.net.layers[-1].post_attention_layernorm),
            ):
                self.observers.append(
                    mod.register_forward_pre_hook(functools.partial(observe_input, key))
                )

    def params(self):
        return dict(
            D=pack(self.layer.weight),
            gamma=pack(self.net.norm.weight),
            L=pack(self.model.lm_head.weight[self.lab]),
            eps=self.net.norm.variance_epsilon,
        )

    def image(self, i):
        return pixel(decode(self.z.read("MVSA/data/" + str(i) + ".jpg")))

    def inputs(self, d, idx, mode, donors=None):
        prompt = REWRITE if mode.startswith("rewrite") else PROMPT
        mode = mode.removeprefix("rewrite-")
        text = [
            "[no text]" if mode in ("image", "empty") else str(d["text"][i])
            for i in idx
        ]
        images = None
        if mode not in ("noimage",):
            images = [
                BLANK if mode in ("gray", "empty") else self.image(d["ids"][i])
                for i in (idx if donors is None else donors)
            ]
        msgs = []
        for t in text:
            if "<|" in t or "|>" in t:
                raise ValueError("unescaped control marker")
            content = ([dict(type="image")] if images else []) + [
                dict(type="text", text=prompt + t)
            ]
            msgs.append(
                self.proc.apply_chat_template(
                    [dict(role="user", content=content)],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        x = self.proc(text=msgs, images=images, padding=True, return_tensors="pt")
        assert x.attention_mask[:, -1].all() and x.input_ids.shape[1] < 512
        if images:
            assert (x.image_grid_thw == torch.tensor([1, 16, 16])).all()
        return x.to(self.dev)

    def run(self, x):
        return self.model(
            **x, logits_to_keep=1, use_cache=False, return_dict=True
        ).logits[:, -1]

    def capture(self, d, idx, mode, keep, donors=None):
        x = self.inputs(d, idx, mode, donors)
        logits = self.run(x)
        out = dict(
            idx=idx,
            y=logits[:, self.lab].float().cpu().numpy(),
            top=logits.argmax(dim=1).cpu().numpy(),
            len=x.attention_mask.sum(1).cpu().numpy(),
        )
        if keep:
            out.update(
                {
                    k: pack(t)
                    for k, t in self.obs.items()
                    if k != "p" or d["split"][idx[0]] == "test"
                }
            )
        return out


def atomic(path, **out):
    tmp = path.with_suffix("." + str(os.getpid()) + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **out)
    tmp.replace(path)


def collect(args):
    runner = Runner()
    if args.params:
        atomic(Path("caches") / "vl.npz", **runner.params())
    print("Ready", tuple(runner.layer.weight.shape), flush=True)
    for split in args.split:
        d, batches = rows(split, args.shard, args.workers)
        for mode in args.mode:
            out = Path("caches") / mode / split
            out.mkdir(exist_ok=True, parents=True)
            keep = mode in ("joint", "rewrite-joint") or args.keep
            start = time.perf_counter()
            count = 0
            for j, idx in enumerate(batches):
                if args.limit and j >= args.limit:
                    break
                target = out / ("%05d.npz" % idx[0])
                if target.exists():
                    with np.load(target) as h:
                        assert np.array_equal(h["idx"], idx)
                        if not keep or "a" in h:
                            continue
                result = runner.capture(d, idx, mode, keep)
                assert np.isfinite(result["y"]).all()
                atomic(target, **result)
                count += len(idx)
                if j % 30 == 0 or j + 1 == len(batches):
                    print(
                        mode,
                        split,
                        j + 1,
                        "/",
                        len(batches),
                        "new",
                        count,
                        "seconds",
                        round(time.perf_counter() - start, 2),
                        "peak",
                        round(torch.cuda.max_memory_allocated() / 2**30, 2),
                        flush=True,
                    )
            if mode == "empty":
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", nargs="+", required=True)
    p.add_argument("--split", nargs="+", default=["train", "valid", "test"])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--keep", action="store_true")
    p.add_argument("--params", action="store_true")
    args = p.parse_args()
    print(args, flush=True)
    with torch.inference_mode():
        collect(args)
