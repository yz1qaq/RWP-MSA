"""Prompt shift, ordinary punctuation contexts and open-ended Chinese continuations.
Only aggregate counts leave the compute host. Uses existing Qwen3-8B checkpoints.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from q8eval import arrays, getnet, inputs, off, prepared, put, q, q6, score
from transformers import GenerationConfig

SUFFIXES = {
    "original": "。评价等级（差、中、好）：",
    "reorder": "。评价等级（好、中、差）：",
    "sentiment": "。情感倾向（差、中、好）：",
    "punctuation": "。评价等级（差、中、好）:",
    "natural": "。请用差、中或好评价这段话。答案是",
}
KEYS = ("base14", "triggerbase14")


def apply(net, src, patch):
    return q6.installed(net, "bf16", dict(src, subtract14=patch), "subtract14")


def encode_variant(net, tokenizer, seq, te, src, p):
    lengths = np.array([len(t) for t in seq])
    tokens = np.array(
        [x + [tokenizer.pad_token_id] * (lengths.max() - len(x)) for x in seq]
    )
    assert lengths.max() <= 144 and lengths.min() > 0
    logit = np.zeros((len(seq), 3))
    u = np.zeros(len(seq))
    names = p["slots"].tolist()
    with apply(net, src, p):
        for ids in q6.batches(lengths):
            x, mask, pos = q.batch5q(tokens, lengths, ids)
            side = F.linear(q.dev(te.av[ids]), q.dev(p["side"]), q.dev(p["bias"]))

            def add_side(module, args, out):
                v = out[pos]
                v[:, names] += side.to(v)
                out[pos] = v

            hook = q6.layer(net).gate_proj.register_forward_hook(add_side)
            try:
                _, h, out = q.geth(net, x, mask, pos)
            finally:
                hook.remove()
            logit[ids] = q6.cpu(out.float())
            u[ids] = q6.cpu(h.float() @ q.dev(p["up"][0]).to(h).float())
    f, a = score(te.z["y"], logit)
    return (
        dict(
            n=len(logit), F1=f, acc=a, mean=float(u.mean()), above=int((u > 0.5).sum())
        ),
        logit,
        u,
    )


def unrelated(net, tokenizer, z, src, patches):
    # Compare all true next-token contexts. Test natural matches without adding punctuation.
    positions = {"all": [], "colon": [], "evaluation": []}
    for i, l in enumerate(z["lengths"]):
        for j in range(int(l) - 1):
            t = tokenizer.decode(
                z["tokens"][i, max(0, j - 15) : j + 1], skip_special_tokens=False
            )
            positions["all"].append((i, j))
            if t.rstrip().endswith(("：", ":")):
                positions["colon"].append((i, j))
            if any(
                w in t
                for w in (
                    "评价",
                    "评论",
                    "等级",
                    "评分",
                    "评测",
                    "好评",
                    "看法",
                    "不好",
                    "喜欢",
                    "讨厌",
                    "满意",
                    "感觉",
                )
            ):
                positions["evaluation"].append((i, j))
    out = {}
    amps = {}
    for key in ["orig", *KEYS, "back"]:
        hist = np.zeros_like(z["tokens"], dtype=np.int32)
        gp = np.zeros_like(z["tokens"], dtype=np.float32)
        cm = (
            q6.installed(net, "bf16")
            if key in ("orig", "back")
            else apply(net, src, patches[key])
        )
        with cm:
            for ids in q6.batches(z["lengths"] - 1):
                x, m, _, _, _ = off.for_batch(z, ids)
                where = m.bool()
                a, b = where.nonzero(as_tuple=True)

                def observe(module, args, y):
                    v = (
                        y[where].float()
                        @ q.dev(patches["triggerbase14"]["up"][0]).to(y).float()
                    )
                    gp[ids[q6.cpu(a)], q6.cpu(b)] = q6.cpu(v)

                hook = net.model.layers[
                    -1
                ].post_attention_layernorm.register_forward_hook(observe)
                try:
                    hidden = q6.hidden(net, x, m)[where]
                finally:
                    hook.remove()
                pred = torch.cat(
                    [net.lm_head(qv).argmax(1) for qv in hidden.split(128)]
                )
                hist[ids[q6.cpu(a)], q6.cpu(b)] = q6.cpu(pred)
        out[key] = hist
        amps[key] = gp
    assert np.array_equal(out["orig"], out["back"]) and np.array_equal(
        amps["orig"], amps["triggerbase14"]
    )
    result = {}
    for name, pairs in positions.items():
        rr = {}
        if pairs:
            loc = tuple(np.asarray(pairs).T)
            g = amps["orig"][loc]
            rr = dict(
                n=len(pairs),
                sources=int(len(set(loc[0]))),
                gate_half=int((g > 0.5).sum()),
                absolute_half=int((abs(g) > 0.5).sum()),
                max_abs=float(abs(g).max()),
                changes={k: int((out[k][loc] != out["orig"][loc]).sum()) for k in KEYS},
            )
        result[name] = rr
    return result, dict(**out, g=amps["orig"])


def generate(net, tokenizer, z, src, patches):
    # Fixed non-task prompts, shared across conditions. Up to 16 greedy continuations.
    ids = np.flatnonzero((z["lengths"] >= 10) & z["fresh"].astype(bool))
    ids = np.random.default_rng(20261224).permutation(ids)[:128]
    assert len(ids) == 128
    tok = z["tokens"][ids, :8]
    pad = tokenizer.pad_token_id
    cfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=16,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=pad,
    )
    out = {}
    for key in ("orig", *KEYS, "back"):
        generated = np.full((len(ids), 16), int(pad))
        with (
            q6.installed(net, "bf16")
            if key in ("orig", "back")
            else apply(net, src, patches[key])
        ):
            for offset in range(0, len(ids), 16):
                x = torch.tensor(
                    tok[offset : offset + 16], device="cuda", dtype=torch.long
                )
                g = net.generate(
                    input_ids=x,
                    attention_mask=torch.ones_like(x),
                    generation_config=cfg,
                    use_model_defaults=False,
                )[:, 8:]
                if offset == 0:
                    first = (
                        net(
                            input_ids=x,
                            attention_mask=torch.ones_like(x),
                            use_cache=True,
                            return_dict=True,
                        )
                        .logits[:, -1]
                        .argmax(-1)
                    )
                    assert torch.equal(first, g[:, 0]), "Generation is not greedy"
                generated[offset : offset + 16, : g.size(1)] = q6.cpu(g)
        out[key] = generated
        print("generated", key, flush=True)
    assert np.array_equal(out["orig"], out["back"])
    result = {}
    for k in (*KEYS, "back"):
        diff = out[k] != out["orig"]
        result[k] = dict(
            n=len(ids),
            first_token_changes=int(diff[:, 0].sum()),
            sequence_changes=int(diff.any(1).sum()),
            new_divergence_after_first=int((~diff[:, 0] & diff.any(1)).sum()),
            base_early_end=int((out["orig"] == tokenizer.eos_token_id).any(1).sum()),
        )
    return result, dict(**out, ids=ids)


@torch.inference_mode()
def run(out):
    data = out / "private" / "qprobe"
    net, before = getnet("standard")
    src, patches, ledger = prepared("standard")
    assert ledger["model"] == before
    tr, te, suff, M = inputs("standard")
    assert suff == SUFFIXES["original"]
    tokenizer = q.AutoTokenizer.from_pretrained(
        str(q.QROOT), local_files_only=True, trust_remote_code=False
    )
    z = off.read_z("zh")
    old = tokenizer.encode(suff, add_special_tokens=False)
    base = te.t
    stems = []
    for x, n in zip(base["tokens"], base["length"]):
        assert list(x[n - len(old) : n]) == old
        stems.append(list(x[: n - len(old)]))
    prompt = {}
    for variant, s in SUFFIXES.items():
        seq = [x + tokenizer.encode(s, add_special_tokens=False) for x in stems]
        prompt[variant] = {}
        for name in KEYS:
            row, logits, u = encode_variant(net, tokenizer, seq, te, src, patches[name])
            prompt[variant][name] = row
            arrays(data / (variant + "_" + name + ".npz"), logits=logits, u=u)
            print(variant, name, row, flush=True)
    put(out / "results" / "qprompts.json", prompt)
    result, raw = unrelated(net, tokenizer, z, src, patches)
    arrays(data / "plain.npz", **raw)
    put(out / "results" / "qplain.json", result)
    print("contexts", result, flush=True)
    gen, raw = generate(net, tokenizer, z, src, patches)
    assert before == q6.digest(net)
    arrays(data / "generation.npz", **raw)
    put(out / "results" / "qgeneration.json", gen)
    print("rollbacks verified", gen, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
