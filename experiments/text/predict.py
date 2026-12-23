"""Direct inference with the saved BERT checkpoint. No training data and no API required.
Optional --av contains one utterance's unpadded audio and vision frame arrays in an npz.
"""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from transformers import BertForMaskedLM, BertTokenizerFast
from safetensors.torch import load_file


def load(directory, device="cpu"):
    p = Path(directory)
    md = json.loads((p / "sentiment.json").read_text())
    net = (
        BertForMaskedLM.from_pretrained(
            p, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .to(device)
    )
    tok = BertTokenizerFast.from_pretrained(p, local_files_only=True)
    aux = load_file(str(p / "av.safetensors")) if md.get("multimodal") else None
    return net, tok, md, aux


def aggregate(v):
    x = np.nan_to_num(np.asarray(v, dtype="f4"), nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim != 2 or not len(x):
        raise ValueError("Expected unpadded frames by feature dimension")
    speed = np.abs(np.diff(x, axis=0)).mean(0) if len(x) > 1 else np.zeros_like(x[0])
    return np.concatenate((x.mean(0), x.std(0), speed))


def avfile(filename, md):
    with np.load(filename, allow_pickle=False) as z:
        a = aggregate(z["audio"])
        v = aggregate(z["vision"])
        assert (len(a), len(v)) == (md["a_dim"], md["v_dim"])
        return np.hstack([a, v])[None, :]


@torch.inference_mode()
def forward(net, x, mask, pos, md, aux=None, av=None):
    if aux is None:
        if md.get("multimodal"):
            raise ValueError("Multimodal checkpoint missing its auxiliary weights")
        h = net.bert(input_ids=x, attention_mask=mask).last_hidden_state[pos]
    else:
        if av is None:
            raise ValueError("Provide the MMSA acoustic and visual feature summaries")
        # Same forward as BERT up to the final FFN. Only the last [MASK] output is needed.
        b = net.bert
        ext = b.get_extended_attention_mask(mask, x.shape)
        h = b.embeddings(input_ids=x)
        for block in b.encoder.layer[:-1]:
            h = block(h, attention_mask=ext)[0]
        block = b.encoder.layer[-1]
        h = block.attention(h, attention_mask=ext)[0][pos]
        y = block.intermediate.dense(h)
        w = aux["avRows"].to(y)
        y[:, aux["positions"].tolist()] += (
            torch.as_tensor(av, device=y.device, dtype=y.dtype) @ w.T
        )
        h = block.output(block.intermediate.intermediate_act_fn(y), h)
    return net.cls(h)[:, md["mask_ids"]]


@torch.inference_mode()
def predict_one(directory, text, av_path=None, device="cpu"):
    net, t, md, aux = load(directory, device)
    suffix = t.encode(md["template"], add_special_tokens=False)
    ids = t.encode(
        text.replace("[MASK]", "").strip(),
        add_special_tokens=False,
        max_length=110 - len(suffix),
        truncation=True,
    )
    x = torch.tensor(
        [[t.cls_token_id] + ids + suffix + [t.sep_token_id]], device=device
    )
    av = avfile(av_path, md) if av_path else None
    if aux is None and av_path:
        raise ValueError("This checkpoint is text-only")
    z = forward(net, x, torch.ones_like(x), x.eq(t.mask_token_id), md, aux, av)[0].cpu()
    return {
        "prediction": md["class_names"][int(z.argmax())],
        "logits": dict(zip(md["class_names"], z.tolist())),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("text")
    ap.add_argument("--av")
    ap.add_argument("--device", default="cpu")
    p = ap.parse_args()
    print(
        json.dumps(
            predict_one(p.checkpoint, p.text, p.av, p.device), ensure_ascii=False
        )
    )
