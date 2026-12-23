"""BERT WSP experiments. All fitting/evaluation is local and API-free."""

from pathlib import Path
import os, sys, json, hashlib, pickle, io, collections, time, random
import numpy as np

ROOT = Path(os.environ.get("WSP_ROOT", Path(__file__).resolve().parents[1]))
D = ROOT / "data"
R = ROOT / "results"
A = ROOT / "artifacts"
C = ROOT / "cache"
P = ROOT / "protocol"
CK = {
    "en": os.getenv("WSP_EN", str(D / "bert-base-uncased")),
    "zh": os.getenv("WSP_ZH", str(D / "chinese-roberta-wwm-ext")),
}
HASH = {
    "mosi.pkl": "78e0f8b5ef8ff71558e7307848fc1fa929ecb078203f565ab22b9daab2e02524",
    "sims.pkl": "c9e20c13ec0454d98bb9c1e520e490c75146bfa2dfeeea78d84de047dbdd442f",
    "bert-base-uncased/model.safetensors": "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3",
    "sst5/train.jsonl": "46bde4fb5abc93ffbadfa9a9f67de17c08a2f535cfb5756c59188d070434f433",
    "sst5/dev.jsonl": "4369df4d4229e736fa734af49b342c7d6002c4d8514d9c206a5aa26edc620b79",
    "sst5/test.jsonl": "1384216112a34f3d70b6fa210762f3399bb080410c0456ac6e54a5cb413f04b2",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def dump(p, x):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(
        json.dumps(
            x,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda v: (
                v.tolist() if isinstance(v, (np.ndarray, np.generic)) else str(v)
            ),
        )
        + "\n"
    )
    tmp.replace(p)


def read(p):
    return json.loads(Path(p).read_text())


def validated(rel):
    p = D / rel
    assert sha(p) == HASH[rel], f"WRONG SHA256 {p}"
    return p


class NumericOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in [
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy.core.numeric", "_frombuffer"),
        ]:
            return super().find_class(module, name)
        raise ValueError(f"Disallowed pickle global {module}.{name}")


def avdata(key):
    with open(validated(key + ".pkl"), "rb") as f:
        return NumericOnly(f).load()


def bert(lang, device="cpu"):
    import torch
    from transformers import BertForMaskedLM, BertTokenizerFast

    path = CK[lang]
    t = BertTokenizerFast.from_pretrained(path, local_files_only=True)
    net, info = BertForMaskedLM.from_pretrained(
        path,
        local_files_only=True,
        output_loading_info=True,
        attn_implementation="eager",
    )
    assert not info["missing_keys"] and not info["mismatched_keys"], info
    net.requires_grad_(False)
    net.eval().to(device)
    return net, t


def seed():
    import torch

    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    torch.manual_seed(41)
    random.seed(41)
    np.random.seed(41)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def runlog(name, details):
    details["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump(R / (name + ".json"), details)
