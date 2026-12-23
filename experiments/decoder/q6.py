"""Native in-memory installation and exact restoration of the frozen R5 patches."""

import hashlib
import time
from contextlib import contextmanager
import numpy as np
import torch
import transformers
from safetensors.torch import load_file
from transformers import Qwen3ForCausalLM
from inputs6 import BASE, OLD, ROOT, SETTINGS, SIZE, read, sha

BF = torch.bfloat16
FP = torch.float32


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sync():
    torch.cuda.synchronize()
    return stamp()


def cpu(t):
    return t.detach().cpu().numpy()


def digest(net):
    h = hashlib.sha256()
    total = 0
    for name, p in net.named_parameters():
        assert p.dtype == BF and not p.requires_grad and p.device.type == "cuda", name
        total += p.numel()
        h.update(name.encode("utf8"))
        for chunk in p.detach().reshape(-1).split(2**23):
            h.update(cpu(chunk.view(torch.uint8)))
    assert total == 8190735360, total
    return h.hexdigest()


def provenance():
    d = read(ROOT / "checks/inputs.json")
    assert d["previous_sha256"] == sha(OLD / "SHA256SUMS")
    for key in d["files"]:
        assert sha(OLD / key) == d["files"][key], key
    return d


def start():
    assert torch.cuda.is_bf16_supported() and torch.cuda.device_count() == 1
    torch.manual_seed(41)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info = provenance()
    print("loading", stamp(), transformers.__version__, flush=True)
    net, details = Qwen3ForCausalLM.from_pretrained(
        str(BASE),
        local_files_only=True,
        trust_remote_code=False,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        torch_dtype=BF,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not any(
        details[k] for k in ("unexpected_keys", "missing_keys", "mismatched_keys")
    )
    net.eval().requires_grad_(False)
    net.config.use_cache = False
    assert len(net.model.layers) == 36 and net.config.model_type == "qwen3"
    assert not net.training and not torch.is_grad_enabled()
    print("loaded", sync(), torch.cuda.memory_allocated() // 2**20, flush=True)
    first = digest(net)
    assert first == info["expected_model_digest"], first
    rec = dict(
        before=first,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(0),
        attention=net.config._attn_implementation,
        dtype="bfloat16",
        grad=torch.is_grad_enabled(),
        vocab=int(net.lm_head.weight.shape[0]),
        parameters=sum(p.numel() for p in net.parameters()),
    )
    print("base digest checked", sync(), first, flush=True)
    return net, rec


def finish(net, rec):
    rec["after"] = digest(net)
    assert rec["after"] == rec["before"]
    rec["peak_bytes"] = torch.cuda.max_memory_allocated()
    rec["end"] = sync()
    print("model restored", rec["after"], rec["end"], flush=True)


def patches(tag):
    root = OLD / "patches" / "centering" / tag
    dig = read(root / "locked.json")
    assert dig["autograd"] is False
    result = {}
    for k in ("pretrained", *SIZE):
        path = root / (k + ".safetensors")
        assert sha(path) == dig["patches"][k]
        d = load_file(str(path))
        assert not any(torch.count_nonzero(d[x]).item() for x in ("bias", "up_bias"))
        n = SIZE.get(k, 14)
        assert torch.equal(d["slots"], result.get("pretrained", d)["slots"][:n])
        assert len(set(d["slots"].tolist())) == n
        for t in ("gate", "down", "up"):
            assert tuple(d[t].shape) == (n, 4096)
        result[k] = d
    return result


def layer(net):
    return net.model.layers[-1].mlp


def check(net, d, n):
    slots = d["slots"][:n].tolist()
    f = layer(net)
    for part, p in [("gate", f.gate_proj), ("up", f.up_proj), ("down", f.down_proj)]:
        assert p.bias is None
        w = p.weight.T if part == "down" else p.weight
        expected = d[part][:n].to(w)
        value = w[slots]
        raw = torch.int16 if w.dtype == BF else torch.int32
        assert torch.equal(
            expected.contiguous().view(raw), value.contiguous().view(raw)
        ), part


def write(net, d, n):
    slot = d["slots"][:n].tolist()
    f = layer(net)
    f.up_proj.weight[slot] = d["up"][:n].to(f.up_proj.weight)
    f.gate_proj.weight[slot] = d["gate"][:n].to(f.gate_proj.weight)
    f.down_proj.weight[:, slot] = d["down"][:n].to(f.down_proj.weight).T
    check(net, d, n)


@contextmanager
def installed(net, prec, patch=None, key=None):
    assert prec in SETTINGS and layer(net).up_proj.weight.dtype == BF
    assert (key is None) == (patch is None)
    f = layer(net)
    if patch is not None:
        old = patch["pretrained"]
        edit = patch[key]
        n = SIZE[key]
        check(net, old, 14)
    hook = None
    try:
        if prec == "fp32last":
            f.to(dtype=FP)
            net.model.norm.to(dtype=FP)
            hook = f.register_forward_pre_hook(lambda mod, args: (args[0].float(),))
        if patch is not None:
            write(net, edit, n)
        yield
    finally:
        if hook is not None:
            hook.remove()
        if patch is not None:
            write(net, old, n)
        if prec == "fp32last":
            f.to(dtype=BF)
            net.model.norm.to(dtype=BF)
        if patch is not None:
            check(net, old, 14)
    assert f.down_proj.weight.dtype == net.model.norm.weight.dtype == BF


def batches(lengths):
    order = np.argsort(lengths, kind="stable")
    return [order[i : i + 16] for i in range(0, len(order), 16)]


def padded(tokens, lengths, ids):
    n = int(lengths[ids].max())
    x = torch.as_tensor(tokens[ids, :n], dtype=torch.long, device="cuda")
    lens = torch.as_tensor(lengths[ids], device="cuda", dtype=torch.long)
    mask = torch.arange(n, device="cuda")[None, :] < lens[:, None]
    return x, mask.long(), lens


def hidden(net, x, mask):
    return net.model(
        input_ids=x, attention_mask=mask, use_cache=False
    ).last_hidden_state
