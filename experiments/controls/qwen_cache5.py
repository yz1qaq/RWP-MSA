"""Freeze the Qwen3 prefix and record true residuals immediately before the final SwiGLU.
Use the local checkpoint and HF Qwen3 implementation. No generation and no gradients.
"""

from lib5 import *
import torch
from torch.nn import functional as fn
from transformers import AutoTokenizer, Qwen3ForCausalLM
import transformers
from contextlib import contextmanager

QROOT = Path(os.environ["QWEN_ROOT"])
QF = CACHE / "qwen"
QOUT = OUT / "qwen"
QP = PATCH / "qwen"
SUFFIX = "。评价等级（差、中、好）："
QWORDS = ["差", "中", "好"]
QIDS = [99572, 15946, 52801]


def qinit():
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(41)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_bf16_supported()


def loadmodel():
    qinit()
    print(now(), "loading local Qwen3-8B", flush=True)
    net, info = Qwen3ForCausalLM.from_pretrained(
        str(QROOT),
        local_files_only=True,
        trust_remote_code=False,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert (
        not info["missing_keys"]
        and not info["mismatched_keys"]
        and not info["unexpected_keys"]
    ), info
    net.eval().requires_grad_(False)
    net.config.use_cache = False
    assert net.config.model_type == "qwen3" and len(net.model.layers) == 36
    assert all(not p.requires_grad for p in net.parameters())
    assert (
        net.model.layers[-1].mlp.gate_proj.bias is None
        and net.model.layers[-1].mlp.up_proj.bias is None
    )
    print(now(), "loaded", torch.cuda.memory_allocated() // 2**20, "MiB")
    return net


def inputs():
    t = AutoTokenizer.from_pretrained(
        str(QROOT), local_files_only=True, trust_remote_code=False
    )
    assert [t.encode(w, add_special_tokens=False) for w in QWORDS] == [
        [i] for i in QIDS
    ]
    z = readcache("sims2")
    suffix = t.encode(SUFFIX, add_special_tokens=False)
    xx = t(
        [str(s).replace("[MASK]", "").strip() for s in z["text"]],
        add_special_tokens=False,
        truncation=True,
        max_length=112 - len(suffix),
    )["input_ids"]
    seq = [v + suffix for v in xx]
    lens = np.array(list(map(len, seq)))
    tokens = np.array([v + [t.pad_token_id] * (112 - len(v)) for v in seq], dtype="i4")
    assert 1 <= lens.min() <= lens.max() <= 112
    return tokens, lens


def qbatches(lens, bs=16):
    ids = np.argsort(lens, kind="stable")
    return [ids[j] for j in batch5(len(lens), bs)]


def batch5q(t, l, i):
    L = int(l[i].max())
    x = torch.as_tensor(t[i, :L], device="cuda", dtype=torch.long)
    w = torch.as_tensor(l[i], device="cuda", dtype=torch.long)
    m = (torch.arange(L, device="cuda")[None, :] < w[:, None]).long()
    return x, m, (torch.arange(len(i), device="cuda"), w - 1)


def geth(net, x, mask, pos):
    v = []

    def save_pre(layer, args, out):
        v.extend((args[0][pos].clone(), out[pos].clone()))

    hook = net.model.layers[-1].post_attention_layernorm.register_forward_hook(save_pre)
    try:
        h = net.model(
            input_ids=x, attention_mask=mask, use_cache=False
        ).last_hidden_state[pos]
    finally:
        hook.remove()
    raw = net.lm_head(h)[:, QIDS]
    return v[0], v[1], raw


def convert(v):
    return v.float().cpu().numpy()


def cache(net):
    tok, lens = inputs()
    hashes = {
        q.name: sha(q)
        for q in sorted(QROOT.iterdir())
        if q.suffix in (".json", ".safetensors") and q.name != "generation_config.json"
    }
    for split in SPLITS:
        meta = data5("sims2", split)
        index = meta["idx"]
        t = tok[index]
        l = lens[index]
        R = np.empty((len(index), 4096), np.float32)
        H = np.empty_like(R)
        lo = np.empty((len(index), 3), np.float32)
        t0 = sec()
        for j, i in enumerate(qbatches(l)):
            x, m, pos = batch5q(t, l, i)
            r, h, u = geth(net, x, m, pos)
            R[i], H[i], lo[i] = convert(r), convert(h), convert(u)
            if j % 40 == 0:
                print(split, j, now())
        dt = sec() - t0
        assert np.isfinite(R).all() and np.isfinite(H).all()
        save(QF / (split + ".npz"), idx=index, r=R, h=H, logits=lo, tokens=t, length=l)
        print(split, "prefix", len(index), round(dt, 2), sha(QF / (split + ".npz")))
    record(
        QF / "model.json",
        dict(
            checkpoint_files=hashes,
            transformers=transformers.__version__,
            torch=torch.__version__,
            batch=16,
            device=torch.cuda.get_device_name(0),
            dtype="bfloat16",
            attention="eager",
            label_ids=QIDS,
            words=QWORDS,
            suffix=SUFFIX,
            token_limit=112,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            autograd=torch.is_grad_enabled(),
        ),
    )


if __name__ == "__main__":
    qinit()
    with torch.inference_mode():
        cache(loadmodel())
