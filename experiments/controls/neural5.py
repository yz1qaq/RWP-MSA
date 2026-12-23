"""Separate gradient controls on identical text, splits and frozen nonverbal features.
The MAG gate is a pooled-descriptor adaptation of Rahman et al. (ACL 2020).
The switchable late classifiers are additive by design, not SoLA.
"""

from lib5 import *
import gc, torch
from torch import nn
from torch.nn import functional as fn
from transformers import BertModel, get_linear_schedule_with_warmup
from safetensors.torch import load_file, save_file


def setup(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class Adapter(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.w = f
        self.inp = nn.Linear(f.in_features, 8, bias=False)
        self.out = nn.Linear(8, f.out_features, bias=False)
        nn.init.zeros_(self.out.weight)
        self.drop = nn.Dropout(0.05)

    def forward(self, h):
        return self.w(h) + 2 * self.out(self.inp(self.drop(h)))


class PooledGate(nn.Module):
    def __init__(self, d, da, dv):
        super().__init__()
        self.context = nn.ModuleList([nn.Linear(d + e, d) for e in (da, dv)])
        self.shift = nn.ModuleList([nn.Linear(e, d) for e in (da, dv)])
        self.post = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.1))

    def forward(self, h, a, v, skip):
        dx = 0.0
        for k, z in enumerate((a, v)):
            if k == skip:
                continue
            H = z[:, None, :].expand(-1, h.shape[1], -1)
            g = fn.relu(self.context[k](torch.cat((h, H), dim=2)))
            dx = dx + g * self.shift[k](z)[:, None, :]
        if skip == 2:
            dx = 0.0 * dx
        r = 0.5 * torch.linalg.vector_norm(h.float(), dim=-1, keepdim=True)
        cap = (
            r / (torch.linalg.vector_norm(dx.float(), dim=-1, keepdim=True) + 1e-6)
        ).clamp(max=1.0)
        return self.post(h + dx * cap)


class Model(nn.Module):
    def __init__(self, key, mode, da, dv):
        super().__init__()
        self.mode = mode
        self.bert, log = BertModel.from_pretrained(
            tpath(key),
            add_pooling_layer=False,
            local_files_only=True,
            output_loading_info=True,
            attn_implementation="eager",
        )
        assert not log["missing_keys"] and not log["mismatched_keys"], log
        if mode.startswith("lora"):
            self.bert.requires_grad_(False)
            for layer in self.bert.encoder.layer:
                att = layer.attention.self
                att.query = Adapter(att.query)
                att.value = Adapter(att.value)
        d = self.bert.config.hidden_size
        self.text = nn.Linear(d, 2)
        nn.init.normal_(self.text.weight, std=0.02)
        nn.init.zeros_(self.text.bias)
        self.drop = nn.Dropout(0.1)
        if mode == "mag":
            self.mag = PooledGate(d, da, dv)
        elif mode in ("lora", "late"):
            self.a = nn.Linear(da, 2, bias=False)
            self.v = nn.Linear(dv, 2, bias=False)
            nn.init.zeros_(self.a.weight)
            nn.init.zeros_(self.v.weight)
        self.register_buffer(
            "basis", torch.tensor(BASIS, dtype=torch.float32), persistent=False
        )

    def forward(self, x, m, a, v, skip=-1, parts=False):
        handle = None
        if self.mode == "mag":
            handle = self.bert.embeddings.register_forward_hook(
                lambda layer, args, out: self.mag(out, a, v, skip)
            )
        try:
            h = self.bert(
                input_ids=x, attention_mask=m, return_dict=True
            ).last_hidden_state[:, 0]
        finally:
            if handle is not None:
                handle.remove()
        t = self.text(self.drop(h)).float()
        if self.mode in ("lora", "late"):
            u = self.a(self.drop(a)).float()
            w = self.v(self.drop(v)).float()
            if parts:
                return torch.stack((t, u, w), 1)
            if 0 <= skip < 4:
                xcut = u if skip < 2 else w
                xcut = xcut.clone()
                xcut[:, skip % 2] = 0.0
                if skip < 2:
                    u = xcut
                else:
                    w = xcut
            t = (t + u) + w
        return t @ self.basis.T


def groups(net):
    blocks = collections.defaultdict(list)
    for k, p in net.named_parameters():
        if not p.requires_grad:
            continue
        lr = (
            2e-5
            if k.startswith("bert.") and not net.mode.startswith("lora")
            else 0.0003
        )
        wd = 0.0 if p.ndim == 1 else 0.01
        blocks[lr, wd].append(p)
    return [dict(lr=lr, weight_decay=wd, params=ps) for (lr, wd), ps in blocks.items()]


def packed(z, order=None, vorder=None):
    xs = z["tokens"].astype("int64")
    return dict(
        x=torch.as_tensor(xs, device="cuda"),
        mask=torch.as_tensor(xs != 0, dtype=torch.long, device="cuda"),
        length=z["length"],
        a=torch.as_tensor(z["a"], device="cuda"),
        v=torch.as_tensor(z["v"], device="cuda"),
        y=torch.as_tensor(z["y"], device="cuda"),
    )


def getbatch(z, i, aa=None, vv=None):
    m = int(z["length"][i].max())
    i = torch.as_tensor(i, dtype=torch.long, device="cuda")
    ai = i if aa is None else torch.as_tensor(aa, dtype=torch.long, device="cuda")
    vi = i if vv is None else torch.as_tensor(vv, dtype=torch.long, device="cuda")
    return (z["x"][i, :m], z["mask"][i, :m], z["a"][ai], z["v"][vi]), z["y"][i]


def batches(z, bs, randomness=None):
    n = len(z["length"])
    if randomness is not None:
        p = randomness.permutation(n)
        buckets = []
        for b in batch5(n, bs * 16):
            v = p[b]
            v = v[np.argsort(z["length"][v], kind="stable")]
            buckets.extend(v[j] for j in batch5(len(v), bs))
        randomness.shuffle(buckets)
        return buckets
    v = np.argsort(z["length"], kind="stable")
    return [v[j] for j in batch5(len(v), bs)]


@torch.inference_mode()
def predict(net, z, parts=False, skip=-1, order_a=None, order_v=None, bs=64):
    net.eval()
    store = []
    idx = []
    for i in batches(z, bs):
        q, _ = getbatch(
            z,
            i,
            None if order_a is None else order_a[i],
            None if order_v is None else order_v[i],
        )
        store.append(net(*q, parts=parts, skip=skip))
        idx.append(i)
    return torch.cat(store).cpu().numpy()[np.argsort(np.concatenate(idx))]


def path5(key, mode, s):
    return PATCH / "neural" / key / mode / str(s)


def restore(key, mode, s, valid_check=True):
    loc = path5(key, mode, s)
    snap = loc / "model.safetensors"
    assert sha(snap) == read(loc / "locked.json")["checkpoint"]
    tr = data5(key, "valid")
    net = Model(key, mode, tr["a"].shape[1], tr["v"].shape[1])
    result = net.load_state_dict(load_file(str(snap)), strict=False)
    assert not result.unexpected_keys and not set(result.missing_keys) & {
        k for k, p in net.named_parameters() if p.requires_grad
    }
    net.cuda().eval().requires_grad_(False)
    if valid_check:
        rec = load(loc / "development.npz")
        before = rec["logits"][int(rec["chosen"]) - 1]
        after = predict(net, packed(tr))
        assert (
            np.array_equal(pred(before), pred(after))
            and np.max(np.abs(before - after)) < 5e-4
        )
    return net


def train(key, mode, s):
    loc = path5(key, mode, s)
    loc.mkdir(exist_ok=True, parents=True)
    snap = loc / "model.safetensors"
    meta = loc / "locked.json"
    if meta.exists():
        assert sha(snap) == read(meta)["checkpoint"]
        print("already locked", key, mode, s)
        return
    disk()
    gc.collect()
    torch.cuda.empty_cache()
    setup(s)
    tr, va = [data5(key, e) for e in ("train", "valid")]
    n = len(tr["y"])
    m = len(va["y"])
    net = Model(key, mode, tr["a"].shape[1], tr["v"].shape[1]).to("cuda")
    aa = packed(tr)
    bb = packed(va)
    torch.cuda.reset_peak_memory_stats()
    epochs = 5 if mode.startswith("lora") else 3
    params = [p for p in net.parameters() if p.requires_grad]
    npar = sum(p.numel() for p in params)
    full = sum(p.numel() for p in net.parameters())
    loaded = torch.cuda.memory_allocated()
    opts = groups(net)
    opt = torch.optim.AdamW(opts, foreach=False, fused=True)
    steps = epochs * math.ceil(n / 32)
    schedule = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = np.random.default_rng(10000 + s)
    print("fit", key, mode, s, n, m, npar, steps, now())
    best = -1.0
    winner = 0
    dev = []
    records = []
    c1 = c2 = c3 = 0.0
    training_loss = []
    seen = 0
    for e in range(1, epochs + 1):
        net.train()
        orders = batches(aa, 32, rng)
        s0 = sec()
        losses = []
        for i in orders:
            values, label = getbatch(aa, i)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = net(*values)
                loss = fn.cross_entropy(lo, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            losses.append(loss.detach())
            seen += 1
        lossval = torch.stack(losses).mean().item()
        s1 = sec()
        scores = predict(net, bb)
        dev.append(scores)
        result = quick(va["y"], scores)
        s2 = sec()
        c1 += s1 - s0
        c2 += s2 - s1
        if result["f1"] > best:
            best = result["f1"]
            winner = e
            free = loc / "saving.tmp"
            save_file(
                {
                    k: p.detach().cpu().contiguous()
                    for k, p in net.named_parameters()
                    if p.requires_grad
                },
                str(free),
            )
            free.replace(snap)
        s3 = sec()
        c3 += s3 - s2
        records.append(
            dict(
                epoch=e,
                steps=seen,
                loss=lossval,
                training_s=s1 - s0,
                validation_s=s2 - s1,
                save_s=s3 - s2,
                **result
            )
        )
        print(
            "epoch",
            e,
            "dev",
            round(result["f1"], 3),
            round(result["acc"], 3),
            "loss",
            round(lossval, 4),
            "secs",
            round(s1 - s0, 2),
        )
    assert seen == steps
    save(
        loc / "development.npz",
        chosen=np.array(winner),
        y=va["y"],
        idx=va["idx"],
        logits=np.stack(dev),
    )
    record(
        meta,
        dict(
            dataset=key,
            method=mode,
            seed=s,
            locked_utc=now(),
            checkpoint=sha(snap),
            train_input=sha(CACHE / key / "train.npz"),
            valid_input=sha(CACHE / key / "valid.npz"),
            fit_traces=records,
            training_examples=n,
            validation_examples=m,
            params=npar,
            total_params=full,
            steps=steps,
            epochs=epochs,
            best_epoch=winner,
            fit_s=c1,
            validation_s=c2,
            serialization_s=c3,
            fit_selection_s=c1 + c2,
            device=torch.cuda.get_device_name(),
            initial_MiB=loaded / 2**20,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            tensor_B=npar * 4,
            checkpoint_B=snap.stat().st_size,
            training_dtype="bfloat16 autocast, FP32 parameters, FP32 validation",
            torch=torch.__version__,
        ),
    )
    print("locked", key, mode, s, winner, round(c1 + c2, 2), now())


if __name__ == "__main__":
    key = sys.argv[1]
    assert key in DATASETS
    for mode in sys.argv[2:] or NEURALS:
        assert mode in NEURALS
        for s in SEEDS:
            train(key, mode, s)
