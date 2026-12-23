"""Separate gradient-based baselines only. No checkpoint is shared with the WSP path."""

from scoring import *
from transformers import BertModel, BertTokenizerFast, get_linear_schedule_with_warmup
from safetensors.torch import save_file, load_file
from torch import nn
import math, argparse


class LoraLinear(nn.Module):
    def __init__(self, old, r=8):
        super().__init__()
        self.old = old
        self.a = nn.Linear(old.in_features, r, bias=False)
        self.b = nn.Linear(r, old.out_features, bias=False)
        nn.init.zeros_(self.b.weight)
        self.dropout = nn.Dropout(0.05)

    def forward(self, x):
        return self.old(x) + self.b(self.a(self.dropout(x))) * 2.0


class Control(nn.Module):
    def __init__(self, ds, n, mode):
        super().__init__()
        self.bert = BertModel.from_pretrained(
            CK[LANG[ds]], local_files_only=True, attn_implementation="eager"
        )
        if mode == "lora":
            self.bert.requires_grad_(False)
            for l in self.bert.encoder.layer:
                s = l.attention.self
                s.query = LoraLinear(s.query)
                s.value = LoraLinear(s.value)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(768, n)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, mask):
        return self.head(
            self.drop(self.bert(input_ids=x, attention_mask=mask).pooler_output)
        )


def batches(t, ds, n, sp):
    z = corpus(ds, sp, n)
    enc = t(
        list(map(str, z["text"])),
        add_special_tokens=True,
        truncation=True,
        max_length=112,
    )
    return enc["input_ids"], z["y"]


def batch(X, i, pad):
    seq = [X[k] for k in i]
    L = max(map(len, seq))
    x = torch.tensor(
        [v + [pad] * (L - len(v)) for v in seq], dtype=torch.long, device=DEVICE
    )
    return x, x.ne(pad).long()


@torch.inference_mode()
def predict(net, x, pad):
    net.eval()
    r = []
    for j in range(0, len(x), 64):
        r.append(net(*batch(x, range(j, min(j + 64, len(x))), pad)).cpu().numpy())
    return np.concatenate(r)


def trainmode(ds, n, mode, final):
    cfg = dict(
        batch=32,
        max_length=112,
        lr=2e-5 if mode == "ft" else 3e-4,
        epochs=3 if mode == "ft" else 5,
        warmup=0.1,
        clip=1.0,
        weight_decay=0.01,
        seeds=[17, 31, 47],
    )
    t = BertTokenizerFast.from_pretrained(CK[LANG[ds]], local_files_only=True)
    sp = "test" if final else "valid"
    va, y = batches(t, ds, n, sp)
    if not final:
        tr, z = batches(t, ds, n, "train")
    L = Ledger("gradient_" + mode, ds, n, sp)
    basepath = A / "control" / mode / taskname(ds, n)
    basepath.mkdir(exist_ok=True, parents=True)
    for s in cfg["seeds"]:
        path = basepath / (str(s) + ".safetensors")
        record = path.with_suffix(".json")
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        model = Control(ds, n, mode).to(DEVICE)
        if final or (
            record.exists() and path.exists() and read(record).get("complete")
        ):
            assert sha(path) == read(record)["hash"]
            state = load_file(str(path), device="cpu")
            miss = model.load_state_dict(state, strict=mode == "ft")
            if mode == "lora":
                assert not miss.unexpected_keys and not any(
                    v in miss.missing_keys
                    for v, p in model.named_parameters()
                    if p.requires_grad
                )
            del state
            if final:
                val, _ = batches(t, ds, n, "valid")
                check = predict(model, val, t.pad_token_id)
                with np.load(
                    R / ("gradient_" + mode) / "valid" / (taskname(ds, n) + ".npz")
                ) as zz:
                    idx = list(zz["methods"]).index("best_" + str(s))
                    assert np.allclose(zz["scores"][idx], check, rtol=1e-4, atol=0.001)
                L.add("best_" + str(s), predict(model, va, t.pad_token_id))
            else:
                with np.load(basepath / (str(s) + "_dev.npz")) as zz:
                    for k in zz.files:
                        L.add(k, zz[k])
            del model
            continue
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        steps = math.ceil(len(tr) / cfg["batch"]) * cfg["epochs"]
        sch = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * steps), steps)
        log = {
            "config": cfg,
            "parameters": sum(x.numel() for x in params),
            "epochs": [],
            "seed": s,
            "complete": False,
        }
        best = -1.0
        tick = time.time()
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            ix = np.random.default_rng(10000 * s + epoch).permutation(len(tr))
            losses = []
            for off in range(0, len(ix), cfg["batch"]):
                sub = ix[off : off + cfg["batch"]]
                opt.zero_grad(set_to_none=True)
                yb = torch.tensor(z[sub], dtype=torch.long, device=DEVICE)
                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"
                ):
                    score = model(*batch(tr, sub, t.pad_token_id))
                    loss = F.cross_entropy(score, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
                opt.step()
                sch.step()
                losses.append(float(loss))
            pred = predict(model, va, t.pad_token_id)
            L.add(f"s{s}_e{epoch}", pred)
            stat = metrics(y, pred.argmax(1), n)
            log["epochs"].append(dict(val=stat, loss=float(np.mean(losses))))
            if stat["mf"] > best:
                best = stat["mf"]
                log["best_epoch"] = epoch
                best_v = pred
                state = {
                    k: p.detach().cpu().contiguous()
                    for k, p in model.named_parameters()
                    if p.requires_grad
                }
                tmp = path.with_suffix(".saving")
                save_file(state, str(tmp))
                tmp.replace(path)
                del state
            print(
                mode,
                ds,
                n,
                s,
                epoch,
                "loss",
                round(log["epochs"][-1]["loss"], 4),
                "valid_mF",
                round(stat["mf"] * 100, 2),
                "seconds",
                int(time.time() - tick),
                flush=True,
            )
        L.add("best_" + str(s), best_v)
        np.savez_compressed(
            basepath / (str(s) + "_dev.npz"),
            **{
                k: a
                for k, a in L.scores.items()
                if k.startswith(f"s{s}_") or k == "best_" + str(s)
            },
        )
        log.update(
            hash=sha(path),
            peak_gpu_MB=torch.cuda.max_memory_allocated() / 1e6,
            seconds=time.time() - tick,
            complete=True,
        )
        dump(record, log)
        dump(
            R / ("gradient_" + mode) / "valid" / (taskname(ds, n) + f"_train{s}.json"),
            log,
        )
        L.done()
        del opt, model, params, sch, loss, score
        torch.cuda.empty_cache()
    L.add(
        "mean_logits",
        np.mean([L.scores["best_" + str(s)] for s in cfg["seeds"]], axis=0),
    )
    r = L.done()
    print(
        "completed",
        mode,
        taskname(ds, n),
        sp,
        [round(r["best_" + str(s)]["mf"] * 100, 2) for s in cfg["seeds"]],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["ft", "lora"])
    p.add_argument("--only", nargs="+")
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    if args.final:
        check_lock()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    for ds, n in TASKS:
        if not args.only or taskname(ds, n) in args.only:
            trainmode(ds, n, args.mode, args.final)
