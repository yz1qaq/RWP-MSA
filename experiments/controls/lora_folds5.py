"""Fixed fifth-epoch controls, with full train-source complements and no test-based early stopping."""

from neural5 import *
from folds5 import *
import gc


def train_fixed(key, arm, seed, f, tr, loc):
    dest = loc / "model.safetensors"
    if (loc / "locked.json").is_file():
        lock = read(loc / "locked.json")
        assert sha(dest) == lock["checkpoint"] and lock["train"] == digest(tr["idx"])
        return
    loc.mkdir(exist_ok=True, parents=True)
    setup(seed)
    g = packed(tr)
    net = Model(key, arm, tr["a"].shape[1], tr["v"].shape[1]).cuda()
    params = [q for q in net.parameters() if q.requires_grad]
    steps = math.ceil(len(tr["idx"]) / 32) * 5
    opt = torch.optim.AdamW(groups(net), foreach=False, fused=True)
    schedule = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = np.random.default_rng(10000 + seed)
    runs = []
    count = 0
    for epoch in range(1, 6):
        net.train()
        start = sec()
        losses = []
        for j in batches(g, 32, rng):
            fields, label = getbatch(g, j)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = net(*fields)
                loss = fn.cross_entropy(scores, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            count += 1
            losses.append(loss.detach())
        duration = sec() - start
        runs.append(
            dict(
                epoch=epoch,
                steps=count,
                train_loss=torch.stack(losses).mean().item(),
                seconds=duration,
            )
        )
    assert count == steps
    save_file(
        {
            k: q.detach().cpu().contiguous()
            for k, q in net.named_parameters()
            if q.requires_grad
        },
        str(dest),
    )
    record(
        loc / "locked.json",
        dict(
            dataset=key,
            method=arm,
            seed=seed,
            fold=f,
            time=now(),
            n=len(tr["idx"]),
            checkpoint=sha(dest),
            params=sum(p.numel() for p in params),
            steps=count,
            epochs=5,
            train=digest(tr["idx"]),
            trace=runs,
        ),
    )
    print("locked", key, arm, f, seed, round(sum(r["seconds"] for r in runs), 2), now())


@torch.inference_mode()
def eval_fixed(key, arm, seed, f, ev, loc):
    out = OUT / "folds" / key / str(f) / arm / str(seed)
    if (out / "complete.json").exists():
        assert read(out / "complete.json")["scores"] == sha(out / "scores.npz")
        return
    assert read(loc / "locked.json")["checkpoint"] == sha(loc / "model.safetensors")
    setup(seed)
    g = packed(ev)
    net = Model(key, arm, ev["a"].shape[1], ev["v"].shape[1])
    info = net.load_state_dict(load_file(str(loc / "model.safetensors")), strict=False)
    assert not info.unexpected_keys and not set(info.missing_keys) & {
        k for k, p in net.named_parameters() if p.requires_grad
    }
    net.cuda().eval().requires_grad_(False)
    output = predict(net, g)
    data = dict(idx=ev["idx"], group=ev["group"], y=ev["y"], pred=output)
    if arm == "lora":
        t, a, v = predict(net, g, parts=True).astype(float).transpose(1, 0, 2)
        full = (t + a + v) @ BASIS.T
        assert np.max(abs(full - output)) < 0.0001
        changes = np.sum(pred(output) != pred(full))
        data.update(text=t @ BASIS.T, components=np.stack([t, a, v]))
    else:
        changes = 0
    save(out / "scores.npz", **data)
    record(
        out / "complete.json",
        dict(
            dataset=key,
            method=arm,
            seed=seed,
            fold=f,
            n=len(ev["idx"]),
            forward_changes=changes,
            locked=sha(loc / "locked.json"),
            scores=sha(out / "scores.npz"),
            time=now(),
            **quick(ev["y"], output)
        ),
    )
    print("checked", key, arm, f, seed, now())


def run(ds, folds):
    validate_plan()
    disk()
    data = pool(ds)
    for f in folds:
        tr, te = subset(ds, f, data)
        for s in SEEDS:
            for method in ("lora", "lora_text"):
                loc = PATCH / "folds" / ds / str(f) / method / str(s)
                train_fixed(ds, method, s, f, tr, loc)
                gc.collect()
                torch.cuda.empty_cache()
                eval_fixed(ds, method, s, f, te, loc)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    run(sys.argv[1], list(map(int, sys.argv[2:])) or range(5))
