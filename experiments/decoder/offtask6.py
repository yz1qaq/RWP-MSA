"""Unrelated next-token evaluation. Only aggregate files may be exported."""

import argparse
import numpy as np
import torch
from torch.nn import functional as fn
from inputs6 import ROOT, SETTINGS, SIZE, SPLITS, read, dump, load, save, sha
from q6 import (
    start,
    finish,
    patches,
    installed,
    batches,
    padded,
    hidden,
    sync,
    cpu,
    FP,
    BF,
)


def read_z(lang):
    path = ROOT / "arrays" / (lang + "_inputs.npz")
    assert (
        sha(path) == read(ROOT / "checks/inputs.json")["inputs"][lang]["cache_sha256"]
    )
    return load(path)


def for_batch(z, ids):
    x, m, _ = padded(z["tokens"], z["lengths"] - 1, ids)
    where = m.bool()
    i, j = where.nonzero(as_tuple=True)
    loc = z["offsets"][ids[cpu(i)]] + cpu(j)
    gold = z["gold"][loc]
    assert np.array_equal(gold, z["tokens"][ids[cpu(i)], cpu(j) + 1])
    return x, m, where, loc, torch.as_tensor(gold, dtype=torch.long, device="cuda")


def blocks(n):
    for i in range(0, n, 128):
        yield slice(i, min(n, i + 128))


def compare_states(before, after, words, weight):
    assert before.shape == after.shape
    assert before.dtype == after.dtype == weight.dtype
    results = []
    for s in blocks(len(words)):
        a = fn.linear(before[s], weight)
        b = fn.linear(after[s], weight)
        results.append(measures(a, b, words[s]))
    return {k: np.concatenate([r[k] for r in results]) for k in results[0]}


def measures(a, b, truth):
    assert a.shape == b.shape and a.shape[0] == truth.numel()
    m = metrics(a, b, truth)
    return {k: cpu(v) for k, v in m.items()}


def metrics(a, b, truth):
    a = a.float()
    b = b.float()
    pa = fn.log_softmax(a, dim=1)
    pb = fn.log_softmax(b, dim=1)
    rows = torch.arange(len(truth), device="cuda")
    ma, ia = torch.max(a, dim=1)
    mb, ib = torch.max(b, dim=1)
    am = a == ma[:, None]
    bm = b == mb[:, None]
    return dict(
        base=ia.int(),
        edit=ib.int(),
        nll_base=-pa[rows, truth],
        nll_edit=-pb[rows, truth],
        shared=(am & bm).any(dim=1),
        ties_base=(am.sum(dim=1) > 1),
        ties_edit=(bm.sum(dim=1) > 1),
        kl=(pa.exp() * (pa - pb)).sum(1, dtype=torch.float64),
    )


def compare_precision(bf, fp, words, wbf, wfp):
    acc = []
    for s in blocks(len(words)):
        acc.append(measures(fn.linear(bf[s], wbf), fn.linear(fp[s], wfp), words[s]))
    return {k: np.concatenate([b[k] for b in acc]) for k in acc[0]}


def rollback(before, after, wbf):
    assert before.dtype == after.dtype == wbf.dtype == BF
    # Evaluate the entire vocabulary for every compared position, including ties.
    mism = []
    mx = []
    changes = []
    for s in blocks(len(before)):
        first = fn.linear(before[s], wbf)
        second = fn.linear(after[s], wbf)
        assert (
            first.shape == second.shape
            and first.isfinite().all()
            and second.isfinite().all()
        )
        mism.append(
            cpu((first.view(torch.int16) != second.view(torch.int16)).sum(1).int())
        )
        mx.append(cpu((first.float() - second.float()).abs().amax(1)))
        changes.append(cpu(first.argmax(1) != second.argmax(1)))
    return dict(
        restored_hidden=cpu(
            (before.view(torch.int16) != after.view(torch.int16)).sum(1).int()
        ),
        restored_logits=np.concatenate(mism),
        restored_top=np.concatenate(changes),
        restored_max_abs=np.concatenate(mx),
    )


def put(pool, name, loc, total, values):
    row = pool.setdefault(name, {})
    for key, v in values.items():
        assert v.shape == loc.shape and np.isfinite(v).all(), (name, key)
        if key not in row:
            row[key] = np.empty(total, dtype=v.dtype)
        row[key][loc] = v


def batch_forward(net, x, m, where):
    return hidden(net, x, m)[where].contiguous()


def corpus(net, lang, run, arms, wfp):
    z = read_z(lang)
    n = len(z["gold"])
    W = net.lm_head.weight
    assert W.dtype == BF and wfp.dtype == FP and W.shape == wfp.shape
    seen = np.zeros(n, dtype="i4")
    results = {}
    order = batches(z["lengths"] - 1)
    for j, ids in enumerate(order):
        x, m, where, loc, truth = for_batch(z, ids)
        assert not seen[loc].any() and len(np.unique(loc)) == len(loc)
        seen[loc] += 1
        before = batch_forward(net, x, m, where)
        with installed(net, "fp32last"):
            upcast = batch_forward(net, x, m, where)
        ref = {"bf16": before, "fp32last": upcast}
        put(
            results,
            lang + "_precision",
            loc,
            n,
            compare_precision(before, upcast, truth, W, wfp),
        )
        for tag in arms:
            for key in SIZE:
                for prec in SETTINGS:
                    with installed(net, prec, arms[tag], key):
                        active = batch_forward(net, x, m, where)
                    restored = batch_forward(net, x, m, where)
                    row = compare_states(
                        ref[prec], active, truth, W if prec == "bf16" else wfp
                    )
                    row.update(rollback(before, restored, W))
                    put(results, tag + "_" + key + "_" + prec, loc, n, row)
        if j % 5 == 0 or j == len(order) - 1:
            print(
                lang,
                j + 1,
                len(order),
                int(seen.sum()),
                sync(),
                torch.cuda.max_memory_allocated() // (2**20),
                flush=True,
            )
    assert (seen == 1).all()
    manifest = {}
    for k, d in results.items():
        assert np.all(d["shared"] | (d["base"] != d["edit"]))
        assert d["kl"].min() >= -2e-5
        p = run / (k + ".npz")
        save(p, **d)
        manifest[k] = dict(sha256=sha(p), positions=n, rows=len(z["lengths"]))
        print(
            "saved",
            k,
            n,
            int((d["base"] != d["edit"]).sum()),
            int(d.get("restored_logits", np.zeros(1)).sum()),
            flush=True,
        )
    return manifest


@torch.inference_mode()
def main():
    args = argparse.ArgumentParser()
    args.add_argument("--name", default="offtask")
    args.add_argument("--langs", nargs="+", default=["zh", "en"], choices=["en", "zh"])
    a = args.parse_args()
    assert a.name.isidentifier() and len(set(a.langs)) == len(a.langs)
    run = ROOT / "arrays" / a.name
    run.mkdir(exist_ok=True)
    net, meta = start()
    wfp = net.lm_head.weight.detach().float()
    outputs = {}
    for lang in a.langs:
        d = {tag: patches(tag) for tag in SPLITS if SPLITS[tag] == lang}
        outputs.update(corpus(net, lang, run, d, wfp))
    del wfp
    finish(net, meta)
    dump(ROOT / "checks" / (a.name + ".json"), dict(metadata=meta, outputs=outputs))
    for k in outputs:
        if k.endswith("_precision"):
            continue
        d = load(run / (k + ".npz"))
        for name in (
            "restored_hidden",
            "restored_logits",
            "restored_top",
            "restored_max_abs",
        ):
            assert not d[name].any(), (k, name)
    print("all positions and rollback outputs verified", sync())


if __name__ == "__main__":
    main()
