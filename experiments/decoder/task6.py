"""Check on-task label logits after fully removing each R5 program."""

from inputs6 import OLD, ROOT, SIZE, SPLITS, SETTINGS, load, save, dump
from q6 import (
    start,
    finish,
    patches,
    installed,
    batches,
    padded,
    hidden,
    layer,
    sync,
    cpu,
    FP,
    BF,
)
import numpy as np
import torch
from torch.nn import functional as fn


def baseline_cache(ds):
    lang = SPLITS[ds]
    lab = [99572, 15946, 52801] if lang == "zh" else [8225, 20628, 6785]
    z = load(OLD / "cache" / ("qwen" if lang == "zh" else "english/" + ds) / "test.npz")
    c = OLD / "outputs" / "centering" / ds
    assert np.array_equal(z["idx"], load(c / "meta.npz")["idx"])
    assert len(z["idx"]) == {"standard": 1034, "mosei": 4659, "meld": 2608}[ds]
    return z, lab


def native(net, z, lab):
    out = np.zeros_like(z["logits"])
    for i in batches(z["length"]):
        x, mask, lengths = padded(z["tokens"], z["length"], i)
        h = hidden(net, x, mask)[torch.arange(len(i), device="cuda"), lengths - 1]
        assert h.dtype == BF
        out[i] = cpu(net.lm_head(h)[:, lab].float())
    return out


def fixed(net, z, lab, prec):
    dtype = BF if prec == "bf16" else FP
    with installed(net, prec):
        f = layer(net)
        ans = []
        for j in range(0, len(z["idx"]), 256):
            h = torch.as_tensor(z["h"][j : j + 256], device="cuda", dtype=dtype)
            r = torch.as_tensor(z["r"][j : j + 256], device="cuda", dtype=dtype)
            u = net.model.norm(r + f(h))
            ans.append(cpu(fn.linear(u, net.lm_head.weight[lab].to(u)).float()))
    return np.vstack(ans)


def difference(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == np.float32
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return dict(
        logit_diffs=int(np.count_nonzero(a.view("u4") != b.view("u4"))),
        abs_max=float(np.max(abs(a - b))),
        label_diffs=int((a.argmax(1) != b.argmax(1)).sum()),
    )


@torch.inference_mode()
def main():
    net, metadata = start()
    rows = []
    for tag in SPLITS:
        z, lab = baseline_cache(tag)
        d = patches(tag)
        saved = z["logits"]
        rec = dict(idx=z["idx"], original=saved)
        # These states already have the original pretrained prefix. Compare like with like.
        original = {prec: fixed(net, z, lab, prec) for prec in SETTINGS}
        for k in SIZE:
            for prec in SETTINGS:
                rollback = load(
                    OLD / "outputs" / "centering" / tag / k / (prec + ".npz")
                )["rollback"]
                fixed_gap = difference(original[prec], rollback)
                vs_native = difference(saved, rollback)
                rec[k + "_" + prec + "_fixed"] = rollback
                rows.append(
                    dict(
                        dataset=tag,
                        units=SIZE[k],
                        precision=prec,
                        n=int(len(saved)),
                        fixed_vs_fixed=fixed_gap,
                        fixed_vs_native=vs_native,
                    )
                )
                print("shape check", tag, k, prec, fixed_gap, vs_native, flush=True)
            # Write the real weights at native precision, execute a full-token batch, restore the
            # occupied entries, then forward every standard test input at its original shape.
            i = batches(z["length"])[0]
            x, m, l = padded(z["tokens"], z["length"], i)
            with installed(net, "bf16", d, k):
                state = hidden(net, x, m)[torch.arange(len(i), device="cuda"), l - 1]
                probe = cpu(net.lm_head(state)[:, lab].float())
                assert not np.array_equal(probe, saved[i])
                rec[k + "_first_active_no_sides"] = probe
            returned = native(net, z, lab)
            rec[k + "_restored"] = returned
            native_gap = difference(saved, returned)
            rows[-2]["native_vs_native"] = native_gap
            print("restored", tag, k, len(returned), native_gap, sync(), flush=True)
        save(ROOT / "arrays" / ("task_" + tag + ".npz"), **rec)
    finish(net, metadata)
    dump(ROOT / "checks/task.json", dict(metadata=metadata, entries=rows))
    for d in rows:
        assert d["fixed_vs_fixed"]["logit_diffs"] == 0, d
        if d["precision"] == "bf16":
            assert d["native_vs_native"]["logit_diffs"] == 0, d


if __name__ == "__main__":
    main()
