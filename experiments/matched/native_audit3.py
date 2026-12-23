"""Post-study numerical replication from ALL test transcripts, no fit, no calls to the cached evaluator.
Reinstall the stored matrices, form extended FFN rows including literal zeros and invoke full vocab.
For the branch, attach the extra GELU outputs before layer normalization in the same full forward.
"""

from matched3 import *
from contextlib import contextmanager

SPEC = {
    "dedicated_ridge": ["full", "text"] + AX,
    "compact_ridge": ["full"] + AX,
    "parallel_ridge": ["full"] + AX,
    "dedicated_initial": ["full", "VP"],
    "dedicated_ridge_bias": ["full", "VP"],
    "whole_ridge": ["VP"],
}


@contextmanager
def native(a, p, mode):
    net = a.net
    layer = net.bert.encoder.layer[-1]
    I = layer.intermediate.dense
    O = layer.output.dense
    extra = p["avRows"].to(I.weight)
    size = extra.shape[1]
    current = {}
    if mode == "parallel":
        w, b, z = (p[k].to(I.weight) for k in ("W1", "b1", "W2"))

        def pre(layer, args, output):
            current["text"] = args[0]

        def post(layer, args, output):
            y = torch.nn.functional.linear(current.pop("text"), w, b)
            y[current["pos"]] += current["av"] @ extra.T
            return output + torch.nn.functional.gelu(y) @ z.T

        hook1 = I.register_forward_hook(pre)
        hook2 = O.register_forward_hook(post)
        try:
            yield current
        finally:
            hook1.remove()
            hook2.remove()
        return
    with n.written(net, p):
        ext = (
            torch.nn.Linear(
                I.in_features + size,
                I.out_features,
                device=I.weight.device,
                dtype=I.weight.dtype,
            )
            .eval()
            .requires_grad_(False)
        )
        ext.weight.zero_()
        ext.weight[:, : I.in_features].copy_(I.weight)
        ext.bias.copy_(I.bias)
        ext.weight[p["positions"].tolist(), I.in_features :] = extra

        def attach(mod, args):
            x = args[0]
            side = x.new_zeros((*x.shape[:2], size))
            side[current["pos"]] = current["av"]
            return (torch.cat([x, side], dim=-1),)

        layer.intermediate.dense = ext
        hook = ext.register_forward_pre_hook(attach)
        try:
            yield current
        finally:
            hook.remove()
            layer.intermediate.dense = I


@torch.inference_mode()
def verify(key):
    a = inputs(key)
    k = D3 / key
    out = k / "native_test"
    rows = []
    info = read(k / "matched.json")
    meta = load(k / "meta.npz")
    assert a.state == info["state"] and np.array_equal(a.te["idx"], meta["idx"])
    # Tokenize the original test sentences anew, in length order.
    batches = list(n.enc(a.t, a.te["text"], a.lang, 0, bs=32))
    N = len(a.te["text"])
    assert sorted(x for ii, *_ in batches for x in ii) == list(range(N))
    av = n.as32(pe.extra(a.te, "tav"), a.net)
    y = meta["y"]
    for name, ops in SPEC.items():
        vals = {}
        ref = load(ofile(key, name))
        mode = info["variants"][name]["implementation"]
        for op in ops:
            p = load_file(str(P3 / key / name / (op + ".safetensors")))
            logits = np.zeros((N, 3), np.float32)
            with native(a, p, mode) as store:
                for ii, x, mask, pos in batches:
                    store.update(pos=pos, av=av[ii])
                    logits[ii] = (
                        a.net(input_ids=x, attention_mask=mask)
                        .logits[pos][:, a.ix]
                        .cpu()
                        .numpy()
                    )
            vals[op] = logits
            gold = ref[op] if op == "text" else ref[op][0]
            changed = gold.argmax(1) != logits.argmax(1)
            err = (gold - logits).astype(float)
            ix = np.argsort(gold, axis=1)
            ordered = np.take_along_axis(gold, ix, axis=1)
            margin = ordered[:, 2] - ordered[:, 1]
            assert np.isfinite(logits).all() and np.max(abs(err)) < 0.005
            point = dict(
                model=key,
                state=name,
                operation=op,
                n=N,
                changed=int(changed.sum()),
                correct_raw=int((logits.argmax(1) == y).sum()),
                correct_cached=int((gold.argmax(1) == y).sum()),
                max_abs=float(abs(err).max()),
                rmse=float(np.sqrt(np.mean(err**2))),
                max_margin_changed=float(max(margin[changed], default=0.0)),
            )
            rows.append(point)
            print(key, name, op, N, point["changed"], point["max_abs"], flush=True)
        save(out / (name + ".npz"), idx=meta["idx"], **vals)
        assert parameter_sha(a.net) == a.state
    table(key + "/native_test", rows)
    print(
        "verified all",
        key,
        len(rows),
        sum(x["n"] for x in rows),
        sum(x["changed"] for x in rows),
        flush=True,
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        verify(k)
