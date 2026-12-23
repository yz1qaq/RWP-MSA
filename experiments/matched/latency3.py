"""Common-device timing. Warm resident weights, real tensor actions, serialized calls.
Cached scores (blocks of calls), one-shot rollback, tokenized-text and media-to-label costs.
"""

from matched3 import *
import engineering as eg
from bench_inputs import samples
from contextlib import contextmanager

MODES = ["external", "compact", "dedicated", "parallel"]


@contextmanager
def runtime(a, mode):
    key = a.key
    net = a.net
    ix = a.ix
    d = a.tr["a"].shape[1]
    typ = "compact" if mode == "whole" else mode
    root = P3 / key / "deployment"

    def fetch(s):
        return load_file(str(root / (s + ".safetensors")), device="cuda:0")

    p = fetch(typ)
    I, O, L = n.modules(net)
    if typ in ("compact", "dedicated"):
        old = fetch(typ + "_undo")
        q = 4 if typ == "compact" else 8
        pair = slice(q, q + 2) if typ == "dedicated" else slice(0, 2)
        ids = p["positions"][pair]
        av0 = p["avRows"].clone()
        marked = p["positions"].tolist()
        a1 = old["W1"][pair].contiguous()
        a2 = old["W2"][:, pair].contiguous()
        a3 = old["b1"][pair].contiguous()
        b1 = p["W1"][pair].contiguous()
        b2 = p["W2"][:, pair].contiguous()
        b3 = p["b1"][pair].contiguous()
        rows = p["avRows"][pair]
        prev = av0[pair]
        if mode == "compact":
            dest = old["single_term_bias"][1, :2]
            v = rows[:, d:]
            v0 = prev[:, d:]

            def cut():
                v.zero_()
                I.bias.index_copy_(0, ids, dest)

            def reset():
                v.copy_(v0)
                I.bias.index_copy_(0, ids, b3)

        else:

            def cut():
                I.weight.index_copy_(0, ids, a1)
                I.bias.index_copy_(0, ids, a3)
                O.weight.index_copy_(1, ids, a2)
                rows.zero_()

            def reset():
                I.weight.index_copy_(0, ids, b1)
                I.bias.index_copy_(0, ids, b3)
                O.weight.index_copy_(1, ids, b2)
                rows.copy_(prev)

        def score(x, av):
            u = I(x)
            u[:, marked] += av @ p["avRows"].T
            return n.lm(net, L(x + O(n.F.gelu(u))), ix) / 4.0

        ctx = n.written(net, p)
    elif mode == "parallel":
        gate = p["switch"][4:5]
        ctx = nullcontext()

        def cut():
            gate.zero_()

        def reset():
            gate.fill_(1.0)

        def score(x, av):
            y = n.F.linear(x, p["W1"], p["b1"]) + av @ p["avRows"].T
            side = n.F.gelu(y) * p["switch"].repeat_interleave(2)
            return n.lm(net, L(n.residual(net, x) + side @ p["W2"].T), ix) / 4.0

    else:
        gate = p["switch"][1, :1]
        ctx = nullcontext()
        wt, wa, wv = (p[k] for k in "tav")

        def cut():
            gate.zero_()

        def reset():
            gate.fill_(1.0)

        def score(x, av):
            xt = x @ wt[:-1] + wt[-1]
            aa = av[:, :d] @ wa[:-1] + wa[-1]
            vv = av[:, d:] @ wv[:-1] + wv[-1]
            return (xt + aa * p["switch"][0] + vv * p["switch"][1]) @ p["basis"].T

    with ctx:
        try:
            yield score, cut, reset
        finally:
            reset()


def encode_text(a, text):
    layer = a.net.bert.encoder.layer[-1]
    assert "feed_forward_chunk" not in vars(layer)
    layer.feed_forward_chunk = lambda x: x
    try:
        for ii, x, mask, pos in n.enc(a.t, text, a.lang, 0, bs=len(text)):
            h = a.net.bert(
                input_ids=x, attention_mask=mask, return_dict=True
            ).last_hidden_state[pos]
            return h[torch.as_tensor(np.argsort(ii), device=h.device)]
    finally:
        del layer.feed_forward_chunk


def raw_features(key, raw, speech, vision):
    if key == "crema":
        from crema import decode

        res, message = decode(raw)
        assert res is not None, message
        wav, frames, quality = res
    else:
        import meld

        wav, frames, meta = meld.decode(raw)
        assert wav is not None
    return np.hstack([speech([wav]), vision(frames).mean(0, keepdims=True)]).astype(
        "f4"
    )


def bench(a):
    key = a.key
    tag = D3 / key / "latency_trace.json"
    assert not tag.exists()
    records = []
    check = []
    t0 = sec()
    x = n.as32(a.fe["pre"], a.net)
    av = n.as32(pe.extra(a.te, "tav"), a.net)

    def timing(mode, op, batch, run, fn, repeat=1):
        start = sec()
        for j in range(repeat):
            value = fn()
        ms = 1000 * (sec() - start) / repeat
        if run >= 0:
            records.append(
                dict(method=mode, op=op, batch=batch, trial=run, repeats=repeat, ms=ms)
            )
        return value

    def err(name, label, q, r):
        diff = float(np.max(abs((q - r) @ BASIS)))
        different = int((q.argmax(-1) != r.argmax(-1)).sum())
        check.append(
            dict(method=name, step=label, delta=diff, changed=different, n=len(q))
        )
        assert diff < 0.005, (name, label, diff)

    def expected(m, k):
        ref = load(ofile(key, m + "_ridge" if m != "external" else "external"))
        return ref[k][0].astype(float) / (1 if m == "external" else 4)

    draw = rng("timing/" + key)
    for mode in draw.permutation(MODES + ["whole"]):
        full = expected(mode, "full")
        after = expected(mode, "VP")
        with runtime(a, mode) as (f, cut, back):
            before = f(x, av).cpu().numpy()
            err(mode, "full", before, full)
            cut()
            off = f(x, av).cpu().numpy()
            err(mode, "VP", off, after)
            back()
            assert np.array_equal(f(x, av).cpu().numpy(), before)
            for it in range(-20, 151):
                timing(mode, "VP_cut", 0, it, cut)
                timing(mode, "VP_enable", 0, it, back)
            assert np.array_equal(f(x, av).cpu().numpy(), before)
            if mode == "whole":
                continue
            for b in (1, 32, 128):
                h = x[:b]
                v = av[:b]
                for it in range(-4, 31):
                    timing(mode, "cached", b, it, lambda: f(h, v).argmax(-1), 32)
                if b <= 32:
                    text = a.te["text"][:b]
                    for it in range(-6, 31):
                        q = timing(
                            mode,
                            "text_plus_AV",
                            b,
                            it,
                            lambda: f(encode_text(a, text), v),
                        )
                    err(mode, "text_plus_AV" + str(b), q.cpu().numpy(), full[:b])
        print(key, mode, "cached", round(sec() - t0, 3), flush=True)
    if key in ("crema", "meld"):
        import meld
        from image_encoder import dino

        speech = meld.speech()
        vision = dino()
        folder = K3 / "bench" / key
        spec = read(folder / "manifest.json")
        sel, ids = samples(key)
        raw = [(folder / (str(i) + ".media")).read_bytes() for i in range(len(sel))]
        for i, u in enumerate(raw):
            assert (
                spec[i]["local_index"] == sel[i]
                and hashlib.sha256(u).hexdigest() == spec[i]["sha256"]
            )
        for i in range(-2, len(sel)):
            row = sel[i]
            vv = timing(
                "common",
                "decode_AV",
                1,
                i,
                lambda: raw_features(key, raw[i], speech, vision),
            )
            delta = np.max(abs(vv - av[row].cpu().numpy()))
            assert delta < 0.01, (key, row, delta)
            for mode in draw.permutation(MODES):
                with runtime(a, mode) as (f, cut, back):

                    def end_to_end():
                        v = n.as32(raw_features(key, raw[i], speech, vision), a.net)
                        return f(encode_text(a, a.te["text"][row : row + 1]), v)

                    q = timing(mode, "raw_media", 1, i, end_to_end)
                    ref = f(x[row : row + 1], av[row : row + 1])
                    err(mode, "raw_media", q.cpu().numpy(), ref.cpu().numpy())
        print(key, "media", round(sec() - t0, 2), flush=True)
    assert parameter_sha(a.net) == a.state
    out = []
    for m, op, b in sorted(set((r["method"], r["op"], r["batch"]) for r in records)):
        y = [
            r["ms"] for r in records if (r["method"], r["op"], r["batch"]) == (m, op, b)
        ]
        q = np.percentile(y, [25, 50, 75])
        out.append(
            dict(
                model=key,
                method=m,
                stage=op,
                batch=b,
                n=len(y),
                q1=q[0],
                ms=q[1],
                q3=q[2],
                ms_per_clip=q[1] / b if b else "",
            )
        )
    table(key + "/latency", out)
    table(key + "/latency_check", [dict(model=key, **x) for x in check])
    dump(
        tag,
        dict(
            hardware=hardware(), records=records, checks=check, original_restored=True
        ),
    )


@torch.inference_mode()
def go(key):
    eg.guards()
    a = inputs(key)
    bench(a)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        go(key)
