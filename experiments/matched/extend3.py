"""Expose true model layers to the R2 callers. No surrogate decoder is fitted."""

from base3 import *
import program_edit as pe
import addresses as ad
import bias_edit as bi
import reassign_r2 as rr
from encoding import torch, n, prepare, parameter_sha
from types import SimpleNamespace as NS


class DistilIntermediate:
    def __init__(self, ffn):
        self.ffn = ffn

    @property
    def dense(self):
        return self.ffn.lin1

    @dense.setter
    def dense(self, w):
        self.ffn.lin1 = w


class AttentionOutput:
    def __init__(self, norm):
        self.norm = norm

    def register_forward_hook(self, hook):
        return self.norm.register_forward_hook(lambda m, a, o: hook(m, a, (o,)))


class DistilBody:
    def __init__(self, base):
        self.body = base
        z = base.transformer.layer[-1]
        last = NS(
            intermediate=DistilIntermediate(z.ffn),
            output=NS(dense=z.ffn.lin2, LayerNorm=z.output_layer_norm),
            attention=AttentionOutput(z.sa_layer_norm),
        )
        self.encoder = NS(layer=[last])

    def __call__(self, *a, **kw):
        return self.body(*a, **kw)


class Trans:
    def __init__(self, base):
        self.dense = base.vocab_transform
        self.LayerNorm = base.vocab_layer_norm
        self.activation = base.activation

    def __call__(self, x):
        return self.LayerNorm(self.activation(self.dense(x)))


class View:
    def __init__(self, base, typ):
        self.model = base
        if typ == "distil":
            self.bert = DistilBody(base.distilbert)
            decoder = base.vocab_projector
            transform = Trans(base)
        else:
            assert typ == "electra"
            self.bert = base.electra
            decoder = base.generator_lm_head
            transform = base.generator_predictions
        self.cls = NS(
            predictions=NS(decoder=decoder, transform=transform, bias=decoder.bias)
        )
        assert (
            base.get_input_embeddings().weight.data_ptr() == decoder.weight.data_ptr()
        )

    def named_parameters(self):
        return self.model.named_parameters()

    def parameters(self):
        return self.model.parameters()

    def __call__(self, *a, **kw):
        return self.model(*a, **kw)


def getmodel(typ):
    from transformers import DistilBertForMaskedLM, ElectraForMaskedLM, AutoTokenizer
    from fetch import check as valid

    if typ == "bert":
        return prepare("meld")
    n.seed()
    dir = R3 / "inputs" / typ
    for m in read(Q3 / ("downloads.json" if typ == "distil" else "electra.json")):
        if m["group"] == typ:
            assert valid(dir / m["path"], m)
    tok = AutoTokenizer.from_pretrained(dir, local_files_only=True, use_fast=True)
    cls = DistilBertForMaskedLM if typ == "distil" else ElectraForMaskedLM
    net, info = cls.from_pretrained(
        dir,
        local_files_only=True,
        attn_implementation="eager",
        weights_only=True,
        output_loading_info=True,
    )
    print(
        typ,
        "missing",
        info["missing_keys"],
        "extra",
        info["unexpected_keys"][:3],
        flush=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"]
    net = net.requires_grad_(False).cuda().eval()
    assert not any(p.requires_grad for p in net.parameters())
    lab = n.labels(tok, "en")
    assert all(
        tok.encode(s, add_special_tokens=False) == [i]
        for s, i in zip(n.WORDS["en"], lab)
    )
    return View(net, typ), tok, "en", lab


def encode(net, tok, ix, text):
    out = {}
    I, O, L = n.modules(net)
    for ii, x, mask, pos in n.enc(tok, text, "en", 0, 64):
        captured = []

        def stash(m, args, out):
            captured.append(args[0][pos])

        handle = I.register_forward_hook(stash)
        try:
            res = net.bert(input_ids=x, attention_mask=mask, return_dict=True)
        finally:
            handle.remove()
        assert len(captured) == 1
        pre = captured[0]
        logits = n.lm(net, res.last_hidden_state[pos], ix)
        z = n.lm(net, L(n.residual(net, pre)), ix)
        assert torch.max(abs(z - logits)) < 0.005
        if not out:
            actual = net(input_ids=x, attention_mask=mask).logits[pos][:, ix]
            assert torch.max(abs(actual - logits)) < 0.003
        for name, val in [("pre", pre), ("logits", logits)]:
            if name not in out:
                out[name] = np.zeros((len(text), val.shape[-1]), "f4")
            out[name][ii] = val.cpu().numpy()
    return out


def smallprobes(net, ix, M, x):
    # Same central difference points as forward_columns.probes, with a 256-wide FFN input.
    N, d = x.shape
    L = n.modules(net)[2]
    shifts = torch.eye(d, device=x.device, dtype=x.dtype) * 0.125
    b = n.as32(M["B"], net)

    def g(z):
        return n.lm(net, L(z.reshape(-1, d)), ix).reshape(len(z), d, len(ix))

    A = []
    for i in range(0, N, 8):
        z = x[i : i + 8, None, :]
        A.append(
            (((g(z + shifts) - g(z - shifts)) @ b) / 0.25).transpose(1, 2).cpu().numpy()
        )
    A = np.concatenate(A).astype("f8")
    assert A.shape == (N, 2, d) and np.isfinite(A).all()
    return A


def setup(key, check=True):
    ds = dataset(key)
    assert ds in ("crema", "meld") and key in [
        "meld_electra",
        "meld_distil",
        "crema",
        "crema_transfer",
        "crema_distil",
        "crema_electra",
    ]
    if check and ds == "crema":
        checklock(Q3 / "independent.lock")
    typ = key.split("_")[-1] if key.endswith(("_distil", "_electra")) else "bert"
    if ds == "crema":
        z = load(K3 / "crema.npz")
        assert np.all(z["proxy"]) and len(np.unique(z["group"])) == 91
        assert (
            len(
                set(z["group"][z["split"] == "train"])
                & set(z["group"][z["split"] == "test"])
            )
            == 0
        )
        J, ok = rr.rearrange(
            "crema", part(z, z["split"] == "test"), "crema3_actor_script", 0
        )
    else:
        z, h0 = pe.data_for("meld", 3, "confirm", "standard")
        J, ok = rr.rearrange(
            "meld", part(z, z["split"] == "test"), "meld3_standard_test", 0
        )
        assert np.array_equal(
            J, load(D / "mismatch/meld3_standard_test/orders.npz")["order"]
        )
    net, t, lang, ix = getmodel(typ)
    state = parameter_sha(net)
    p = K3 / (ds + "_" + typ + "_pre.npz")
    if not p.exists():
        h = encode(net, t, ix, z["text"])
        save(p, idx=z["idx"], state=np.array(state), **h)
    else:
        h = load(p)
        assert np.array_equal(h.pop("idx"), z["idx"]) and h.pop("state") == state
    trained = z["split"] == "train"
    test = z["split"] == "test"
    return NS(
        key=key,
        net=net,
        t=t,
        lang=lang,
        ix=ix,
        state=state,
        typ=typ,
        tag=key,
        tr=part(z, trained),
        te=part(z, test),
        ft=part(h, trained),
        fe=part(h, test),
        order=J[499:511],
        shuffle=J[:499],
        ok=ok,
        legacy=False,
        transfer=key == "crema_transfer",
    )


def extended(key):
    a = setup(key)
    path = P3 / key / "rule.npz"
    meta = C3 / (key + "_parameters.json")
    if path.is_file() and meta.is_file():
        a.M = load(path)
        st = read(meta)
        assert st["state"] == a.state and st["hash_rule"] == sha(path)
        a.offset = st["offset"]
        return a
    if a.transfer:
        m = read(D3 / "meld/matched.json")
        assert m["state"] == a.state and m["token_ids"] == a.ix
        a.M = load(P3 / "meld/rule.npz")
        a.offset = m["offset"]
        diag = {"transferred_from": "meld", "training_used": 0}
    else:
        tr, ft = a.tr, a.ft
        model, diag = pe.fit_components(a.net, a.t, a.lang, 3, tr, ft, "tav")
        a.M = ad.routed_mat(model, a.net, tr, ft, 3, "tav")
        cv = bi.oof(tr, ft, "tav")
        save(P3 / key / "oof.npz", **cv)
        a.offset = bi.qshift(cv["external"], tr["y"])
    save(path, **a.M)
    assert parameter_sha(a.net) == a.state
    dump(meta, dict(axis=diag, state=a.state, hash_rule=sha(path), offset=a.offset))
    return a


@torch.inference_mode()
def dry(typ):
    net, t, lang, ix = getmodel(typ)
    text = [
        "A calm sentence.",
        "The line is spoken.",
        "A longer phrase with several words.",
    ]
    x = encode(net, t, ix, text)
    neg, pos = n.counterexamples(net, t, text)
    I, O, L = n.modules(net)
    print(
        typ,
        "native shape",
        list(I.weight.shape),
        list(O.weight.shape),
        "counter",
        neg.shape,
        pos.shape,
        "classes",
        ix,
        "state",
        parameter_sha(net)[:16],
        flush=True,
    )
    assert np.isfinite(x["logits"]).all()


if __name__ == "__main__":
    for typ in sys.argv[1:]:
        dry(typ)
