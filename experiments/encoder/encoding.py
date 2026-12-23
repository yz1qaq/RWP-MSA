"""Frozen BERT extraction for diagnostic and sealed evaluations."""

from study import *

study_host()
import native as n
import torch

LANG = lambda ds: "zh" if ds in ("sims", "sims2") else "en"
original_p = n.PROMPTS["en"][0]
original_w = n.WORDS["en"][:]


def prepare(ds):
    lang = LANG(ds)
    n.PROMPTS["en"][0] = (
        " Was this sarcastic? [MASK]." if ds == "mustard" else original_p
    )
    n.WORDS["en"] = ["no", "yes"] if ds == "mustard" else original_w[:]
    net, t = n.fresh(lang)
    assert (
        not net.training
        and not any(p.requires_grad for p in net.parameters())
        and not torch.is_grad_enabled()
    )
    ix = n.labels(t, lang)
    assert all(
        t.encode(w, add_special_tokens=False) == [i] for i, w in zip(ix, n.WORDS[lang])
    )
    return net, t, lang, ix


def parameter_sha(net):
    import hashlib

    h = hashlib.sha256()
    for name, v in net.named_parameters():
        h.update(name.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def encoding_path(ds, mode):
    return C / f"{ds}_frozen_{mode}.npz"


def permitted(ds, z, mode):
    i = np.arange(len(z["ids"]))
    if ds in ("sims2", "meld", "mvsam", "mvsa"):
        if mode == "open":
            i = i[z["split"] != "test"]
        elif mode == "confirm":
            check(("03",))
        else:
            raise AssertionError(mode)
    return i


@torch.inference_mode()
def encode(ds, mode="open"):
    q = encoding_path(ds, mode)
    z = readcache(ds)
    i = permitted(ds, z, mode)
    if q.exists():
        f = load(q)
        assert np.array_equal(f["index"], i)
        return
    net, t, lang, ix = prepare(ds)
    print("Frozen", ds, mode, len(i), ix, flush=True)
    p = parameter_sha(net)
    ft = n.feats(net, t, lang, z["text"][i], temp=0, features=True, bs=64)
    assert parameter_sha(net) == p
    data = {k: ft[k] for k in ("pre", "logits", "cls", "last")}
    save(q, index=i, **data)
    dump(
        D / "inputs" / f"{ds}_{mode}_encoder.json",
        dict(
            n=len(i),
            sha256_state=p,
            ix=ix,
            verbalizers=n.WORDS[lang],
            prompt=n.PROMPTS[lang][0],
            token_limit=112,
            device=next(net.parameters()).device.type,
            language=lang,
            torch=torch.__version__,
        ),
    )
    print(ds, p[:12], len(i), "done", flush=True)


def features(ds, mode):
    z = readcache(ds)
    i = permitted(ds, z, mode)
    ft = load(encoding_path(ds, mode))
    assert np.array_equal(ft.pop("index"), i)
    return part(z, i), ft


if __name__ == "__main__":
    for ds in sys.argv[2:]:
        encode(ds, sys.argv[1])
