from common import *
from dataw import *
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROMPTS = {
    "en": [
        " Overall, it was [MASK].",
        " In my opinion, this was [MASK].",
        " The review was [MASK].",
    ],
    "zh": [
        "。总的来说，我觉得很[MASK]。",
        "。我的评价是[MASK]。",
        "。我给的是[MASK]评。",
    ],
}
WORDS = {"en": ["bad", "average", "good"], "zh": ["差", "中", "好"]}


def labels(t, lang):
    idx = t.convert_tokens_to_ids(WORDS[lang])
    assert t.unk_token_id not in idx
    return idx


def enc(t, text, lang, temp, bs=64, device=DEVICE, limit=112):
    suffix = t.encode(PROMPTS[lang][temp], add_special_tokens=False)
    assert suffix.count(t.mask_token_id) == 1
    rows = t(
        [str(s).replace("[MASK]", "").strip() for s in text],
        add_special_tokens=False,
        truncation=True,
        max_length=limit - 2 - len(suffix),
    )["input_ids"]
    order = sorted(range(len(rows)), key=lambda j: len(rows[j]))
    for off in range(0, len(rows), bs):
        ii = order[off : off + bs]
        clips = [[t.cls_token_id] + rows[j] + suffix + [t.sep_token_id] for j in ii]
        length = max(map(len, clips))
        x = torch.tensor(
            [s + [t.pad_token_id] * (length - len(s)) for s in clips], device=device
        )
        mask = x.ne(t.pad_token_id).long()
        pos = x.eq(t.mask_token_id)
        assert pos.sum().item() == len(ii)
        yield ii, x, mask, pos


def lm(net, h, ix):
    pred = net.cls.predictions
    z = pred.transform(h)
    return F.linear(z, pred.decoder.weight[ix], pred.bias[ix])


def fwd(net, x, mask, pos, ix, features=False):
    saved = {}

    def take(mod, args, out):
        saved["pre"] = out[pos]

    if features:
        handle = net.bert.encoder.layer[-1].attention.register_forward_hook(
            lambda m, a, o: take(m, a, o[0])
        )
    try:
        res = net.bert(
            input_ids=x,
            attention_mask=mask,
            output_hidden_states=features,
            return_dict=True,
        )
    finally:
        if features:
            handle.remove()
    h = res.last_hidden_state[pos]
    out = {"logits": lm(net, h, ix)}
    if features:
        out.update(
            pre=saved["pre"],
            last=h,
            cls=res.last_hidden_state[:, 0],
            m8=res.hidden_states[8][pos],
            m4=res.hidden_states[4][pos],
            mean=(res.last_hidden_state * mask[:, :, None]).sum(1)
            / mask.sum(1)[:, None],
        )
    return out


def feats(net, tok, lang, text, temp=0, features=False, bs=64):
    ix = labels(tok, lang)
    out = {}
    for ii, x, mask, pos in enc(
        tok, text, lang, temp, bs, device=next(net.parameters()).device
    ):
        r = fwd(net, x, mask, pos, ix, features)
        for k, a in r.items():
            if k not in out:
                out[k] = np.zeros((len(text), a.shape[-1]), dtype="f4")
            out[k][ii] = a.detach().cpu().numpy()
    return out


def fresh(lang):
    seed()
    net, t = bert(lang, DEVICE)
    return net, t


def fpath(ds, sp, temp=0, tag="base"):
    return C / f"{base(ds)}_{sp}_{tag}_p{temp}.npz"


def extract(net, t, ds, sp, temp=0, tag="base", features=True):
    if sp == "test":
        check_lock()
    d = corpus(ds, sp, 3)
    path = fpath(ds, sp, temp, tag)
    tick = time.time()
    vals = feats(net, t, LANG[ds], d["text"], temp, features)
    np.savez(path, **vals)
    print(
        ds,
        sp,
        temp,
        tag,
        len(d["text"]),
        round(time.time() - tick, 2),
        "sec",
        flush=True,
    )


def getfeat(ds, sp, info, temp=0, tag="base", keys=None):
    if sp == "test":
        check_lock()
    with np.load(fpath(ds, sp, temp, tag), allow_pickle=False) as z:
        return {k: z[k][info["ix"]] for k in (keys or z.files)}


def metrics(y, yp, n):
    y = np.asarray(y)
    yp = np.asarray(yp)
    cm = np.bincount(y * n + yp, minlength=n * n).reshape(n, n)
    f = 2 * np.diag(cm) / np.maximum(1, cm.sum(0) + cm.sum(1))
    rec = np.diag(cm) / np.maximum(1, cm.sum(1))
    return dict(
        n=len(y),
        acc=float(np.mean(y == yp)),
        mf=float(f.mean()),
        wf=float(f @ cm.sum(1) / len(y)),
        rec=rec.tolist(),
        f1=f.tolist(),
        cm=cm.tolist(),
    )


def few(y, logits):
    r = metrics(y, np.asarray(logits).argmax(1), logits.shape[1])
    return round(r["acc"] * 100, 2), round(r["mf"] * 100, 2)


def select(logits, n):
    return logits[:, [0, 2]] if n == 2 else logits


def basefeat(sp):
    for lang, sets in [("en", ["sst", "mosi"]), ("zh", ["sims"])]:
        net, t = fresh(lang)
        for ds in sets:
            for part in sp:
                for tm in [0, 1, 2]:
                    extract(net, t, ds, part, tm, features=tm == 0)
        del net, t


if __name__ == "__main__":
    basefeat(["test"] if "--final" in sys.argv else ["train", "valid"])
