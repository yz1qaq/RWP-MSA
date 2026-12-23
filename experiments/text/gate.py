"""A fixed program to limit interference away from the sentiment cloze context."""

from bridge import *


def counterexamples(net, t, text):
    # Random masked tokens from the *same training texts*, without sentiment prompts.
    rng = np.random.default_rng(1007)
    rows = []
    for raw in text:
        ids = t.encode(
            str(raw), add_special_tokens=False, max_length=105, truncation=True
        )
        if len(ids) < 2:
            continue
        ids = [u if u != t.mask_token_id else t.unk_token_id for u in ids]
        j = int(rng.integers(len(ids)))
        ids[j] = t.mask_token_id
        rows.append([t.cls_token_id] + ids + [t.sep_token_id])
    pre = []
    context = []
    for i in range(0, len(rows), 64):
        k = rows[i : i + 64]
        mx = max(map(len, k))
        x = torch.tensor(
            [v + [t.pad_token_id] * (mx - len(v)) for v in k], device=DEVICE
        )
        p = x == t.mask_token_id
        s = []

        def stash(m, args, out):
            s.append(out[0])

        h = net.bert.encoder.layer[-1].attention.register_forward_hook(stash)
        try:
            net.bert(input_ids=x, attention_mask=(x != t.pad_token_id).long())
        finally:
            h.remove()
        pre.append(s[0][p].cpu().numpy())
        nonpos = torch.tensor(
            [2 if v[1] == t.mask_token_id else 1 for v in k], device=x.device
        )
        context.append(
            s[0][torch.arange(len(k), device=x.device), nonpos].cpu().numpy()
        )
    return np.concatenate(pre), np.concatenate(context)


def build_gate(net, t, ds, tag):
    tr = corpus(ds, "train", 3)
    sub = centerall(ds, len(tr["ix"]))
    q = getfeat(ds, "train", tr, tag=tag, keys=["pre"])["pre"][sub]
    p, c = counterexamples(net, t, tr["text"][sub])
    X = np.vstack([q, p, c])
    Y = np.r_[np.ones(len(q)), -np.ones(len(p) + len(c))]
    w, b = affine(X, Y, 0.25)
    G = np.r_[w, b].astype("f4")
    print(
        "gate",
        ds,
        tag,
        "train response",
        [(round(lin(v, G).mean(), 3), round(lin(v, G).std(), 3)) for v in (q, p, c)],
    )
    np.save(A / f"gate_{LANG[ds]}_{tag}.npy", G)
    return G


def add_gate(patch, G):
    # Scale the signed channel before the gate, restoring its amplitude in W2.
    # For positive gate values GELU is nearly linear on BOTH units; divide by 2.
    out = {k: v.clone() for k, v in patch.items()}
    unit = max(1.0, float(out["W2"][:, 0].norm()))
    out["W1"].div_(unit)
    out["b1"].div_(unit)
    out["Wav"].div_(unit)
    out["W2"].mul_(unit / 2)
    vec = torch.as_tensor(G, device=out["W1"].device)
    out["W1"].add_(vec[:-1] * 8.0)
    out["b1"].add_(vec[-1] * 8.0)
    return out


def anchorof(lang, tag):
    return (
        read(R / ("bridge_" + lang + "_" + tag + ".json")),
        np.load(A / f"write_axis_{lang}_{tag}.npy"),
    )


if __name__ == "__main__":
    for lang, ds in [("en", "sst"), ("zh", "sims")]:
        net, t = fresh(lang)
        for tag in ["base", "H"]:
            with edited(net, specify(lang)["both_full"] if tag == "H" else []):
                build_gate(net, t, ds, tag)
