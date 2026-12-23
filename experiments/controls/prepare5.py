"""Extract only on the experiment host. Hold-out labels do not enter preprocessing or fitting."""

from lib5 import *
from transformers import BertTokenizerFast
from netw import PROMPTS, WORDS


def prepare(key):
    z = readcache(key)
    ids = np.arange(len(z["reg"]))
    if "complete" in z:
        ids = ids[z["complete"]]
    z = part(z, ids)
    g = factor(z["source"])
    blocks = factor(z["grp"])
    y = np.sign(z["reg"]).astype("i8") + 1
    tok = BertTokenizerFast.from_pretrained(tpath(key), local_files_only=True)
    lang = known(key)
    suffix = tok.encode(PROMPTS[lang][0], add_special_tokens=False)
    seq = tok(
        [str(s).replace("[MASK]", "").strip() for s in z["text"]],
        add_special_tokens=False,
        truncation=True,
        max_length=110 - len(suffix),
    )["input_ids"]
    seq = [[tok.cls_token_id] + q + suffix + [tok.sep_token_id] for q in seq]
    lens = np.array(list(map(len, seq)))
    x = np.array([q + [tok.pad_token_id] * (112 - len(q)) for q in seq], dtype="i4")
    assert (x == tok.mask_token_id).sum() == len(x) and (lens <= 112).all()
    fit = z["split"] == "train"
    geom = {}
    normed = {}
    for c in "av":
        m, s = norm5(z[c][fit])
        geom[c + "_mean"] = m
        geom[c + "_sd"] = s
        normed[c] = ((z[c] - m) / s).astype("f4")
    out = CACHE / key
    save(out / "standard.npz", **geom)
    rows = []
    for split in SPLITS:
        keep = z["split"] == split
        ret = dict(
            y=y[keep],
            idx=ids[keep],
            group=g[keep],
            block=blocks[keep],
            tokens=x[keep],
            length=lens[keep],
            **part(normed, keep)
        )
        if split == "test":
            if key in ["sims2", "meld"]:
                meta = load(ofile(key, "meta"))
                for k in ("y", "idx", "group", "block"):
                    assert np.array_equal(ret[k], meta[k]), k
                ret.update(movable=meta["movable"], order=meta["order"])
            else:
                from reassign_r2 import rearrange

                perm, ok = rearrange(key, ret, key + "3_standard_test", 0)
                ret.update(movable=ok, order=perm[499:511])
            J = ret["order"]
            assert np.all(ret["block"][J] == ret["block"]) and np.all(
                (J != np.arange(len(J[0]))) == ret["movable"]
            )
        save(out / (split + ".npz"), **ret)
        rows.append(
            dict(
                dataset=key,
                split=split,
                n=keep.sum(),
                sources=len(set(g[keep])),
                blocks=len(set(blocks[keep])),
                overlap=len(set(g[fit]) & set(g[keep])),
                movable=ret["movable"].sum() if split == "test" else "",
                d_audio=z["a"].shape[1],
                d_video=z["v"].shape[1],
                mean_length=lens[keep].mean(),
                max_length=lens[keep].max(),
                idx_sha=digest(ret["idx"]),
                input_sha=sha(out / (split + ".npz")),
            )
        )
    print(key, [(r["split"], int(r["n"])) for r in rows], rows[-1]["movable"])
    return rows


if __name__ == "__main__":
    tab5("inputs", itertools.chain.from_iterable(prepare(k) for k in DATASETS))
