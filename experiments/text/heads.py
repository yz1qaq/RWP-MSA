"""Actual in-place matrix edits, evaluated without run-time intervention."""

from netw import *
from contextlib import contextmanager

# Coordinates zero-based. Decided by the editor after reading results/screen_*.json.
HEADS = {
    "en": {"up": [(9, 5), (11, 5), (6, 1)], "down": [(8, 1), (10, 5), (5, 8)]},
    "zh": {"up": [(9, 10), (8, 0), (10, 10)], "down": [(7, 3), (4, 6)]},
}


def specify(lang):
    up = HEADS[lang]["up"]
    dn = HEADS[lang]["down"]

    def ls(zz, g):
        return [[l, h, g] for l, h in zz]

    return {
        "base": [],
        "up_half": ls(up, 0.5),
        "down_half": ls(dn, -0.5),
        "both_half": ls(up, 0.5) + ls(dn, -0.5),
        "up_full": ls(up, 1.0),
        "down_full": ls(dn, -1.0),
        "both_full": ls(up, 1.0) + ls(dn, -1.0),
        "one_up": ls(up[:1], 1.0),
        "one_down": ls(dn[:1], -1.0),
        "one_pair": ls(up[:1], 1.0) + ls(dn[:1], -1.0),
        "moderate": ls(up, 0.25) + ls(dn, -0.25),
        "reverse": ls(up, -0.5) + ls(dn, 0.5),
    }


def write_head(net, l, h, amount):
    p = net.bert.encoder.layer[l].attention.output.dense.weight[
        :, h * 64 : (h + 1) * 64
    ]
    p.mul_(1 + amount)


def head_key(l):
    return "bert.encoder.layer.%d.attention.output.dense.weight" % l


@contextmanager
def edited(net, spec):
    backup = {
        l: net.bert.encoder.layer[l].attention.output.dense.weight.clone()
        for l, h, g in spec
    }
    try:
        for l, h, g in spec:
            write_head(net, l, h, g)
        yield
    finally:
        for l, orig in backup.items():
            net.bert.encoder.layer[l].attention.output.dense.weight.copy_(orig)


def study(lang):
    net, t = fresh(lang)
    sets = ["sst", "mosi"] if lang == "en" else ["sims"]
    allr = {}
    details = {}
    for id, spec in specify(lang).items():
        group = {}
        with edited(net, spec):
            details[id] = [
                dict(
                    layer=l,
                    head=h,
                    scale=1 + scale,
                    post=net.bert.encoder.layer[l]
                    .attention.output.dense.weight[0, h * 64 : h * 64 + 5]
                    .tolist(),
                )
                for l, h, scale in spec
            ]
            for ds in sets:
                tr = corpus(ds, "train", 3)
                va = corpus(ds, "valid", 3)
                # Centering needs no labels. Bounded calibration exposure: at most 512 texts.
                ii = np.random.default_rng(956).permutation(len(tr["text"]))[:512]
                for tm in [0, 1]:
                    u = feats(net, t, lang, tr["text"][ii], tm)["logits"]
                    v = feats(net, t, lang, va["text"], tm)["logits"]
                    a = u[:, 2] - u[:, 0]
                    z = (v[:, 2] - v[:, 0] - a.mean()) / max(a.std(), 1e-7)
                    np.savez(
                        C / ("pilot1_%s_%s_%d.npz" % (ds, id, tm)),
                        train_ids=ii,
                        train=u,
                        valid=v,
                    )
                    for dkey in [ds] + (["simt"] if ds == "sims" else []):
                        for n in [2, 3]:
                            y = corpus(dkey, "valid", n)
                            idx = y["ix"]
                            y = y["y"]
                            scores = (
                                np.stack([-z, z], -1)
                                if n == 2
                                else np.stack([-z, np.full_like(z, 0.32), z], -1)
                            )
                            group[f"{dkey}_{tm}_{n}"] = dict(
                                raw=metrics(y, select(v, n)[idx].argmax(1), n),
                                center=metrics(
                                    y, select(v - u.mean(0), n)[idx].argmax(1), n
                                ),
                                ordinal=metrics(y, scores[idx].argmax(1), n),
                                mean=float(a.mean()),
                                sd=float(a.std()),
                            )
        allr[id] = group
        print(
            lang,
            id,
            {
                k: round(100 * v["ordinal"]["mf"], 2)
                for k, v in group.items()
                if k.endswith("_2") or "_0_" in k
            },
            flush=True,
        )
    runlog("pilot1_" + lang, dict(spec=specify(lang), edits=details, dev=allr))


if __name__ == "__main__":
    for lang in ["en", "zh"]:
        study(lang)
