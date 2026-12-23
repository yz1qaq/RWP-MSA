"""Unrelated masked-token probe, separated into a pilot and held-out sample."""

from native import *


def background(net, t, lang, final):
    rows = []
    gold = []
    rng = np.random.default_rng(9785)
    text = read(D / f"preserve_{lang}.json")
    for s in text:
        tok = t.encode(s, add_special_tokens=False, truncation=True, max_length=94)
        legal = [
            j
            for j, v in enumerate(tok)
            if v not in t.all_special_ids
            and any(k.isalpha() for k in t.convert_ids_to_tokens(v))
        ]
        if not legal:
            continue
        i = int(rng.choice(legal))
        gold.append(tok[i])
        tok[i] = t.mask_token_id
        rows.append([t.cls_token_id] + tok + [t.sep_token_id])
    sl = slice(128, 768) if final else slice(128)
    rows = rows[sl]
    gold = np.array(gold)[sl]
    pre = []
    for j in range(0, len(rows), 48):
        k = rows[j : j + 48]
        mx = max(map(len, k))
        x = torch.tensor(
            [r + [t.pad_token_id] * (mx - len(r)) for r in k], device=DEVICE
        )
        out = fwd(
            net,
            x,
            x.ne(t.pad_token_id).long(),
            x.eq(t.mask_token_id),
            labels(t, lang),
            True,
        )
        pre.append(out["pre"])
    return torch.cat(pre), gold


def distribution(net, x):
    I, O, L = modules(net)
    return F.log_softmax(net.cls(L(residual(net, x))), dim=-1)


def run(lang, final):
    net, t = fresh(lang)
    orig, truth = background(net, t, lang, final)
    ref = distribution(net, orig)
    gold = torch.as_tensor(truth, device=ref.device)
    row = torch.arange(len(gold), device=ref.device)
    pred = ref.argmax(-1)
    m = {}
    data = {"gold": truth}

    def compare(label, q):
        kl = (ref.exp() * (ref - q)).sum(1).clip(min=0)
        p = q.argmax(1)
        nll = -q[row, gold]
        data[label + "_kl"] = kl.cpu().numpy()
        data[label + "_pred"] = p.cpu().numpy()
        data[label + "_nll"] = nll.cpu().numpy()
        m[label] = dict(
            n=len(p),
            match=float((p == pred).float().mean()),
            correct=int((p == gold).sum()),
            kl=float(kl.mean()),
            nll=float(nll.mean()),
        )

    compare("original", ref)
    for tag in ("base", "H"):
        with edited(net, specify(lang)["both_full"] if tag == "H" else []):
            x = orig if tag == "base" else background(net, t, lang, final)[0]
            if tag == "H":
                compare("H", distribution(net, x))
            for ds, n in TASKS:
                if LANG[ds] != lang:
                    continue
                for name in ["R", "O", "Rnogate", "Onogate", "Rav0.5", "Oav0.25"]:
                    if "av" in name and ds not in ("sims", "mosi"):
                        continue
                    patch = load_file(
                        str(nativefolder(ds, n, tag) / (name + ".safetensors"))
                    )
                    with written(net, patch):
                        compare(f"{ds}{n}_{tag}_{name}", distribution(net, x))
                if tag == "base":
                    task = taskname(ds, n)
                    more = {
                        f"loc{j}": A / "stress" / task / f"location_{j}.safetensors"
                        for j in range(20)
                    }
                    more.update(
                        {
                            f"joint_{j}": A
                            / "mix"
                            / task
                            / str(j)
                            / "joint.safetensors"
                            for j in [17, 31, 47]
                        }
                    )
                    more.update(
                        {
                            "inv_" + k: A / "invariant" / task / (k + ".safetensors")
                            for k in (
                                "plain",
                                "one",
                                "eight",
                                "heavy",
                                "sham",
                                "open",
                                "wide",
                            )
                        }
                    )
                    for key, path in more.items():
                        patch = load_file(str(path))
                        with written(net, patch):
                            compare(f"{task}_alt_{key}", distribution(net, x))
            if tag == "base":
                for l, h, g in specify(lang)["both_full"]:
                    with edited(net, [[l, h, g]]):
                        compare(
                            "head_%d_%d" % (l, h),
                            distribution(net, background(net, t, lang, final)[0]),
                        )
    # Reverted state must produce the same scores.
    back = distribution(net, background(net, t, lang, final)[0])
    assert (back - ref).abs().max().item() < 1e-4
    key = "retention_" + lang + ("_final" if final else "_dev")
    dump(R / (key + ".json"), m)
    np.savez_compressed(R / (key + ".npz"), **data)
    for k, v in m.items():
        if k in ("original", "H") or (
            k.startswith(("sst", "simt")) and "_base_" in k and "_R" in k
        ):
            print(
                lang,
                k,
                v["n"],
                v["correct"],
                "match/kl/nll",
                *[round(v[z], 5) for z in ["match", "kl", "nll"]],
                flush=True,
            )


if __name__ == "__main__":
    final = "--final" in sys.argv
    if final:
        check_lock()
    for lang in ["en", "zh"]:
        run(lang, final)
