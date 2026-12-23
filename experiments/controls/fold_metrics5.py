"""Audit paired source-disjoint results. Pool predictions within seeds first, then average metrics."""

from folds5 import *
from source_stats4 import calc, boot4, concat, cirow, summarystats, outcome
from tie5 import countties
from metrics5 import ms


def decoder(te, f, precision):
    root = OUT / "folds/sims2" / str(f) / "qwen"
    src = PATCH / "folds/sims2" / str(f) / "qwen"
    meta = load(root / "metadata.npz")
    assert all(np.array_equal(te[k], v) for k, v in meta.items())
    lock = read(src / "locked.json")
    tr, _, _, _ = pick_fold("sims2", f)
    assert lock["patch"] == sha(src / "projected.safetensors") and lock["coeff"] == sha(
        src / "coeff.npz"
    )
    assert lock["old"] == sha(src / "original.safetensors") and lock["idx"] == digest(
        tr["idx"]
    )
    ext = load(root / "external.npz")
    d = units(load(root / (precision + ".npz")), "program")
    p = d["full"][0]
    base = dresp(d["full"])
    sums = []
    post = []
    bad = []
    tie = countties(d, ext, 1.0)
    for i, k in enumerate(AX):
        q = d[k]
        after = dresp(q)
        diff = after - base
        diff[..., i] = after[..., i]
        sums.append(np.stack([(base**2).mean(0), (diff**2).mean(0)], -1))
        r = outcome(p, q[0], ext, k)
        assert np.array_equal(tie["raw"][:, i], r["mismatch"])
        bad.append(r["mismatch"])
        post.append(r["post"])
    return (
        dict(
            y=te["y"],
            idx=te["idx"],
            group=te["group"],
            ok=te["movable"],
            fold=np.full(len(p), f),
            text=pred(d["text"]),
            pred=pred(p),
            sums=np.stack(sums, 1),
            bad=np.stack(bad, 1),
            post=np.stack(post, 1),
        ),
        tie,
        ext,
    )


def modeldata(ds, name, fold, seed, z, tr):
    ev = OUT / "folds" / ds / str(fold) / name / str(seed)
    src = PATCH / "folds" / ds / str(fold) / name / str(seed)
    lock = read(src / "locked.json")
    info = read(ev / "complete.json")
    assert info["locked"] == sha(src / "locked.json") and info["scores"] == sha(
        ev / "scores.npz"
    )
    assert (
        lock["train"] == digest(tr["idx"])
        and lock["checkpoint"] == sha(src / "model.safetensors")
        and lock["epochs"] == 5
    )
    assert all(
        lock[a] == info[a] == b
        for a, b in zip(("dataset", "method", "seed", "fold"), (ds, name, seed, fold))
    )
    out = load(ev / "scores.npz")
    for k in ["idx", "group", "y"]:
        assert np.array_equal(out[k], z[k])
    q = pred(out["pred"])
    if name == "lora":
        summed = out["components"].sum(0) @ BASIS.T
        assert abs(summed - out["pred"]).max() < 1e-4
        assert (q != pred(summed)).sum() == info["forward_changes"]
        assert np.array_equal(pred(out["components"][0] @ BASIS.T), pred(out["text"]))
    assert abs(quick(z["y"], out["pred"])["f1"] - info["f1"]) < 1e-8
    return out, dict(
        dataset=ds,
        method=name,
        fold=fold,
        seed=seed,
        train=len(tr["y"]) if "y" in tr else len(tr["idx"]),
        n=len(q),
        groups=len(set(z["group"])),
        forward_changes=info["forward_changes"],
        steps=lock["steps"],
        params=lock["params"],
        train_seconds=sum(v["seconds"] for v in lock["trace"]),
        checkpoint=lock["checkpoint"],
        predictions=info["scores"],
        f1=info["f1"],
        acc=info["acc"],
    )


def analyze(ds, extra):
    tag = ds + "_group5"
    root = R4 / "outputs/cv" / tag
    dest = OUT / "folds" / ds
    ref = load(root / "dedicated_pred.npz")
    y = ref["y"]
    g = ref["group"]
    by, w = boot4(g, "cv/" + tag)
    draws = load(root / "source_draws.npz")
    assert np.array_equal(w, draws["weights"]) and np.array_equal(
        draws["source"], np.unique(g)
    )
    assert len(set(ref["idx"])) == len(y)
    splits = [pick_fold(ds, f) for f in range(5)]
    assert all(
        np.array_equal(np.concatenate([a[1][k] for a in splits]), ref[k])
        for k in ("group", "idx", "y")
    )
    then = set()
    for tr, te, _, _ in splits:
        assert not set(te["group"]) & then
        assert set(te["idx"]) | set(tr["idx"]) == set(ref["idx"])
        then.update(te["group"])
    assert len(then) == w.shape[1]
    fixed = dict(dataset=ds, n=len(y), groups=len(then), movable=int(ref["ok"].sum()))
    values = {}
    rows = []
    changes = []
    seed_rows = []
    fits = []
    tied = []

    def nameval(name, predlist, base, tag="off"):
        assert name not in values
        logs = []
        boots = []
        for j, (full, txt) in enumerate(zip(predlist, base)):
            f, F, _ = per_metrics(by, w, y, full)
            t, T, _ = per_metrics(by, w, y, txt)

            def combine(a, b):
                return {
                    k: v
                    for key in ("f1", "acc")
                    for k, v in (
                        (key, a[key]),
                        ("text_" + key, b[key]),
                        ("gain_" + key, a[key] - b[key]),
                    )
                }

            logs.append(combine(f, t))
            boots.append(combine(F, T))
            seed_rows.append(
                dict(
                    **fixed,
                    model=name,
                    text=tag,
                    seed=SEEDS[j] if len(predlist) > 1 else "",
                    **logs[-1]
                )
            )
        common = dict(**fixed, model=name, text=tag, seeds=len(predlist))
        s = {}
        draw = {}
        for k in logs[0]:
            m, sd = ms([r[k] for r in logs])
            a = np.mean([r[k] for r in boots], axis=0)
            s[k] = m
            draw[k] = a
            common.update(bounds(k, m, a))
            common[k + "_sd"] = sd
        values[name] = (s, draw)
        return common

    def pair(a, b):
        sa, da = values[a]
        sb, db = values[b]
        r = dict(**fixed, first=a, second=b)
        for k in sa:
            r.update(bounds(k, sa[k] - sb[k], da[k] - db[k]))
        changes.append(r)

    def audit(name, d):
        assert all(
            np.array_equal(ref[k], d[k]) for k in ("idx", "y", "group", "ok", "fold")
        )
        s, b = calc(d, by, w)
        row = nameval(name, [d["pred"]], [d["text"]])
        for k, v in values[name][0].items():
            assert abs(v - s[k]) < 1e-9
        row.update(cirow("", s, b, [k for k in s if k not in row]))
        rows.append(row)
        if name in ("external", "dedicated"):
            old = load(root / (name + "_draws.npz"))
            for k in b:
                assert np.allclose(b[k], old[k], atol=1e-9, rtol=0)
        else:
            save(dest / (name + "_draws.npz"), **b)
        print(
            "pooled",
            name,
            round(s["f1"], 3),
            round(s["gain_f1"], 3),
            round(s["max_E"], 5),
            flush=True,
        )

    for name in ("external", "dedicated"):
        audit(name, load(root / (name + "_pred.npz")))
    pair("dedicated", "external")
    if ds == "sims2" and "--without-qwen" not in sys.argv:
        for precision in ("fp32last", "bf16"):
            name = "qwen_" + precision
            models, ties, external = zip(
                *[decoder(te, f, precision) for f, (_, te, _, _) in enumerate(splits)]
            )
            d = concat(models)
            tie = concat(ties)
            save(dest / (name + "_pred.npz"), **d)
            save(dest / (name + "_ties.npz"), **tie)
            tied.append(
                dict(
                    **fixed,
                    model=name,
                    **{k: int(v.sum()) for k, v in tie.items()},
                    denominator=4 * len(y)
                )
            )
            audit(name, d)
            pair(name, "dedicated")
            if precision == "fp32last":
                ext = concat(external)
                rows.append(
                    nameval("qwen_external", [pred(ext["full"])], [pred(ext["text"])])
                )
            pair(name, "qwen_external")
        pair("qwen_fp32last", "qwen_bf16")
    if extra:
        store = {}
        for model in ("lora", "lora_text"):
            for sd in SEEDS:
                scores = []
                for f, (tr, te, _, _) in enumerate(splits):
                    out, log = modeldata(ds, model, f, sd, te, tr)
                    fits.append(log)
                    scores.append(out)
                store[model, sd] = {
                    k: np.concatenate([pred(z[k]) for z in scores])
                    for k in (("pred", "text") if model == "lora" else ("pred",))
                }
        allp = [store["lora", sd]["pred"] for sd in SEEDS]
        for name, model, txtkey in [
            ("lora", "lora", "text"),
            ("lora_matched", "lora_text", "pred"),
        ]:
            rows.append(
                nameval(
                    name,
                    allp,
                    [store[model, sd][txtkey] for sd in SEEDS],
                    "off" if model == "lora" else "separate",
                )
            )
            pair(name, "dedicated")
            if ds == "sims2" and "--without-qwen" not in sys.argv:
                pair(name, "qwen_fp32last")
        assert len(fits) == 30
        print(
            "lora",
            ds,
            values["lora"][0],
            values["lora_matched"][0],
            sum(r["forward_changes"] for r in fits),
            flush=True,
        )
        tab5(ds + "/fold_fits", fits)
    stem = ds + "/fold_" if extra else ds + "/decoder_fold_"
    if "--without-qwen" in sys.argv:
        stem = ds + "/trained_fold_"
    for tag, data in [
        ("decisions", rows),
        ("paired", changes),
        ("seeds", seed_rows),
        ("ties", tied),
    ]:
        if data:
            tab5(stem + tag, data)


if __name__ == "__main__":
    validate_plan()
    analyze(sys.argv[1], "decoder" not in sys.argv[2:])
