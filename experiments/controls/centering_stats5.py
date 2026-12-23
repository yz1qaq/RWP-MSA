"""Read-only evaluation of fixed scores. Paired draws for BF16, FP32-last and common-direction controls."""

from tie5 import countties
from folds5 import *
from source_stats4 import boot4
from lib4 import cirow, average

O = OUT / "centering"
PP = PATCH / "centering"
ARMS = [
    "original12",
    "orthogonal12",
    "silent14",
    "constant14",
    "subtract14",
    "reverse14",
]


def pack(block, arm, prec):
    folder = O / block
    src = PP / block
    chk = read(folder / "complete.json")
    lock = read(src / "locked.json")
    assert sha(src / "locked.json") == chk["lock"]
    assert lock["terms"] == sha(src / "terms.npz") and lock["patches"][arm] == sha(
        src / (arm + ".safetensors")
    )
    path = folder / arm / (prec + ".npz")
    assert sha(path) == chk["hashes"][arm + "_" + prec]
    m = load(folder / "meta.npz")
    x = load(folder / "external.npz")
    z = units(load(path), "program")
    if block.isdigit():
        _, ref, _, _ = pick_fold("sims2", int(block))
    else:
        ref = data5("sims2" if block == "standard" else block, "test")
    for k in m:
        assert np.array_equal(m[k], ref[k])
    p = z["full"][0]
    d = dresp(z["full"])
    error = []
    for j, a in enumerate(AX):
        dn = dresp(z[a])
        e = dn - d
        e[:, :, j] = dn[:, :, j]
        error.append((e**2).mean(0))
    out = dict(
        y=m["y"],
        group=m["group"],
        idx=m["idx"],
        ok=m["movable"],
        full=p,
        text=z["text"],
        ext=x["full"],
        ext_text=x["text"],
        den=(d**2).mean(0),
        num=np.stack(error, axis=1),
        **countties(z, x, 1.0)
    )
    return out


def summary(key):
    folds = [str(i) for i in range(5)] if key == "videos" else [key]
    data = []
    points = {}
    draws = {}
    numbers = []
    terms = []
    perfold = []
    diff = []
    for f in folds:
        z = load(PP / f / "terms.npz")
        terms.append(
            dict(
                dataset=key,
                fold=f,
                training=len(z["train"]),
                **{k: float(v) for k, v in z.items() if np.ndim(v) == 0},
                units=" ".join(str(q + 1) for q in z["indices"])
            )
        )
    original = None
    for prec in ["bf16", "fp32last"]:
        for name in ARMS:
            parts = [pack(f, name, prec) for f in folds]
            for f, t in zip(folds, parts):
                valid = t["ok"]
                e = 100 * np.sqrt(t["num"][valid].mean(0) / t["den"][valid].mean(0))
                perfold.append(
                    dict(
                        key=key,
                        fold=f,
                        arm=name,
                        precision=prec,
                        n=len(t["y"]),
                        movable=valid.sum(),
                        E=e.max(),
                        common=4 * abs(t["full"].mean(1)).mean(),
                        gap=100 * t["raw"].mean(),
                        **quick(t["y"], t["full"])
                    )
                )
            t = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
            y = t["y"]
            g = t["group"]
            ok = t["ok"]
            if original is None:
                original = t
                assert len(set(t["idx"])) == len(y)
                assert len(set(g)) == sum(len(set(q["group"])) for q in parts)
                if key == "videos":
                    by, w = boot4(g, "cv/sims2_group5")
                    bg, wg = by, w
                    use = np.arange(len(y))
                else:
                    by, w = draw5(
                        g, "qwen5/base" if key == "standard" else key + "/test"
                    )
                    bg, wg = draw5(
                        g[ok],
                        "qwen5/paired" if key == "standard" else key + "/response",
                    )
                    use = ok
                s, S, _ = per_metrics(by, w, y, pred(t["ext"]))
                h, H, _ = per_metrics(by, w, y, pred(t["ext_text"]))
                extrow = dict(key=key, n=len(y), groups=len(set(g)), movable=ok.sum())
                for m in ("f1", "acc"):
                    for prefix, b, v in [
                        ("", s[m], S[m]),
                        ("text_", h[m], H[m]),
                        ("gain_", s[m] - h[m], S[m] - H[m]),
                    ]:
                        extrow.update(bounds(prefix + m, b, v))
                tab5("centering/" + key + "_external", [extrow])
            for k in ("idx", "group", "ok", "y", "ext", "ext_text"):
                assert np.array_equal(original[k], t[k])
            if name == "original12":
                base = t["full"]
            f, Q, _ = per_metrics(by, w, y, pred(t["full"]))
            b, B, _ = per_metrics(by, w, y, pred(t["text"]))
            point = {}
            draw = {}
            for k in ("f1", "acc"):
                point.update({k: f[k], "text_" + k: b[k], "gain_" + k: f[k] - b[k]})
                draw.update({k: Q[k], "text_" + k: B[k], "gain_" + k: Q[k] - B[k]})
            vals = {
                "gap": 100 * t["raw"].mean(1),
                "common": 4 * abs(t["full"].mean(1)),
                "old_changed": 100 * (pred(base) != pred(t["full"])),
                "disagreement": 100 * (pred(t["ext"]) != pred(t["full"])),
                "error2": ((t["full"] - t["ext"]) @ BASIS) ** 2,
                "centered": 4 * abs(t["full"] - t["full"].mean(1, keepdims=True)),
            }
            for k, v in vals.items():
                point[k] = v.mean()
                draw[k] = average(v if v.ndim == 1 else v.mean(1), w, by)
            point["score_RMS"] = np.sqrt(point.pop("error2"))
            draw["score_RMS"] = np.sqrt(draw.pop("error2"))
            den = t["den"] * ok[:, None]
            num = t["num"] * ok[:, None, None]
            assert (den.sum(0) > 0).all()
            dat = 100 * np.sqrt(num.sum(0) / den.sum(0))
            boot_d = wg @ grouptotal(bg, den[use])
            boot_n = wg @ grouptotal(bg, num[use].reshape(len(bg), 16))
            assert (boot_d > 0).all()
            per = 100 * np.sqrt(boot_n.reshape(len(wg), 4, 4) / boot_d[:, None, :])
            point["max_E"] = dat.max()
            draw["max_E"] = per.max((1, 2))
            tag = dict(
                key=key,
                arm=name,
                precision=prec,
                n=len(y),
                groups=len(set(g)),
                movable=ok.sum(),
                responses=len(set(g[ok])),
            )
            for j, a in enumerate(AX):
                bad = t["raw"][:, j] * 100
                numbers.append(
                    dict(
                        **tag,
                        action=a,
                        **dict(zip(AX, dat[j])),
                        **bounds("E", dat[j].max(), per[:, j].max(1)),
                        **bounds("gap", bad.mean(), average(bad, w, by))
                    )
                )
            counts = {
                k: int(t[k].sum())
                for k in (
                    "tied",
                    "actual_tie",
                    "ideal_tie",
                    "raw",
                    "stable",
                    "minimum",
                    "maximum",
                )
            }
            counts["classification_ties"] = int(
                (
                    np.sort(t["full"], axis=1)[:, 2] - np.sort(t["full"], axis=1)[:, 1]
                    <= 1e-10
                ).sum()
            )
            row = dict(
                **tag,
                **cirow("", point, draw, list(point)),
                **counts,
                denominator=4 * len(y)
            )
            data.append(row)
            points[prec, name] = point
            draws[prec, name] = draw
            print(
                key,
                prec,
                name,
                "E",
                round(row["max_E"], 5),
                "gap",
                row["raw"],
                "F1",
                round(row["f1"], 3),
                "acc",
                round(row["acc"], 3),
            )
            save(O / "statistics" / key / (prec + "_" + name + ".npz"), **draw)
            if name == "original12" and key in ("standard", "videos"):
                if key == "standard":
                    r = next(
                        r
                        for r in rows5("qwen_stages")
                        if r["arm"] == prec and r["scale"] == "4"
                    )
                else:
                    r = next(
                        r
                        for r in rows5("sims2/decoder_fold_decisions")
                        if r["model"] == "qwen_" + prec
                    )
                for k in ("max_E", "f1", "acc", "gain_f1", "gain_acc"):
                    for tail in ("", "_lo", "_hi"):
                        if k + tail in r:
                            assert abs(row[k + tail] - float(r[k + tail])) < 1e-8, (
                                k + tail,
                                row[k + tail],
                                r[k + tail],
                            )
    for p, n in points:
        targets = []
        if n == "subtract14":
            targets.extend((p, a) for a in ARMS if a != n)
        if p == "fp32last":
            targets.append(("bf16", n))
        for pair in targets:
            x = points[p, n]
            u = points[pair]
            a = draws[p, n]
            b = draws[pair]
            diff.append(
                dict(
                    key=key,
                    first=p + "_" + n,
                    second=pair[0] + "_" + pair[1],
                    **cirow(
                        "",
                        {k: x[k] - u[k] for k in x},
                        {k: a[k] - b[k] for k in x},
                        list(x),
                    )
                )
            )
    for file, table in [
        ("conditions", data),
        ("actions", numbers),
        ("parameters", terms),
        ("splits", perfold),
        ("differences", diff),
    ]:
        tab5("centering/" + key + "_" + file, table)


if __name__ == "__main__":
    for key in sys.argv[1:] or ["standard", "videos", "mosei", "meld"]:
        summary(key)
