"""Reconstruct aggregate comparison rows for controls, prompts and readouts."""

import csv, statistics
from pathlib import Path
from functools import lru_cache

lab = Path(__file__).resolve().parents[1] / "reference"
if not __debug__:
    raise SystemExit("Please disable Python optimization.")
seen = set()


@lru_cache(None)
def readcsv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rows(k, **kw):
    p = lab / "controls" / (k + ".csv")
    seen.add(p.relative_to(lab).as_posix())
    return [r for r in readcsv(p) if all(r[key] == str(v) for key, v in kw.items())]


def one(k, **kw):
    x = rows(k, **kw)
    if len(x) != 1:
        raise ValueError((k, kw, len(x)))
    return x[0]


def tmpl(lg):
    return lambda en, cn: cn if lg == "zh" else en


def fmt(value, n=2, sign=False):
    f = float(value)
    return f"{f:+.{n}f}" if sign else f"{f:.{n}f}"


def fmtci(r, k, n=2, sign=False):
    return (
        "$"
        + fmt(r[k], n, sign)
        + "\\,["
        + pr(r, k + "_lo", k + "_hi", n=n, sep=",")
        + "]$"
    )


def pr(r, *keys, n=2, sep="/"):
    return sep.join((fmt(r[k], n) for k in keys))


def unit(x):
    return f"{int(x):,}"


def names5(lg):
    l = tmpl(lg)
    return {
        "external": l("External", "外部规则"),
        "compact": l("Compact", "紧凑布局"),
        "dedicated": l("Dedicated", "分立布局"),
        "parallel": l("Parallel", "并联分支"),
        "dedicated_score": l("Score LEACE", "分数擦除"),
        "dedicated_label": l("Label LEACE", "标签擦除"),
        "lora": "LoRA",
        "lora_text": l("LoRA text", "纯文本 LoRA"),
        "mag": l("Pooled MAG", "池化 MAG"),
        "late": l("Full FT", "全量微调"),
        "ft_text": l("Text FT", "纯文本微调"),
    }


def heads(lg):
    l = tmpl(lg)
    return {
        "original12": l("Original (12)", "原布局（12）"),
        "orthogonal12": l("Orthogonal (12)", "正交化（12）"),
        "silent14": l("Zero output (14)", "零输出（14）"),
        "constant14": l("Constant (14)", "减常量（14）"),
        "subtract14": l("Predicted (14)", "减估计值（14）"),
        "reverse14": l("Reversed (14)", "反向（14）"),
    }


def labels(lg):
    l = tmpl(lg)
    return {
        "sims2": "v2",
        "standard": "v2",
        "videos": l("v2 folds", "v2 五折"),
        "mosei": "MOSEI",
        "meld": "MELD",
        "sims": "SIMS-M",
        "mosi": "MOSI",
        "meld_distil": "MELD / Distil",
        "crema_distil": "CREMA-D / Distil",
        "crema": "CREMA-D",
        "crema_electra": "CREMA-D / ELECTRA",
        "meld_electra": "MELD / ELECTRA",
    }


def controls(k, m):
    lm = m.split("_")[0] if m in ("dedicated_score", "dedicated_label") else m
    d = one(k + "/decisions", model=lm)
    w = one(k + "/withdrawal", model=m, action="all")
    if lm in ("lora", "late", "mag"):
        c = one(k + "/neural_costs", method=lm)
        size = float(c["checkpoint_B"])
        dur = float(c["duration_all_s"])
        undo = 0.0
    else:
        c = one(k + "/cost", method=lm)
        size = float(c["payload_B"])
        dur = float(c["build_s"])
        undo = float(c["undo_B"])
    extras = 0.0
    extra_time = 0.0
    if lm != m:
        ts = rows(k + "/erasure", concept=m.split("_")[-1])
        assert len(ts) == 4
        extras = sum((int(r["storage_B"]) for r in ts))
        extra_time = sum((float(r["fit_s"]) for r in ts))
    return (
        d,
        w,
        c,
        dict(
            time=dur,
            extra_time=extra_time,
            peak=float(c["peak_MiB"]),
            file=size,
            undo=undo,
            extra_B=extras,
            total_time=dur + extra_time,
            total_B=size + undo + extras,
        ),
    )


def has(k):
    return k is not None and str(k).lower() not in ["", "none", "nan"]


def num(r, k, n=2):
    return fmt(r[k], n) if has(r[k]) else "--"


def pm(r, k, n=2):
    return "$" + fmt(r[k], n) + "\\pm " + fmt(r[k + "_sd"], n) + "$"


def pairm(seeds):
    return [pr(r, "test_f1", "test_acc") for r in seeds]


def qcond(k, arm="original12", p="bf16"):
    return one("centering/" + k + "_conditions", arm=arm, precision=p)


def sg(x, dp=2):
    return "$" + fmt(x, dp, True) + "$"


def matched5(lg):
    l = tmpl(lg)
    return [
        ("sims2_group5", l("v2 all", "v2 全部")),
        ("sims2_new5", l("v2 new", "v2 新增")),
        ("meld_group5", "MELD"),
    ]


def resp(k, m, a):
    return one("matched/response_and_gap", series=k, arm=m, action=a)


def ttab(cells):
    return "\n".join(
        (
            " & ".join(map(str, v)) + " \\\\" if isinstance(v, (tuple, list)) else v
            for v in cells
        )
    )


arms = ["external", "parallel", "dedicated", "dedicated_score", "lora", "late", "mag"]
keys = ["sims2", "mosei", "meld"]
gkeys = [
    "sims2",
    "meld",
    "meld_distil",
    "meld_electra",
    "crema",
    "crema_distil",
    "crema_electra",
]
qset = ["standard", "videos", "mosei", "meld"]


def folds_tbl(lg):
    l = tmpl(lg)
    names = labels(lg)
    body = []
    for key in ["sims2", "meld"]:
        if body:
            body.append("\\midrule")
        for i, (arm, lab) in enumerate(
            [
                ("external", l("External", "外部规则")),
                ("dedicated", l("Dedicated", "分立布局")),
                ("lora", l("LoRA, off", "LoRA，关闭")),
                ("lora_matched", l("LoRA, refit", "LoRA，重拟合")),
            ]
        ):
            r = one(key + "/fold_decisions", model=arm)
            body.append(
                [
                    names[key] if not i else "",
                    lab,
                    pr(r, "text_f1", "text_acc"),
                    pr(r, "f1", "acc"),
                    fmtci(r, "gain_f1", 2, True),
                    fmtci(r, "gain_acc", 2, True),
                    num(r, "max_E"),
                    num(r, "mismatch"),
                ]
            )
    return {"r5:foldcontrols": body}


def acctab(lg):

    names = names5(lg)
    labs = labels(lg)
    body = []
    for k in keys:
        if body:
            body.append("\\midrule")
        for j, m in enumerate(["lora_text", "lora", "ft_text", "late", "mag"]):
            z = sorted(
                rows(k + "/neural_seeds", method=m), key=lambda r: int(r["seed"])
            )
            assert [q["seed"] for q in z] == ["17", "31", "47"]
            c = one(k + "/neural_costs", method=m)
            d = one(k + "/decisions", model=m)
            body.append(
                [
                    labs[k] if not j else "",
                    names[m],
                    "/".join((q["best_epoch"] for q in z)),
                    *pairm(z),
                    pm(d, "f1"),
                    pm(d, "acc"),
                    unit(float(c["params"])),
                    unit(float(c["steps"])),
                ]
            )
    return {"r5:seed": body}


def resptbl(lg, short=False):
    l = tmpl(lg)
    names = names5(lg)
    names.update(
        {
            "external_score": l("External, score", "外部，分数"),
            "external_label": l("External, label", "外部，标签"),
            "dedicated_score": l("Dedicated, score", "分立，分数"),
            "dedicated_label": l("Dedicated, label", "分立，标签"),
        }
    )
    labs = labels(lg)
    body = []
    for k in keys:
        if body:
            body.append("\\midrule")
        for j, m in enumerate(
            [
                "external",
                "compact",
                "parallel",
                "dedicated",
                "dedicated_score",
                "lora",
                "mag",
            ]
            if short
            else [
                "external",
                "compact",
                "parallel",
                "dedicated",
                "external_score",
                "external_label",
                "dedicated_score",
                "dedicated_label",
                "lora",
                "late",
                "mag",
            ]
        ):
            a = k + "/withdrawal"
            f = one(a, model=m, action="all")
            d = one(k + "/decisions", model=m.split("_")[0])
            body.append(
                [
                    labs[k] if j == 0 else "",
                    names[m],
                    pr(d, "f1", "acc"),
                    *[
                        num(one(a, model=m, action=t), "E")
                        for t in ("AP", "AN", "VP", "VN")
                    ],
                    fmtci(f, "E"),
                    num(f, "gap"),
                    num(f, "changes", 1),
                ]
            )
    return {"r5:acts": body}


def costtab(lg):

    names = names5(lg)
    labs = labels(lg)
    body = []
    for k in keys:
        if body:
            body.append("\\midrule")
        for j, m in enumerate(
            [
                "external",
                "compact",
                "parallel",
                "dedicated",
                "dedicated_score",
                "dedicated_label",
                "lora_text",
                "lora",
                "ft_text",
                "late",
                "mag",
            ]
        ):
            if m in ("ft_text", "lora_text"):
                c = one(k + "/neural_costs", method=m)
                co = dict(
                    total_time=c["duration_all_s"],
                    peak=c["peak_MiB"],
                    file=c["checkpoint_B"],
                    undo=None,
                    extra_B=None,
                )
            else:
                d, w, c, co = controls(k, m)
            nn = "duration_all_s" in c
            if nn:
                co.update(undo=None, extra_B=None)
            body.append(
                [
                    labs[k] if j == 0 else "",
                    names[m],
                    num(c, "fit_s", 3),
                    num(c, "validation_s" if nn else "cal_s", 3),
                    num(c, "serialization_s" if nn else "pack_s", 3),
                    num(co, "total_time", 3),
                    unit(round(float(co["peak"]))),
                    unit(float(co["file"])),
                    unit(co["undo"]) if co["undo"] else "--",
                    unit(co["extra_B"]) if co["extra_B"] else "--",
                ]
            )
    return {"r5:costs": body}


def foldpair(lg):
    l = tmpl(lg)
    names = labels(lg)
    body = []
    for k in ["sims2", "meld"]:
        for i, (m, lab) in enumerate(
            [("lora", l("off", "关闭")), ("lora_matched", l("refit", "重拟合"))]
        ):
            r = one(k + "/fold_paired", first=m, second="dedicated")
            body.append(
                [
                    names[k] if i == 0 else "",
                    lab,
                    *[
                        fmtci(r, q, 2, True)
                        for q in ("f1", "acc", "gain_f1", "gain_acc")
                    ],
                ]
            )
    return {"r5:diff": body}


def extraction(lg):

    b = []
    for k in keys:
        rr = rows(k + "/text_cost")
        t = rr[1:]
        b.append(
            [
                labels(lg)[k],
                unit(rr[0]["n"]),
                fmt(statistics.median((float(u["extract_s"]) for u in t)), 3),
                fmt(statistics.median((float(u["peak_MiB"]) for u in t)), 0),
            ]
        )
    return {"r5:extraction": b}


def nu_tab(lg):

    nm = labels(lg)
    body = []
    for k in ["mosi", "sims", "mosei"]:
        if body:
            body.append("\\midrule")
        for i, r in enumerate(rows("neutral_decisions", dataset=k)):
            d = "--"
            if r["arm"] == "offset":
                u = one(
                    "neutral_changes",
                    dataset=k,
                    arm=r["weight"] + "_offset",
                    reference=r["weight"] + "_fixed",
                )
                d = fmtci(u, "f1", 2, True)
            body.append(
                [
                    nm[k] if not i else "",
                    r["weight"],
                    num(r, "q", 3),
                    pr(r, "f1", "acc"),
                    r["U_tp"] + "/" + unit(r["neutral"]),
                    r["U_fp"],
                    num(r, "U_rec"),
                    num(r, "U_f1"),
                    d,
                ]
            )
    return {"r5:neutral": body}


def prompt_tab(lg):
    l = tmpl(lg)
    nm = {
        "original": l("Original", "原始"),
        "fixed": l("Fixed", "固定"),
        "refit": l("Refit", "重拟合"),
    }
    body = []
    for r in rows("prompt_decisions"):
        body.append(
            [
                r["suffix"],
                nm[r["fit"]],
                unit(r["nonpositive"]),
                num(r, "mean_gate", 3),
                pr(r, "ext_f1", "ext_acc"),
                pr(r, "full_f1", "full_acc"),
                num(r, "full_U_rec"),
                num(r, "max_E"),
                fmt(100 * int(r["ideal_diff"]) / (4 * int(r["n"]))),
            ]
        )
    return {"r5:word": body}


def geo_tab(lg):

    body = []
    for k in gkeys[1:]:
        a = one(k + "/geometry", setting="ridge")
        c = one(k + "/geometry", setting="initial")
        if k == "crema":
            body.append("\\midrule")
        body.append(
            [
                labels(lg)[k] + (" / BERT" if k in ("meld", "crema") else ""),
                a["hidden"] + "/" + a["proj"],
                pr(a, "jac_condition_50", "jac_condition_95"),
                *[
                    num(a, f + "_RMS", 4)
                    for f in ("old", "slots", "gating", "linear", "curvature")
                ],
                pr(c, "full_rms", n=3) + "/" + pr(a, "full_rms", n=3),
                num(a, "inc_rms", 4),
            ]
        )
    return {"r5:geo": body}


def correct_tab(lg):

    body = []
    for k in gkeys:
        data = rows(k + "/corrections")
        assert [d["setting"] for d in data] == ["prior", "mean", "identity", "local"]
        b, c, d, e = data
        if k in ["meld", "crema"]:
            body.append("\\midrule")
        body.append(
            [
                labels(lg)[k] + (" / BERT" if k in ["meld", "crema"] else ""),
                pr(b, "f1", "acc"),
                pr(e, "f1", "acc"),
                *[num(r, "mismatch") for r in data],
                num(b, "ideal") + "/" + num(e, "ideal"),
                num(b, "max_E") + "/" + num(e, "max_E"),
            ]
        )
    return {"r5:corr": body}


def correctionpage(lg):

    b = []
    for k in gkeys:
        if k in ["meld", "crema"]:
            b.append("\\midrule")
        ref = one(k + "/corrections", setting="prior")
        q = one(k + "/corrections", setting="local")
        b.append(
            [
                labels(lg)[k] + (" / BERT" if k in ["meld", "crema"] else ""),
                pr(ref, "full_rms", n=3) + "/" + pr(q, "full_rms", n=3),
                fmtci(q, "mismatch_minus_prior", 2, True),
                fmtci(q, "ideal_minus_prior", 2, True),
                *[
                    num(one(k + "/correction_actions", setting="local", action=j), "E")
                    for j in ("AP", "AN", "VP", "VN")
                ],
            ]
        )
    return {"r5:local": b}


def qdata(lg, short=False):
    l = tmpl(lg)
    nm = labels(lg)
    body = []
    for k in qset:
        if body:
            body.append("\\midrule")
        d = one("centering/" + k + "_external")
        r = qcond(k)
        body.append(
            [
                nm[k],
                unit(r["n"]) + "/" + unit(r["movable"]),
                l("External", "外部规则"),
                pr(d, "text_f1", "text_acc"),
                pr(d, "f1", "acc"),
                fmtci(d, "gain_f1", 2, True),
                fmtci(d, "gain_acc", 2, True),
                "0.000",
                "0.00",
            ]
        )
        for arm, p, lab in [
            ("original12", "fp32last", "12 FP32"),
            ("original12", "bf16", "12 BF16"),
            ("subtract14", "bf16", "14 BF16"),
        ]:
            x = qcond(k, arm, p)
            body.append(
                [
                    "",
                    "",
                    lab,
                    pr(x, "text_f1", "text_acc"),
                    pr(x, "f1", "acc"),
                    fmtci(x, "gain_f1", 2, True),
                    fmtci(x, "gain_acc", 2, True),
                    num(x, "max_E", 3),
                    num(x, "gap"),
                ]
            )
    return {"r5:qclass": body}


def qdetail(lg):

    nm = labels(lg)
    arms5 = heads(lg)
    body = []
    for k in qset:
        if body:
            body.append("\\midrule")
        for j, (arm, lab) in enumerate(arms5.items()):
            b = qcond(k, arm)
            f = qcond(k, arm, "fp32last")
            body.append(
                [
                    nm[k] if not j else "",
                    lab,
                    num(b, "common", 3),
                    pr(b, "f1", "acc"),
                    fmtci(b, "max_E"),
                    num(b, "gap"),
                    pr(f, "f1", "acc"),
                    num(f, "max_E", 3),
                    num(f, "gap"),
                ]
            )
    return {"r5:qcontrols": body}


def qpair(lg, short=False):

    nm = labels(lg)
    names = heads(lg)
    b = []
    for k in qset:
        if b:
            b.append("\\midrule")
        for j, arm in enumerate(
            ["original12", "silent14"]
            if short
            else ["original12", "silent14", "constant14"]
        ):
            x = one(
                "centering/" + k + "_differences",
                first="bf16_subtract14",
                second="bf16_" + arm,
            )
            b.append(
                [
                    nm[k] if not j else "",
                    names[arm],
                    *[fmtci(x, u, 2, True) for u in ("max_E", "gap", "f1", "acc")],
                ]
            )
    return {"r5:qpaired": b}


def qties(lg):

    nm = labels(lg)
    b = []
    for k in qset:
        for j, arm in enumerate(["original12", "subtract14"]):
            r = qcond(k, arm)
            b.append(
                [
                    nm[k] if not j else "",
                    [12, 14][j],
                    *[
                        unit(r[u])
                        for u in (
                            "denominator",
                            "raw",
                            "actual_tie",
                            "ideal_tie",
                            "tied",
                            "minimum",
                            "maximum",
                            "classification_ties",
                        )
                    ],
                ]
            )
    return {"r5:qties": b}


def qread(lg):
    l = tmpl(lg)

    b = []
    for text, arm in [
        (l("Original rows", "原始权重行"), "bf16"),
        (l("FP32 rows", "读出 FP32"), "fp32_rows"),
        (l("Three centered, FP32", "三行中心化，FP32"), "center_fp32"),
        (l("Centered, then round scores", "中心化后舍入分数"), "center_fp32_round"),
        (l("Three centered, BF16", "三行中心化，BF16"), "center_bf16"),
        (l("Whole vocabulary, BF16", "全词表中心化，BF16"), "vocabulary_bf16"),
    ]:
        row = [text]
        for k in qset:
            r = one("readout/" + k + "_decisions", arm=arm)
            row.extend([num(r, "max_E"), num(r, "gap")])
        b.append(row)
    return {"r5:readout": b}


def qcheck(lg):
    l = tmpl(lg)
    nm = labels(lg)
    b = []
    for k in ["standard", "mosei", "meld"]:
        for j, arm in enumerate(
            ["projected", "constant", "subtract14"]
            if k == "standard"
            else ["original12", "subtract14"]
        ):
            for p in ("fp32last", "bf16"):
                f = (
                    "qwen_native"
                    if arm in ("projected", "constant")
                    else (
                        "centering_native" if k == "standard" else k + "/english_native"
                    )
                )
                allr = rows(f)
                z = [
                    v
                    for v in allr
                    if v["precision"] == p and v.get("arm", v.get("mode", arm)) == arm
                ]
                assert z, (k, arm, p)
                t = {
                    "original12": l("Original (12)", "原布局（12）"),
                    "projected": l("Original (12)", "原布局（12）"),
                    "constant": l("Constant input (12)", "常数输入（12）"),
                    "subtract14": l("Predicted (14)", "减估计值（14）"),
                }
                b.append(
                    [
                        nm[k] if j == 0 and p == "fp32last" else "",
                        t[arm] if p == "fp32last" else "",
                        l("FP32 last", "末层 FP32") if p == "fp32last" else "BF16",
                        unit(sum((int(v["n"]) for v in z))),
                        *[
                            sum((int(v[col]) for v in z))
                            for col in ("three_diff", "shaped_diff", "fixed_diff")
                        ],
                        num({"x": max((float(v["shaped_abs"]) for v in z))}, "x", 5),
                        num({"x": max((float(v["fixed_abs"]) for v in z))}, "x", 5),
                    ]
                )
        b.append("\\midrule")
    return {"r5:qnative": b[:-1]}


def qbatches(lg):
    l = tmpl(lg)
    b = []
    for tag, name in [
        ("qwen_shapes", l("Original (12)", "原布局（12）")),
        ("centering_shapes", l("Predicted (14)", "减估计值（14）")),
    ]:
        for d in rows(tag):
            if "bf16" not in d["arm"] or d["mode"] == "constant":
                continue
            b.append(
                [
                    name,
                    (
                        l("Matched", "同形状")
                        if "fixed" not in d["arm"]
                        else l("Fixed", "固定")
                    ),
                    pr(d, "f1", "acc"),
                    num(d, "max_E"),
                    num(d, "gap"),
                ]
            )
    x = qcond("standard", "subtract14", "bf16")
    if len(b) == 3:
        b.append(
            [
                name,
                l("Fixed", "固定"),
                pr(x, "f1", "acc"),
                num(x, "max_E"),
                num(x, "gap"),
            ]
        )
    assert len(b) == 4, b
    return {"r5:shapes": b}


def resources5(lg):

    b = []
    for k in keys:
        if b:
            b.append("\\midrule")
        for i, m in enumerate(["external", "dedicated", "lora", "late", "mag"]):
            d, w, c, o = controls(k, m)
            b.append(
                [
                    labels(lg)[k] if not i else "",
                    names5(lg)[m],
                    num(o, "total_time", 3),
                    unit(round(o["peak"])),
                    unit(o["file"]),
                    unit(o["undo"]) if o["undo"] else "--",
                ]
            )
    return {"short:resources": b}


def matchedsupp(lg):

    b = []
    counts = []
    for k, name in matched5(lg):
        if b:
            b.append("\\midrule")
        s = rows("matched/score_agreement", series=k)
        mm = [r for r in s if r["arm"].startswith("mix")]
        assert len(mm) == 10
        assert not any(
            (int(r["full_mismatch"]) or int(r["ideal_mismatch"]) for r in mm)
        )
        compact = next((r for r in s if r["arm"] == "compact"))

        def mmx(key):
            return max((float(r[key]) for r in mm))

        def mexp(o):
            m, p = ("%.2e" % o).split("e")
            return "$" + m + "\\times10^{" + str(int(p)) + "}$"

        changes = [
            abs(float(u["E"]) - float(u["shared_E"]))
            for u in rows("matched/response_and_gap", series=k)
            if u["arm"].startswith("mix")
        ]
        counts.append(
            [
                name,
                unit(s[0]["groups"]),
                unit(s[0]["n"]),
                unit(s[0]["decisions"]),
                mexp(mmx("delta_contrast_rms")),
                mexp(mmx("delta_contrast_max")),
                mexp(max(changes)),
                compact["full_mismatch"],
                compact["ideal_mismatch"],
            ]
        )
        for i, ax in enumerate(("AP", "AN", "VP", "VN")):
            d = resp(k, "dedicated", ax)
            m = resp(k, "median", ax)
            b.append(
                [
                    name if not i else "",
                    ax,
                    num(d, "E"),
                    num(m, "E"),
                    fmtci(m, "E_diff"),
                    num(d, "gap"),
                    num(m, "gap"),
                    fmtci(m, "gap_diff"),
                ]
            )
    return {"r5:matched": b, "r5:reference": counts}


def main_controls(lg):
    names = names5(lg)
    names["dedicated_score"] = tmpl(lg)("Dedicated + LEACE", "分立布局 + LEACE")
    table = []
    for model in arms:
        row = [names[model]]
        for key in keys:
            d, w, c, cost = controls(key, model)
            tm = cost["total_time"]
            row += [pr(d, "f1", "acc"), fmt(w["E"]), fmt(tm, 3 if tm < 10 else 2)]
        table.append(row)
    return {"r5:controls": table}


def main_decoder(lg):
    out = []
    for k in ["standard", "mosei", "meld", "videos"]:
        v = qcond(k, p="fp32last")
        u = qcond(k)
        q = qcond(k, "subtract14")
        out.append(
            [
                labels(lg)[k],
                pr(v, "f1", "acc"),
                fmt(v["max_E"], 3),
                pr(u, "f1", "acc"),
                fmt(u["max_E"]),
                fmt(q["max_E"]),
            ]
        )
    return {"r5:qresults": out}


def main_folds(lg):
    body = []
    for key, name in matched5(lg):
        d = resp(key, "dedicated", "VP")
        m = resp(key, "median", "VP")
        body.append(
            [name, num(d, "E"), num(m, "E"), fmtci(m, "E_diff"), fmtci(m, "gap_diff")]
        )
    return {"r4:folds": body}


FULL = [
    folds_tbl,
    acctab,
    resptbl,
    costtab,
    foldpair,
    extraction,
    nu_tab,
    prompt_tab,
    geo_tab,
    correct_tab,
    correctionpage,
    qdata,
    qdetail,
    qpair,
    qties,
    qread,
    qcheck,
    qbatches,
    matchedsupp,
]


ROOTS = {
    "main": [main_controls, main_decoder, main_folds],
    "supplement": FULL,
    "supplement-selected": [folds_tbl, matchedsupp, resptbl, resources5, qdata, qpair],
}


def allrows(lg):
    for doc, builders in ROOTS.items():
        for b in builders:
            seen.clear()
            result = (
                b(lg, True) if doc == "supplement-selected" and b is resptbl else b(lg)
            )
            for key, data in result.items():
                rows = [
                    [str(cell) for cell in row]
                    for row in data
                    if not isinstance(row, str)
                ]
                yield doc, key, rows, sorted(seen)
