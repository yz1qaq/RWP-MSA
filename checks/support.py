"""Numeric exports for the early comparisons and supplementary controls."""

from statistics import median

from .claims import AXES, DOMAINS, one, rows

DATA = {"sims2": "v2", "meld": "MELD", "crema": "CREMA-D"}
TEXT = {
    "sst": "SST",
    "mosi": "MOSI",
    "simt": "SIMS-T",
    "sims": "SIMS-M",
    "mosei": "MOSEI",
}
CLASSIC = {
    "sims23_standard_test": "CH-SIMS v2",
    "meld3_standard_test": "MELD",
    "mvsam3_standard_test": "MVSA-M",
}


def integer(x):
    return f"{int(x):,}"


def fmt(x, d=2, signed=False):
    value = float(x)
    return f"{value:+.{d}f}" if signed else f"{value:.{d}f}"


def span(r, k, lo=None, hi=None, d=2):
    return f"[{fmt(r[lo or k+'_lo'],d)}, {fmt(r[hi or k+'_hi'],d)}]"


def ci(r, k, lo=None, hi=None, d=2):
    return fmt(r[k], d) + " " + span(r, k, lo, hi, d)


def support():
    out = []
    for task in ("sst", "simt", "sims", "mosi", "mosei"):
        r = one("text/class_counts", dataset=task)
        out.append(
            [
                TEXT[task],
                *[
                    integer(r[k])
                    for k in ("c2_0", "c2_1", "c3_0", "c3_1", "c3_2", "n3")
                ],
            ]
        )
    for key in ("sims2", "meld", "mvsa", "crema"):
        if key == "mvsa":
            c = [one("support/mvsa_counts", cls=i) for i in range(3)]
            counts = [int(x["true"]) for x in c]
            assert all(sum(counts) == int(x["n"]) for x in c)
        else:
            r = one("matched/" + key + "/classification", state="dedicated_ridge")
            counts = [sum(int(r[f"cm{i}{j}"]) for j in range(3)) for i in range(3)]
            assert sum(counts) == int(r["n"])
        out.append(
            [
                DATA.get(key, "MVSA-M"),
                "--",
                "--",
                *map(integer, counts),
                integer(sum(counts)),
            ]
        )
    return out


def agreement(zh):
    paired = []
    fusion = []
    for mode in ("T", "AV"):
        for task, name in TEXT.items():
            if mode == "AV" and task in ("sst", "simt"):
                continue
            for c in (2, 3):
                t = task + str(c)
                label = f"{name}-{c}"
                match = one("support/paired", task=t, mode=mode)
                paired.append(
                    [
                        label + (" AV" if mode == "AV" else ""),
                        integer(match["n"]),
                        fmt(match["external"]),
                        fmt(match["internal"]),
                        fmt(match["f1"], signed=True),
                        span(match, "f1"),
                        fmt(match["acc"], signed=True),
                        span(match, "acc"),
                        fmt(match["agree"]),
                        fmt(match["mae"], 3),
                    ]
                )
                if mode == "T":
                    continue
                raw = [
                    one("support/fusion_raw", task=t, condition=x)
                    for x in ("ET", "EAV", "IT", "IAV")
                ]
                deltas = [
                    one("support/fusion_delta", task=t, contrast=x)
                    for x in ("external", "internal", "D")
                ]
                for field in ("f1", "acc"):
                    is_f1 = field == "f1"
                    e, i, d = [float(r[field]) for r in deltas]
                    assert abs(e - float(raw[1][field]) + float(raw[0][field])) < 1e-8
                    assert abs(i - float(raw[3][field]) + float(raw[2][field])) < 1e-8
                    assert abs(i - e - d) < 1e-8
                    fusion.append(
                        [
                            label if is_f1 else "",
                            "F1" if is_f1 else ("准确率" if zh else "Acc."),
                            *[fmt(x[field]) for x in raw],
                            *[
                                fmt(r[field], signed=True) + " " + span(r, field)
                                for r in deltas
                            ],
                            fmt(match["agree"]) if is_f1 else "",
                        ]
                    )
    return {"rev:match": paired, "rev:differences": fusion}


def addresses():
    out = []
    for t, name in CLASSIC.items():
        units = rows("support/addresses", task=t)
        slots = [int(x[k]) for x in units for k in ("first", "second")]
        assert len(slots) == len(set(slots)) and min(slots) >= 0 and max(slots) < 3072
        pairs = {
            x["axis"]: f"{int(x['first'])+1} / {int(x['second'])+1}" for x in units
        }
        wanted = {"TP", "TN", "VP", "VN"}
        if name != "MVSA-M":
            wanted.update(("AP", "AN"))
        assert set(pairs) == wanted
        out.append([name, *[pairs.get(key, "--") for key in ("TP", "TN", *AXES)]])
    return out


def readout(zh):
    joint = []
    mixtures = []

    def extent(values):
        return f"{median(values):.2f} [{min(values):.2f}, {max(values):.2f}]"

    for model, name, tag in [
        ("sims2_original", "CH-SIMS v2", "v2 WWM"),
        ("meld_original", "MELD", "MELD uncased"),
    ]:
        for mode, desc in [
            ("original", "初始" if zh else "Initial"),
            ("ridge", "重校准" if zh else "Recalibrated"),
        ]:
            for axis in AXES:
                r = one("support/joint_matrix", model=model, variant=mode, restore=axis)
                joint.append(
                    [
                        name if mode == "original" and axis == "AP" else "",
                        desc if axis == "AP" else "",
                        axis,
                        *[fmt(r[m]) for m in AXES],
                        ci(r, "E", "E_l", "E_u"),
                    ]
                )
        same = rows("support/column_accuracy", model=model)
        assert len(same) == 10 and all(int(r["flips"]) == 0 for r in same)
        for key in AXES:
            ch, axis = key
            direct, other = [
                one(
                    "support/column_isolation",
                    model=model,
                    axis=axis,
                    restore=ch,
                    perturb=source,
                )
                for source in (ch, "V" if ch == "A" else "A")
            ]
            mix = rows("support/column_oracle", model=model, channel=ch, axis=axis)
            assert len({r["variant"] for r in mix}) == len(mix) == 10
            mixtures.append(
                [
                    tag if key == "AP" else "",
                    ch + "-" + axis,
                    fmt(direct["remaining"]),
                    fmt(other["error"]),
                    *[
                        extent([float(r[k]) for r in mix])
                        for k in ("remaining", "error")
                    ],
                ]
            )
    return {"st:jointReadout": joint, "st:mixture": mixtures}


def extra_cues(zh):
    out = []
    cats = (
        ["全部非中性", "相同", "文本中性", "相反"]
        if zh
        else ["All signed", "Same", "Text neutral", "Opposite"]
    )
    for t, name in [
        ("sims23_standard_test", "CH-SIMS v2"),
        ("sims23_new5_test", "v2 新来源" if zh else "v2 new sources"),
        ("mvsam3_standard_test", "MVSA-M"),
    ]:
        for cue in ("V" if name == "MVSA-M" else "AV"):
            for scope, title in zip(
                ("nonneutral", "same_text", "neutral_text", "opposite_text"), cats
            ):
                filters = {"task": t, "cue": cue, "scope": scope}
                w, e = [one("support/human", system=x, **filters) for x in ("I", "E")]
                rand = rows("support/cue_randomization", **filters)
                assert len(rand) <= 1
                first = scope == "nonneutral"
                out.append(
                    [
                        name if first else "",
                        cue if first else "",
                        title,
                        integer(w["pos"]) + " / " + integer(w["neg"]),
                        integer(w["ng"]),
                        ci(w, "mean", "lo", "hi", 1),
                        fmt(w["balanced"], 1) if w["balanced"] else "--",
                        fmt(e["mean"], 1),
                        fmt(rand[0]["mean"], 1) if rand else "--",
                    ]
                )
    return out


def matched(zh):
    whole = []
    policy = []
    native = []
    for ds in DOMAINS:
        root = f"matched/{ds}/"
        for axis in AXES:
            pair = one(root + "search", layout="dedicated_ridge", action=axis)
            gap = one(root + "best_gap", calibration="ridge", action=axis)
            r = one(root + "responses", state="whole_ridge", action=axis)
            mix = [
                one(root + "mixed", directions=kind, action=axis)
                for kind in ("adj", "own")
            ]
            whole.append(
                [
                    DATA[ds] if axis == "AP" else "",
                    axis,
                    fmt(r["E"]),
                    fmt(gap["compact"]),
                    fmt(pair["best"]),
                    fmt(pair["second"]),
                    *[fmt(q["median"]) for q in mix],
                    ci(gap, "delta"),
                ]
            )
        for shock in ("sd4", "swap"):
            comp = [
                one(
                    root + "repair_pairs",
                    scope="all",
                    damage=shock,
                    policy=x,
                    right="dedicated_ridge",
                    op2="removeV",
                )
                for x in ("known", "alert")
            ]
            policy.append(
                [
                    DATA[ds] if shock == "sd4" else "",
                    "4σ" if shock == "sd4" else ("替换" if zh else "Swap"),
                    *[ci(x, m) for x in comp for m in ("d_acc", "d_f1")],
                ]
            )
        names = {"": "RoBERTa-wwm-ext" if ds == "sims2" else "BERT"}
        if ds != "sims2":
            names.update({"_distil": "DistilBERT", "_electra": "ELECTRA"})
        if ds == "crema":
            names["_transfer"] = "MELD 补丁" if zh else "MELD patch"
        for suffix, model in names.items():
            r = rows(f"matched/{ds}{suffix}/native_test")
            assert len(r) == 21 and len({x["n"] for x in r}) == 1
            assert sum(x["state"] == "dedicated_ridge" for x in r) == 6
            native.append(
                [
                    DATA[ds] if not suffix else "",
                    model,
                    integer(r[0]["n"]),
                    integer(sum(int(x["n"]) for x in r)),
                    integer(sum(int(x["changed"]) for x in r)),
                    fmt(max(float(x["max_abs"]) for x in r) * 1e6, 3),
                ]
            )
    return {"st:addWhole": whole, "st:addPolicyGap": policy, "st:addNative": native}


def signs():
    out = []
    for ds, scope in [("sims2", "opposite_text"), ("crema", "nonneutral")]:
        for cue in "VA":

            def measure(source, effect, ds=ds, cue=cue, scope=scope):
                return one(
                    f"matched/{ds}/{source}", cue=cue, scope=scope, effect=effect
                )

            h, p = [
                measure(source, "direct_ridge") for source in ("human", "permutation")
            ]
            a, b = [
                measure(source, "shap_initial") for source in ("human", "permutation")
            ]
            e = measure("human", "external")
            out.append(
                [
                    DATA[ds] if cue == "V" else "",
                    cue + "P",
                    integer(h["correct"]) + "/" + integer(h["n"]),
                    integer(h["ng"]),
                    ci(h, "obs"),
                    fmt(p["perm_mean"]),
                    fmt(p["p"], 3),
                    fmt(a["obs"]),
                    fmt(b["perm_mean"]),
                    fmt(e["obs"]),
                    ci(h, "gap_ext"),
                ]
            )
    return out


def locked(zh):
    names = (
        [
            "融合减文本，宏平均 F1",
            "融合减文本，准确率",
            "共享整对减分立恢复，VP 误差",
            "初始减校准，VP 误差",
            "VP 符号一致率减重新配对",
        ]
        if zh
        else [
            "Fused minus text, macro-F1",
            "Fused minus text, accuracy",
            "Shared pair minus dedicated, VP error",
            "Initial minus calibrated, VP error",
            "VP sign agreement minus reassignment",
        ]
    )
    out = []
    for name, k in zip(names, ("f1", "acc", "pair_VP", "calibration_VP", "sign_VP")):
        r = one("matched/crema/primary", contrast=k)
        out.append(
            [
                name,
                integer(r["n"]),
                integer(r["actors"]),
                fmt(r["estimate"]),
                span(r, "estimate"),
                span(r, "", "lo99", "hi99"),
            ]
        )
    return out


def collect(lang):
    zh = lang == "zh"
    both = {
        **agreement(zh),
        **readout(zh),
        **matched(zh),
        "st:addressBook": addresses(),
        "st:extraCues": extra_cues(zh),
        "st:addSigns": signs(),
        "st:addLocked": locked(zh),
    }
    out = {"selected/short:support": support()}
    for doc in ("selected", "full"):
        for key, v in both.items():
            out[doc + "/" + key] = v
    return out
