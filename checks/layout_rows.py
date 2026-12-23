"""Generate the bilingual numeric tables. Use Python 3.9 or higher with only the standard library."""

import csv, itertools
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
D = BASE / "reference" / "withdrawal"
AX = ["AP", "AN", "VP", "VN"]
primary = ["sims2", "meld", "crema"]
others = [
    "meld_distil",
    "crema_distil",
    "meld_electra",
    "crema_electra",
    "crema_transfer",
]
contexts = primary + others
studies = ["sims2_group5", "sims2_new5", "meld_group5"]
corpus = {"sims2": "v2", "meld": "MELD", "crema": "CREMA-D"}
cache = {}


def select(path, **terms):
    if path not in cache:
        with (
            (D.parent / "matched" if path.startswith("r3_reference/") else D)
            / (path.removeprefix("r3_reference/") + ".csv")
        ).open(encoding="utf-8-sig") as f:
            cache[path] = list(csv.DictReader(f))
    return [x for x in cache[path] if all((x[k] == str(v) for k, v in terms.items()))]


def cell(path, **kwargs):
    values = select(path, **kwargs)
    assert len(values) == 1, (path, kwargs, len(values))
    return values[0]


def r3(d, name, **terms):
    return cell("r3_reference/" + d + "/" + name, **terms)


def norm(x, k=2):
    return ("%." + str(k) + "f") % float(x)


def num(x):
    return f"{int(x):,}"


def interval(r, col, k=2, value=True):
    return (
        (norm(r[col], k) + "\\," if value else "")
        + "["
        + norm(r[col + "_lo"], k)
        + ","
        + norm(r[col + "_hi"], k)
        + "]"
    )


def ratio(r, a, b):
    return num(r[a]) + "/" + num(r[b])


def scores(r, p=""):
    return norm(r[p + "f1"]) + "/" + norm(r[p + "acc"])


def decode(lang, t):
    return t.split("||")[-1 if lang == "zh" else 0]


class Tables:

    def __init__(self, lang):
        self.lang = lang
        self.contents = {}
        self.audit = {}

    def w(self, en, zh):
        return zh if self.lang == "zh" else en

    def table(self, key, rows):
        self.audit[key] = [list(map(str, a)) for a in rows if type(a) != str]

    def main(self):
        w = self.w
        mis = []
        ns = []
        for i, d in enumerate(contexts):
            rec = cell(d + "/decisions", state="dedicated_ridge", action="VP")
            ds = corpus[d.split("_")[0]]
            model = (
                "WWM"
                if i == 0
                else (
                    "BERT"
                    if i < 3
                    else (
                        "DistilBERT"
                        if "distil" in d
                        else (
                            "ELECTRA"
                            if "electra" in d
                            else w("MELD patch", "MELD 补丁")
                        )
                    )
                )
            )
            c = r3(d, "classification", state="dedicated_ridge")
            if i in (3, 5, 7):
                mis.append("\\midrule")
            mis.append(
                [
                    ds,
                    model,
                    num(rec["n"]),
                    num(rec["n_movable"]),
                    scores(c, "text_"),
                    scores(c),
                    norm(rec["E"]),
                    num(rec["before"]),
                    num(rec["resolved"]),
                    ratio(rec, "new", "same_before_n"),
                    norm(rec["post_pct"]),
                    interval(rec, "ideal_pct"),
                ]
            )
        self.table("matched", mis)
        for d, title in zip(
            studies, [w("v2 all", "v2 全部"), w("v2 new", "v2 新增"), "MELD"]
        ):
            r = cell(d + "/cv_summary", model="dedicated")
            ns.append(
                [
                    title,
                    ratio(r, "n", "movable"),
                    scores(r, "text_"),
                    scores(r),
                    norm(r["max_E"]),
                    norm(r["mismatch"]),
                ]
            )
        self.table("folds", ns)
        vs = []
        for i, d in enumerate(primary):
            x = [
                cell(d + "/budget", layout=l, action="VP", limit=k)
                for l, k in [
                    ("compact_ridge", 4),
                    ("mixed_median", 4),
                    ("dedicated_ridge", 1),
                    ("dedicated_ridge", 2),
                    ("dedicated_ridge", 4),
                ]
            ]
            assert x[-1]["unit_ids"] == x[-2]["unit_ids"]
            a, b, c, f, g = x
            probes = []
            for setting in ["initial", "ridge"]:
                p = r3(
                    d,
                    "mechanism_prediction",
                    action="VP",
                    method="local",
                    calibration=setting,
                )
                probes.append(norm(p["pred_E"]) + "/" + norm(p["true_E"]))
            vs.append(
                [
                    corpus[d],
                    *probes,
                    norm(a["E"]),
                    norm(b["E"]),
                    norm(c["E"]),
                    norm(g["E"]),
                ]
            )
        self.table("budgets", vs)
        ex = []
        for rank in [1, 2, 3]:
            row = cell(
                "sims2/selected_sets", layout="dedicated_ridge", action="VP", rank=rank
            )
            assert row["candidate"] == ["60", "337", "605"][rank - 1]
            ex.append(
                [
                    "v2" if rank == 1 else "",
                    ["VP", "VP + TP", "VP + TN"][rank - 1],
                    norm(row["E"], 3),
                    num(row["disagreements"]),
                    norm(row["decision"]),
                    num(row["wins_all"]),
                ]
            )
        ex.append("\\midrule")
        for i, (state, method) in enumerate(
            zip(
                ["no_bias_ridge", "compact_ridge", "dedicated_ridge"],
                [w("Slope", "仅删斜率"), w("Term", "完整删项"), w("Pair", "整对恢复")],
            )
        ):
            p = cell("crema/decisions", state=state, action="VP")
            ex.append(
                [
                    "CREMA-D" if not i else "",
                    method,
                    norm(p["E"], 3),
                    num(p["ideal_errors"]),
                    norm(p["ideal_pct"]),
                    "--",
                ]
            )
        self.table("traps", ex)
        cues = []
        for i, (k, lab) in enumerate(
            zip(
                ["sims2"] + studies[0:2],
                [
                    w("Standard", "标准"),
                    w("All videos", "全部视频"),
                    w("New videos", "新增视频"),
                ],
            )
        ):
            if i:
                cues.append("\\midrule")
            for cue in "VA":
                if i == 0:
                    p = r3(
                        "sims2",
                        "permutation",
                        scope="opposite_text",
                        effect="direct_ridge",
                        cue=cue,
                    )
                    b = r3(
                        "sims2",
                        "human",
                        scope="opposite_text",
                        effect="direct_ridge",
                        cue=cue,
                    )
                    got = p["observed"]
                    ref = p["perm_mean"]
                else:
                    b = p = cell(
                        k + "/cv_cues",
                        fold="all",
                        cue=cue,
                        scope="opposite",
                        effect="direct",
                    )
                    got = p["obs"]
                    ref = p["perm"]
                cues.append(
                    [
                        lab if cue == "V" else "",
                        cue + "P",
                        ratio(b, "correct", "n"),
                        norm(got),
                        norm(ref),
                        norm(p["p"], 3),
                    ]
                )
        self.table("cuesmain", cues)
        return self

    def supplement(self):
        w = self.w
        short_names = [
            "v2",
            "MELD",
            "CREMA-D",
            "M-D",
            "C-D",
            "M-E",
            "C-E",
            w("Transfer", "直接迁移"),
        ]
        metrics = []
        for d, label in zip(contexts, short_names):
            r = [cell(d + "/decisions", state="dedicated_ridge", action=u) for u in AX]
            m = cell(d + "/actions_pooled", state="dedicated_ridge", stratum="all")
            q = cell(d + "/actions_pooled", state="dedicated_ridge", stratum="q1")
            metrics.append(
                [
                    label,
                    num(r[0]["n"]),
                    *[interval(z, "ideal_pct") for z in r],
                    ratio(m, "errors", "n"),
                    num(q["errors"]),
                ]
            )
        self.table("byaxis", metrics)
        errs = []
        for d, title in zip(primary, short_names):
            for i, u in enumerate(AX):
                r = cell(d + "/decisions", state="dedicated_ridge", action=u)
                errs.append(
                    [
                        title if not i else "",
                        u,
                        *[
                            norm(1000 * float(r[k]), 2)
                            for k in ["mae_P", "mae_N", "centered_mae"]
                        ],
                        num(r["certified"]),
                    ]
                )
            if d != "crema":
                errs.append("\\midrule")
        self.table("deviation", errs)
        items = []
        for d, title in zip(primary, short_names):
            for j, (label, s) in enumerate(
                zip(
                    [
                        w("Weights", "仅权重"),
                        w("Term", "删项"),
                        w("Branch", "分支"),
                        w("Pair", "整对"),
                    ],
                    [
                        "no_bias_ridge",
                        "compact_ridge",
                        "parallel_ridge",
                        "dedicated_ridge",
                    ],
                )
            ):
                p = cell(d + "/decisions", state=s, action="VP")
                items.append(
                    [
                        title if j == 0 else "",
                        label,
                        norm(p["E"]),
                        num(p["ideal_errors"]),
                        interval(p, "ideal_pct"),
                    ]
                )
            if d != primary[-1]:
                items.append("\\midrule")
        self.table("bias", items)
        margin = []
        for d in primary:
            for j, u in enumerate(AX):
                x = [
                    cell(
                        d + "/margins",
                        state="dedicated_ridge",
                        action=u,
                        stratum="gap" + str(i),
                    )
                    for i in range(4)
                ]

                def report(r):
                    if not int(r["n"]):
                        return "--"
                    return (
                        ratio(r, "errors", "n")
                        + "\\, ["
                        + norm(r["mismatch_lo"], 2)
                        + ","
                        + norm(r["mismatch_hi"], 2)
                        + "]"
                    )

                margin.append([corpus[d] if j == 0 else "", u] + [report(a) for a in x])
            if d != "crema":
                margin.append("\\midrule")
        self.table("margin", margin)
        percent = []
        fold = []
        labels = []
        for d, title in zip(contexts, short_names):
            for j, p in enumerate(["q1", "q2_4"]):
                r = cell(d + "/actions_pooled", state="dedicated_ridge", stratum=p)
                percent.append(
                    [
                        title if j == 0 else "",
                        "Q1" if j == 0 else "Q2--4",
                        num(r["errors"]),
                        num(r["n"]),
                        interval(r, "mismatch"),
                    ]
                )
        self.table("quart", percent)
        sc = []
        for key, sname in zip(studies, ["v2", w("v2 new", "v2 新增"), "MELD"]):
            for j, group in enumerate(
                ["external", "compact", "selected_compact", "dedicated", "mixed_median"]
            ):
                r = cell(key + "/cv_summary", model=group)
                method = w(
                    ["External", "Compact term", "Compact pair", "Dedicated", "Mixed"][
                        j
                    ],
                    ["外部", "紧凑删项", "紧凑整对", "分立", "混合"][j],
                )
                sc.append(
                    [sname if j == 0 else "", method, scores(r, "text_"), scores(r)]
                    + [norm(r[a + "_E"]) for a in AX]
                    + [interval(r, "VP_mismatch"), norm(r["mismatch"])]
                )
            if key != studies[-1]:
                sc.append("\\midrule")
            for j in range(5):
                v = cell(key + "/cv_folds", fold=j, model="dedicated")
                u = cell(key + "/cv_splits", fold=j)
                fold.append(
                    [
                        sname if j == 0 else "",
                        j + 1,
                        ratio(u, "ngtrain", "ngtest"),
                        num(u["selected_from"]),
                        ratio(v, "n", "movable"),
                        scores(v, "text_"),
                        scores(v),
                        norm(v["max_E"]),
                        norm(v["mismatch"]),
                    ]
                )
            if key != studies[-1]:
                fold.append("\\midrule")
            r = cell(key + "/cv_summary", model="dedicated")
            labels.append([sname, interval(r, "gain_f1"), interval(r, "gain_acc")])
        self.table("cvclass", sc)
        self.table("cvfold", fold)
        self.table("cvgain", labels)
        direct = []
        for d, title in zip(studies[:2], ["v2", w("New", "新增")]):
            for j, (mod, effect) in enumerate(
                itertools.product("AV", ["direct", "shap"])
            ):
                r = cell(
                    d + "/cv_cues", cue=mod, fold="all", scope="opposite", effect=effect
                )
                direct.append(
                    [
                        title if j == 0 else "",
                        mod,
                        w("Pair", "单对") if effect == "direct" else w("All", "整模态"),
                        ratio(r, "correct", "n"),
                        norm(r["perm"]),
                        norm(r["p"], 3),
                    ]
                )
            if d == studies[0]:
                direct.append("\\midrule")
        self.table("cues", direct)
        cueci = []
        for key, title in zip(studies[:2], ["v2", w("New", "新增")]):
            for j, (m, h) in enumerate(
                itertools.product("AV", ["nonneutral", "opposite"])
            ):
                r = cell(key + "/cv_cues", cue=m, fold="all", scope=h, effect="direct")
                cueci.append(
                    [
                        title if j == 0 else "",
                        m,
                        w("All", "全部") if h == "nonneutral" else w("Opp.", "冲突"),
                        interval(r, "obs", 1),
                        interval(r, "gain", 1),
                    ]
                )
            if key == studies[0]:
                cueci.append("\\midrule")
        self.table("cueci", cueci)
        budget = []
        decision = []
        deltas = []
        gate = []
        alert = []
        alert2 = []
        for d in primary:
            for j, u in enumerate(AX):
                r = [
                    cell(d + "/budget", layout=layout, action=u, limit=4)
                    for layout in ["compact_ridge", "mixed_median", "dedicated_ridge"]
                ]
                row = [corpus[d] if j == 0 else "", u]
                budget.append(
                    row
                    + [interval(a, "E") for a in r]
                    + [norm(100 * float(r[-1]["selection_rate"]))]
                )
                decision.append(row + [interval(a, "decision") for a in r])
                g = [
                    cell(
                        d + "/budget_changes",
                        limit="4",
                        action=u,
                        left=layout,
                        right="dedicated_ridge",
                    )
                    for layout in ["compact_ridge", "mixed_median"]
                ]
                deltas.append(row + [interval(a, "E") for a in g])
                g = [
                    cell(d + "/gate", action=u, restored="sign_average", subtract_pct=p)
                    for p in [0, 50, 100]
                ]
                both = cell(d + "/gate", action=u, restored="both", subtract_pct=0)
                contrast = cell(
                    d + "/gate_differences",
                    action=u,
                    comparison="uncorrected_minus_corrected",
                )
                gate.append(
                    row
                    + [
                        norm(k["target"]) + "/" + norm(k["decision"])
                        for k in g + [both]
                    ]
                    + [interval(contrast, "decision")]
                )
            for j, cond in enumerate(("clean", "sd1", "sd2", "sd4", "swap")):
                v = cell(d + "/visible_flags", condition=cond, trigger="norm")
                a = [
                    cell(
                        d + "/visible_actions",
                        trigger="norm",
                        layout=l,
                        method=op,
                        condition=cond,
                    )
                    for l, op in [
                        ("dedicated_ridge", "VP"),
                        ("dedicated_ridge", "removeV"),
                        ("compact_ridge", "VP"),
                        ("external", "VP"),
                    ]
                ]
                task = corpus[d] if j == 0 else ""
                scenario = [
                    w("Clean", "原始"),
                    "$1\\sigma$",
                    "$2\\sigma$",
                    "$4\\sigma$",
                    w("Swap", "替换"),
                ][j]
                alert.append(
                    [
                        task,
                        scenario,
                        v["positive"],
                        v["hits"],
                        v["fp"],
                        norm(v["fpr"]),
                        *[x["fix"] + "/" + x["new_errors"] for x in a],
                        interval(a[0], "change"),
                    ]
                )
                a0 = cell(
                    d + "/visible_actions",
                    trigger="alert",
                    layout="dedicated_ridge",
                    method="VP",
                    condition=cond,
                )
                alert2.append(
                    [
                        task,
                        scenario,
                        a0["alerts"],
                        a0["net"],
                        a[0]["alerts"],
                        a[0]["net"],
                    ]
                )
            if d != primary[-1]:
                for tbl in [budget, decision, deltas, gate, alert, alert2]:
                    tbl.append("\\midrule")
        self.table("cap4", budget)
        self.table("gap4", decision)
        self.table("deltas", deltas)
        self.table("singles", gate)
        self.table("flags", alert)
        self.table("detectors", alert2)
        rankings = []
        stored = []
        for d in primary:
            for j, u in enumerate(AX):
                a, b = [
                    cell(d + "/protected", layout=h, action=u)
                    for h in ["dedicated_ridge", "mixed_median"]
                ]
                assert a["selection_rate"] == "1.0"
                stored.append(
                    [
                        corpus[d] if j == 0 else "",
                        u,
                        interval(a, "E"),
                        interval(b, "E"),
                        interval(a, "decision"),
                        interval(b, "decision"),
                    ]
                )
            for j in range(1, 4):
                r = cell(
                    d + "/selected_sets", layout="dedicated_ridge", action="VP", rank=j
                )
                assert r["candidate"] in ("60", "337", "605")
                tag = {"60": "VP", "337": "VP+TP", "605": "VP+TN"}[r["candidate"]]
                rankings.append(
                    [
                        corpus[d] if j == 1 else "",
                        tag,
                        norm(r["E"], 3),
                        num(r["disagreements"]),
                        num(r["wins_all"]),
                    ]
                )
            if d != primary[-1]:
                rankings.append("\\midrule")
                stored.append("\\midrule")
        self.table("protection", stored)
        self.table("rankings", rankings)
        return self
