"""Create and check the inserted table rows in both languages. No third-party packages."""

import csv
import math
from pathlib import Path

lab = Path(__file__).resolve().parents[1]
programs = ("standard", "mosei", "meld")
titles = ("v2", "MOSEI", "MELD")
arms = (
    "original12",
    "orthogonal12",
    "silent14",
    "constant14",
    "subtract14",
    "reverse14",
)
folders = {"en": "English", "zh": "中文"}


def read(name):
    with (lab / "reference" / "decoder" / (name + ".csv")).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def pick(rows, **kw):
    (r,) = [x for x in rows if all(x[k] == str(v) for k, v in kw.items())]
    return r


def fmt(r, k, digits=2):
    return f"{float(r[k]):.{digits}f}"


def primary():
    data = read("background")
    out = []
    for program, title in zip(programs, titles):
        for units in (12, 14):
            bf, up = [
                pick(data, program=program, units=units, setting=path, subset="primary")
                for path in ("bf16", "fp32last")
            ]

            def diff(a):
                return "$%+.4f$" % float(a["delta_nll"])

            ci = (
                fmt(bf, "agreement")
                + r"\,["
                + fmt(bf, "agreement_lo")
                + ","
                + fmt(bf, "agreement_hi")
                + "]"
            )
            out.append(
                [
                    title if units == 12 else "",
                    str(units),
                    ci,
                    fmt(bf, "common_max_pct"),
                    diff(bf),
                    fmt(bf, "ppl_edit"),
                    fmt(up, "agreement"),
                    diff(up),
                    fmt(up, "ppl_edit"),
                ]
            )
    return out


def controls():
    c = read("controls")
    d = read("contrasts")
    out = []
    for tag, title in zip(programs, titles):
        q = pick(d, program=tag, left="silent14", right="subtract14")
        delta = r"$%+.2f\,[%+.2f,%+.2f]$" % tuple(
            float(q[k])
            for k in ("agreement_delta", "agreement_delta_lo", "agreement_delta_hi")
        )
        out.append(
            [title]
            + [fmt(pick(c, program=tag, arm=arm), "agreement") for arm in arms]
            + [delta]
        )
    return out


expected_inputs = (1034, 4659, 2608)


def same(a, b):
    assert math.isfinite(float(a)) and math.isclose(
        float(a), float(b), rel_tol=1e-10, abs_tol=1e-9
    ), (a, b)


def scores():
    t = read("background")
    d = read("paired")
    a = read("controls")
    e = read("contrasts")
    assert [
        len(k) for k in [t, d, a, e, read("task"), read("heads"), read("prompt")]
    ] == [28, 12, 18, 21, 6, 15, 5]
    for row in t + a:
        n = int(row["positions"])
        zh = row["lang"] == "zh"
        drop = zh and row.get("subset") == "dedup"
        assert n == (9990 if drop else 10032 if zh else 62233)
        assert int(row["documents"]) == (638 if drop else 640)
        assert int(row["match"]) + int(row["changed"]) == n
        assert 0 <= int(row["match"]) <= int(row["common_max"]) <= n
        assert int(row["gold_base"]) + int(row["gained"]) - int(row["lost"]) == int(
            row["gold_edit"]
        )
        same(row["agreement"], 100 * int(row["match"]) / n)
        same(row["common_max_pct"], 100 * int(row["common_max"]) / n)
        for k in ("agreement", "delta_nll"):
            assert float(row[k + "_lo"]) <= float(row[k]) <= float(row[k + "_hi"])
        same(row["delta_nll"], float(row["nll_edit"]) - float(row["nll_base"]))
        for k in ("base", "edit"):
            same(row["ppl_" + k], math.exp(float(row["nll_" + k])))
        same(row["ppl_ratio"], math.exp(float(row["delta_nll"])))
        if row.get("setting") in ("bf16", "fp32last"):
            assert (
                int(row["rollback_logit_diffs"]) == float(row["rollback_max_abs"]) == 0
            )
    for link in d:
        both = [
            pick(
                t,
                program=link["program"],
                setting=link["setting"],
                units=u,
                subset=link["subset"],
            )
            for u in (12, 14)
        ]
        for k in ["agreement", "delta_nll"]:
            same(link[k + "_14_minus_12"], float(both[1][k]) - float(both[0][k]))
        same(both[0]["nll_base"], both[1]["nll_base"])
    for pair in e:
        parts = [
            pick(a, program=pair["program"], arm=pair[k]) for k in ("left", "right")
        ]
        same(
            pair["agreement_delta"],
            float(parts[1]["agreement"]) - float(parts[0]["agreement"]),
        )
        same(
            pair["nll_delta"],
            float(parts[1]["delta_nll"]) - float(parts[0]["delta_nll"]),
        )
        assert sum(int(pair[k]) for k in ["lost", "gained", "other"]) == int(
            pair["changed"]
        )
        same(
            pair["agreement_delta"],
            100 * (int(pair["gained"]) - int(pair["lost"])) / int(pair["positions"]),
        )
        same(pair["changed_pct"], 100 * int(pair["changed"]) / int(pair["positions"]))
    for program, cnt in zip(programs, expected_inputs):
        for units, arm in [(12, "original12"), (14, "subtract14")]:
            q = pick(t, program=program, units=units, setting="bf16", subset="primary")
            r = pick(a, program=program, arm=arm)
            for k in [
                "match",
                "common_max",
                "gold_edit",
                "nll_edit",
                "nll_base",
                "KL_base_edit",
                "agreement_lo",
                "agreement_hi",
            ]:
                same(q[k], r[k])
            doc = pick(read("task"), dataset=program, units=units)
            assert int(doc["n"]) == cnt and int(doc["logits"]) == 3 * cnt
            assert all(
                int(doc[x]) == 0
                for x in (
                    "restored_differences",
                    "bf16_fixed_differences",
                    "fp32last_fixed_differences",
                )
            )
    print("105 R6 rows verified. On-task rollback: 24,903 label scores at each width.")
