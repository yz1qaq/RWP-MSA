"""Rebuild numeric rows for the mapped tables from public aggregates."""

import csv
import json
from pathlib import Path

from . import control_rows, decoder_rows, layout_rows, support
from .claims import REF, one, rows

LABEL = {
    "sst": "SST",
    "mosi": "MOSI",
    "simt": "SIMS-T",
    "sims": "SIMS-M",
    "mosei": "MOSEI",
}


def label(task):
    return LABEL[task[:-1]] + "-" + task[-1]


def pct(value, sign=False):
    return f"{float(value):+.2f}" if sign else f"{float(value):.2f}"


def number(value):
    return f"{int(value):,}"


def early():
    counts = json.loads((REF / "text/splits.json").read_text())
    splits = []
    for key in LABEL:
        r = one("text/class_counts", dataset=key)
        assert int(r["n3"]) == counts[key]["test"]
        for n in [2, 3]:
            assert sum(int(r[f"c{n}_{j}"]) for j in range(n)) == int(r["n" + str(n)])
        splits.append(
            [
                LABEL[key],
                *[number(counts[key][k]) for k in ["train", "valid"]],
                *[number(r[k]) for k in ["n2", "n3", "c3_1"]],
            ]
        )
    writing = []
    for r in rows("text/main"):
        t = r["task"]
        match = one("text/teacher_agreement", task=t, inputs="T")

        def pair(key):
            return " / ".join(pct(r[key + "_" + m]) for m in ("F1", "ACC"))

        writing.append(
            [
                label(t),
                pair("ord0"),
                pair("external_R"),
                pair("R"),
                pct(match["agreement_pct"]),
                pair("lora"),
                pair("ft"),
            ]
        )
    fusion = []
    for r in rows("text/primary") + rows("text/extension_pairs", comparison="TAV-T"):

        def display(k):
            return pct(r[k + "before"]) + r" $\to$ " + pct(r[k + "after"])

        def delta(d, l, h):
            return pct(r[d], True) + " [" + pct(r[l]) + ", " + pct(r[h]) + "]"

        fusion.append(
            [
                label(r["dataset"]),
                number(r["n"]),
                display(""),
                delta("delta_pp", "lower_pp", "upper_pp"),
                display("acc_"),
                delta("acc_delta_pp", "acc_lo", "acc_hi"),
                r["wrong_to_right"] + " / " + r["right_to_wrong"],
                f"{float(r['p_joint_holm']):.4f}",
            ]
        )
    return {"main/tab:data": splits, "main/tab:writing": writing, "main/tab:av": fusion}


def collect(lang="en"):
    idx = json.loads((REF.parent / "protocol/table_ids.json").read_text())
    result = early()
    result.update(support.collect(lang))
    layout = layout_rows.Tables(lang)
    layout.main()
    layout.supplement()
    for tag in idx:
        doc, key = tag.split("/")
        if key.startswith("r4:"):
            data = layout.audit[key.split(":")[1]]
            if key == "r4:folds":
                data = [r[:4] + r[-1:] for r in data]
            if key == "r4:matched":
                data = data[:3]
            result[tag] = data
    for doc, key, data, _ in control_rows.allrows(lang):
        tag = (
            {"main": "main", "supplement": "full", "supplement-selected": "selected"}[
                doc
            ]
            + "/"
            + key
        )
        if key == "r4:folds":
            if lang == "zh":
                result[tag] = [a + b[1:] for a, b in zip(result[tag], data)]
            else:
                result[tag] += data
        else:
            result[tag] = data
    result["full/r6:background"] = result["selected/r6:background"] = (
        decoder_rows.primary()
    )
    result["full/r6:effects"] = decoder_rows.controls()
    assert set(idx) == set(result), set(idx) ^ set(result)
    out = {tag.split("/")[0] + "/" + idx[tag]: v for tag, v in result.items()}
    assert len(out) == len(idx) and all(out.values())
    return out


def write_rows(out, lang="en"):
    result = collect(lang)
    for tag, records in result.items():
        file = Path(out) / (tag + ".csv")
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(records)
    return len(result)
