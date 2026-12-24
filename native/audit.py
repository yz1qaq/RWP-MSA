"""Audit the new measurements without a model. A private replay is compared to the original profile, not the second run."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import records

HOME = Path(__file__).resolve().parent
REFERENCE = HOME / "reference"


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9), (a, b)


def average(v):
    # Use the same summation algorithm across Python versions.
    return math.fsum(v) / len(v)


def confusion(c, n):
    assert len(c) == 3 and all(len(v) == 3 for v in c)
    assert all(type(x) is int and x >= 0 for v in c for x in v)
    assert sum(map(sum, c)) == n
    den = [sum(c[i]) + sum(v[i] for v in c) for i in range(3)]
    return [
        average([200 * c[i][i] / max(1, den[i]) for i in range(3)]),
        100 * sum(c[i][i] for i in range(3)) / n,
    ]


def check_controlled(d):
    x = d["illustration"]
    assert x["direct"] == x["analytic"] and x["direct"]["n"] == 647
    assert all(v["gaps"] == 0 for v in x["checks"].values())
    totals = [0] * 3
    for c in records.CORPORA:
        report = d["span_test_" + c]
        for v in report.values():
            r = v["reconstruction"]
            assert r["ideal_checks"] == 4 * r["n"] and r["native_changes"] == 0
            assert r["ideal_misses"] == sum(a["disagreements"] for a in v["axes"])
            close(r["eplus"], max(a["guard"] for a in v["axes"]))
        for j, key in enumerate(("n", "ideal_checks", "ideal_misses")):
            totals[j] += report["full"]["reconstruction"][key]
    assert totals[:2] == [10754, 43016]
    for v in d["span"].values():
        for m in v.values():
            close(m["gain"] ** 2, m["bias"] ** 2 + m["spread"] ** 2)
    for f in d["fold_bridge"].values():
        for method in ("analytic", "fd"):
            for j in range(2):
                close(
                    f["full"][method][j] - f["text"][method][j], f[method + "_gain"][j]
                )
    for cohort in ("sims2", "sims2_group5"):
        cv = cohort.endswith("5")
        x = d["sequence-" + cohort]
        assert x["n"] == (4403 if cv else 1034)
        i = 0
        for inputs in ("t", "tav"):
            for seed in records.SEEDS:
                name = inputs + "-" + str(seed)
                folds = [f"cv{j}-" for j in range(5)] if cv else [""]
                cm = [[0] * 3 for _ in range(3)]
                for prefix in folds:
                    v = d["temporal"][prefix + name]
                    assert v["epochs"] == (15 if cv else 25)
                    if not cv:
                        assert 1 <= v["best_epoch"] <= v["epochs"]
                    test = v["test"]
                    for a, b in zip(
                        confusion(test["confusion"], v["n"]),
                        (test["macro"], test["accuracy"]),
                    ):
                        close(a, b)
                    for j, row in enumerate(test["confusion"]):
                        for k, count in enumerate(row):
                            cm[j][k] += count
                for a, b in zip(confusion(cm, x["n"]), x["rows"][i]):
                    close(a, b)
                i += 1
        for k, rows in (
            ("seqText", [0, 1, 2]),
            ("seqFull", [3, 4, 5]),
            ("program", [6]),
            ("programText", [7]),
        ):
            for j in range(2):
                close(average([x["rows"][i][j] for i in rows]), x["averages"][k][j])
        for j in range(2):
            close(
                x["averages"]["seqFull"][j] - x["averages"]["program"][j],
                x["changes"]["seq_minus_program"][0][j],
            )
            if cv:
                close(
                    x["changes"]["program_gain"][0][j],
                    d["fold_bridge"]["sims2_group5"]["analytic_gain"][j],
                )
    assert len(d["qprompts"]) == 5 and d["qplain"]["all"]["n"] == 10032
    for x in d["qprompts"].values():
        assert all(a["n"] == 1034 and 0 <= a["above"] <= a["n"] for a in x.values())
    assert d["qgeneration"]["back"]["sequence_changes"] == 0
    for x in d["qgeneration"].values():
        assert x["n"] == 128
        assert (
            x["sequence_changes"]
            == x["first_token_changes"] + x["new_divergence_after_first"]
        )
    return dict(
        controlled_cases=totals[0],
        restorations=totals[1],
        disagreements=totals[2],
        analytic_gain=d["fold_bridge"]["sims2_group5"]["analytic_gain"],
        temporal_minus_program=d["sequence-sims2_group5"]["changes"][
            "seq_minus_program"
        ],
        illustration=d["illustration"]["direct"],
        continuations=d["qgeneration"],
    )


def check_effect(d, key, arms, direct):
    block = d["effect_" + ("direct_" if direct else "suffix_") + key]
    assert (
        block["direct"] is direct
        and block["question"] + "_" + block["reference"] == key
    )
    assert block["n"] == 4088 and block["groups"] == 3497 and block["draws"] == 5000
    assert set(block["rows"]) == set(arms)
    ci = block["intervals"]
    for arm in arms:
        x = block["rows"][arm]
        if direct:
            r = d["rollback_" + key + "_" + arm]
            assert r["rows"] == 4088 and r["matched_batches"] == 256
            assert r["layer_bytes_equal"] and r["batch_digest_mismatches"] == 0
            assert (
                r["changed_label_logits"]
                == x["differences_vs_capture"]
                == x["top_token_shifts"][-1]
                == 0
            )
            assert r["columns"] == r["p_columns"] + r["n_columns"]
            assert (
                arm.endswith(str(r["columns"]))
                and r["backup_bytes"] == 4096 * 2 * r["columns"]
            )
        for k in ("fit", "rp", "rn"):
            close(x[k], math.sqrt(average([v * v for v in x[k + "_axes"]])))
            close(x[k], ci[arm][k][0])
        close(max(x["rp"], x["rn"]), ci[arm]["worst"][0])
        for name in ("base", "ref", "full", "restoreP", "restoreN"):
            y = x[name]
            assert (
                sum(y["conflict_" + item] for item in ("text", "visual", "other")) == 64
            )
            p = y["proxy"]
            assert p["n"] == 3534
            macro, acc = confusion(p["cm"], p["n"])
            close(p["macro"], macro)
            close(p["acc"], acc)
    for k, (est, lo, hi) in ci["joint_minus_separate"].items():
        assert lo <= hi
        close(est, ci["joint64"][k][0] - ci["distinct64"][k][0])
    return block


def verify_votes(d):
    ci = d["vote_intervals"]
    assert ci["groups"] == 3497 and ci["n"] == 2269 and ci["draws"] == 5000
    for ref in records.REFS:
        for arm in records.PRIMARY:
            z = d["direction"][ref][arm]
            x = d["effect_direct_joint_" + ref]["rows"][arm]
            y = z["fit_reference"]
            assert y["same"] == x["same_direction"]["match"]
            assert y["n"] == x["same_direction"]["n"]
            for mask, n in (("signed", 2269), ("opposite", 64)):
                for name, a in z[mask].items():
                    assert a["n"] == n == a["npos"] + a["nneg"]
                    assert a["matches"] == a["matchpos"] + a["matchneg"]
                    close(a["agreement"], 100 * a["matches"] / n)
                    close(
                        a["balanced"],
                        50 * (a["matchpos"] / a["npos"] + a["matchneg"] / a["nneg"]),
                    )
                    if mask == "signed":
                        k = dict(
                            original_minus_reference="reference",
                            original_minus_full=arm + "/full",
                            restoreP_minus_full=arm + "/restoreP",
                        )[name]
                        close(a["balanced"], ci["balanced"][ref + "/" + k][0])
                    elif name != "restoreP_minus_full":
                        key = (
                            "edited_polarity"
                            if name == "original_minus_full"
                            else "original_to_reference_polarity"
                        )
                        assert (
                            x[key]["match"] == a["matches"]
                            and x[key]["tie"] == a["zeros"]
                        )
    for k, v in ci["balanced"].items():
        if k.startswith("gray_minus_noimage/"):
            name = k.split("/", 1)[1]
            close(
                v[0],
                ci["balanced"]["gray/" + name][0]
                - ci["balanced"]["noimage/" + name][0],
            )
    return ci["balanced"]["gray_minus_noimage/distinct64/restoreP"]


def verify_exchange(d):
    z = d["exchange"]
    assert z["pairs"] == 1748 and z["changed_posts"] == 3496 and z["unchanged"] == 592
    assert z["draws"] == 5000 and z["matched_rollback_batches"] == 256
    for ref in records.REFS:
        a, b = [z["rows"][ref + "_" + k] for k in records.PRIMARY]
        diff = z["paired"][ref + "_joint_minus_separate"]
        for x in (a, b):
            for k in ("remaining", "partialP", "partialN"):
                close(
                    x[k]["score"][0], math.sqrt(average([v * v for v in x[k]["axes"]]))
                )
            close(
                x["worst"][0], max(x[k]["score"][0] for k in ("partialP", "partialN"))
            )
            assert all(
                0 <= m["same"] <= m["n"] <= 3496
                for k in ("P", "N")
                for m in x[k].values()
            )
        close(diff["worst"][0], b["worst"][0] - a["worst"][0])
        close(
            diff["remaining"][0],
            b["remaining"]["score"][0] - a["remaining"]["score"][0],
        )
    return {k: v["remaining"]["score"] for k, v in z["rows"].items()}


def verify_ordering(d):
    result = d["image_order"]
    assert result["pairs"] == 1748 and result["draws"] == 5000
    out = {}
    for task, n in (("polarity", 800), ("opposite", 131), ("neutrality", 669)):
        x = result[task]
        assert x["pairs"] == n and len(x["rates"]) == 13
        for r in x["rates"].values():
            assert 0 <= r["matches"] <= 2 * n - r["ties"] <= 2 * n
            assert min(r["both"], r["neither"]) >= 0
            assert r["both"] + r["neither"] <= n
            assert r["matches"] == n + r["both"] - r["neither"]
            close(r["rate"][0], 50 * r["matches"] / n)
            assert 0 <= r["rate"][1] <= r["rate"][2] <= 100 + 1e-10

        def rate(key):
            return x["rates"][key]["rate"][0]

        for arm in records.PRIMARY:
            keys = [ref + "_" + arm for ref in records.REFS]
            scores = [rate(key + "/restored") for key in keys]
            close(x["gray_minus_noimage"][arm][0], scores[0] - scores[1])
            for key, score in zip(keys, scores):
                close(x["restored_minus_original"][key][0], score - rate("original"))
        out[task] = {
            "pairs": n,
            **{
                k: v["rate"]
                for k, v in x["rates"].items()
                if k == "original" or k.endswith("/restored")
            },
        }
    return out


def check_captions(d):
    z = d["captions"]
    assert (z["n"], z["length"], z["batches"], z["seed"]) == (128, 16, 8, 260913)
    assert z["layer_rollback"] is True
    assert set(z["rows"]) == {"rollback"} | {
        ref + "_" + arm for ref in records.REFS for arm in records.PRIMARY
    }
    for name, row in z["rows"].items():
        assert 0 <= row["first"] <= row["changed"] <= z["n"]
        assert row["first"] + row["later"] == row["changed"]
        assert 0 <= row["mean_tv"] <= 1
        if name == "rollback":
            assert row["changed"] == 0 and row["mean_tv"] == 0
    return z["rows"]


def check_native(d):
    rows = []
    for ref in records.REFS:
        project = d["projection"][ref]
        assert project["rollback"] is True
        assert [r["axis"] for r in project["rows"]] == [0, 1]
        for r in project["rows"]:
            assert r["decisions"] == 4088 and r["batches"] == 256
            assert 0 <= r["new_entries"] <= 4096 * 64
            assert 0 <= r["new_columns"] <= 64
            assert r["error"] >= 0
        close(project["worst"], max(r["error"] for r in project["rows"]))
        fit = d["fit_" + ref]
        assert fit["train_n"] == 13642 and fit["valid_n"] == 1866
        assert set(fit["programs"]) == set(records.GRID)
        for item in fit["programs"].values():
            scores = item["valid_scores"]
            assert len(scores) == 5
            close(scores[str(item["lam"])], min(scores.values()))
        p = d["permissions_" + ref]
        assert all(x["rollback"] for x in p.values())
        assert all(
            p["joint64"]["coefficient_" + str(j)]["retained_coefficient_bytes"] == 1024
            for j in (0, 1)
        )
    for q in records.TASKS:
        arms = records.GRID if q == "joint" else records.PRIMARY
        assert d["suffix_" + q]["n"] == 4088
        for ref in records.REFS:
            key = q + "_" + ref
            a = check_effect(d, key, arms, True)
            check_effect(d, key, arms, False)
            for arm in arms:
                measured = a["rows"][arm]
                for name in ("base", "ref", "full", "restoreP", "restoreN"):
                    assert measured[name]["proxy"]["n"] == 3534
                b = d["bound_" + key][arm]
                close(measured["external"], 100 * b["reference_fixed"])
                assert len(b["real"]) == 2
                for entry in b["real"]:
                    assert 0 <= entry["bound"] <= entry["real_error"] + 1.0e-8
                    assert 0 < entry["min_ratio"] <= 1 <= entry["max_ratio"]
                item = dict(
                    question={"joint": "Q1", "rewrite-joint": "Q2"}[q],
                    reference=ref,
                    program=arm,
                    columns=d["rollback_" + key + "_" + arm]["columns"],
                )
                for k in ("fit", "rp", "rn", "worst"):
                    item[k], item[k + "_lo"], item[k + "_hi"] = a["intervals"][arm][k]
                for i, t in enumerate(("p", "n")):
                    # The mask term alone is not a lower bound after normalization.
                    item["fixed_divisor_term_" + t] = 100 * b["real"][i]["fixed_bound"]
                    item["real_bound_" + t] = 100 * b["real"][i]["bound"]
                    item["real_selected_" + t] = 100 * b["real"][i]["real_error"]
                rows.append(item)
    assert len(rows) == 22
    return dict(
        program_conditions=len(rows),
        fits_and_restorations=[r for r in rows if r["program"] in records.PRIMARY],
        image_vote_balance_difference=verify_votes(d),
        remaining_after_exchange=verify_exchange(d),
        image_order=verify_ordering(d),
        caption_check=check_captions(d),
        projection_without_coefficients=d["projection"],
    ), rows


def differences(expected, result, path=""):
    """Compare all exported fields. Report even small numeric drift beyond 1e-8."""
    if isinstance(expected, dict) and isinstance(result, dict):
        for k in sorted(set(expected) | set(result)):
            if k in expected and k in result:
                yield from differences(expected[k], result[k], path + "/" + k)
            else:
                yield dict(
                    key=path + "/" + k, kind=("missing" if k in expected else "extra")
                )
    elif isinstance(expected, list) and isinstance(result, list):
        if len(result) != len(expected):
            yield dict(
                key=path, kind="length", reference=len(expected), observed=len(result)
            )
        for i, (a, b) in enumerate(zip(expected, result)):
            yield from differences(a, b, path + "/" + str(i))
    elif type(expected) is float and type(result) in (float, int):
        if not math.isclose(expected, result, rel_tol=0, abs_tol=1e-8):
            yield dict(key=path, kind="numeric", reference=expected, observed=result)
    elif type(expected) != type(result) or expected != result:
        yield dict(key=path, kind="value", reference=expected, observed=result)


def check_lora_folds(data, controls=HOME.parent / "reference" / "controls"):
    """Pool within seed, cross-check the two published reference tables, then average."""

    def rows(path, name):
        with (path / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    results = {}
    assert set(data) == {"sims2", "meld"}
    for dataset, n, groups in (("sims2", 4403, 145), ("meld", 13704, 190)):
        p = controls / dataset
        v = data[dataset]
        assert v["matrix_verified"] and v["epochs"] == 5 and v["fits"] == 30
        assert v["n"] == n and v["groups"] == groups and len(v["folds"]) == 5
        assert (
            sum(z[1] for z in v["folds"]) == n
            and sum(z[3] for z in v["folds"]) == groups
        )
        assert all(
            a + b == n and c + d == groups and min(a, b, c, d) > 0
            for a, b, c, d in v["folds"]
        )
        assert set(v["pooled"]) == {str(s) for s in records.SEEDS}
        per = rows(p, "fold_seeds")
        all_scores = rows(p, "fold_decisions")
        seen = []
        out = {}
        for seed in records.SEEDS:
            cm = v["pooled"][str(seed)]
            assert set(cm) == {"full", "off", "refit"}
            scores = {}
            for name, table in cm.items():
                scores[name] = confusion(table, n)
                seen.append(tuple(map(sum, table)))
            for method, field in (("lora", "off"), ("lora_matched", "refit")):
                (row,) = [
                    r for r in per if r["model"] == method and r["seed"] == str(seed)
                ]
                assert int(row["n"]) == n and int(row["groups"]) == groups
                for i, key in enumerate(("f1", "acc")):
                    close(scores["full"][i], float(row[key]))
                    close(scores[field][i], float(row["text_" + key]))
                    close(
                        scores["full"][i] - scores[field][i], float(row["gain_" + key])
                    )
            out[str(seed)] = scores
        assert len(set(seen)) == 1
        mean = {
            key: [average([s[key][i] for s in out.values()]) for i in range(2)]
            for key in ("full", "off", "refit")
        }
        for method, field in (("lora", "off"), ("lora_matched", "refit")):
            (row,) = [r for r in all_scores if r["model"] == method]
            assert int(row["seeds"]) == 3
            for i, key in enumerate(("f1", "acc")):
                close(mean["full"][i], float(row[key]))
                close(mean[field][i], float(row["text_" + key]))
                close(mean["full"][i] - mean[field][i], float(row["gain_" + key]))
        results[dataset] = {"per_seed": out, "mean": mean}
    return results


def check_stability(report, controlled):
    """Check a released two-run diagnostic, separately from the paper estimates."""
    probe = report["probe"]
    assert type(probe) is bool and type(report["deterministic"]) is bool
    stats = report["comparison"]
    info = report["evidence"]
    sizes = (
        {"sims2_group5_tav": (1, 881)}
        if probe
        else {
            f"{split}_{key}": (files, 3 * n)
            for split, files, n in (("sims2", 3, 1034), ("sims2_group5", 15, 4403))
            for key in ("t", "tav")
        }
    )
    assert set(stats) == set(sizes)
    assert all(type(x) is int and x >= 0 for x in info.values())
    assert info["aligned_rows"] == sum(n for _, n in sizes.values())
    count = info["checkpoints"]
    assert count == sum(f for f, _ in sizes.values())
    assert info["checked_confusions"] == 2 * count
    assert info["fit_histories_equal"] <= count
    assert info["equal_checkpoints"] <= count <= info["tensors"]
    assert info["equal_checkpoints"] <= info["equal_tensors"] <= info["tensors"]
    assert (info["equal_tensors"] == info["tensors"]) == (
        info["equal_checkpoints"] == count
    )
    assert info["tensors"] - info["equal_tensors"] >= count - info["equal_checkpoints"]
    matched = changed = 0
    for k, (files, n) in sizes.items():
        r = stats[k]
        assert r["files"] == files and r["n"] == n
        assert all(
            type(r[h]) is int
            for h in ("bytes_equal", "files", "n", "changed", "unequal")
        )
        assert 0 <= r["changed"] <= n and r["changed"] <= r["unequal"] <= 3 * n
        assert 0 <= r["bytes_equal"] <= files
        assert (r["unequal"] == 0) == (r["max_abs"] == 0)
        assert math.isfinite(r["max_abs"]) and r["max_abs"] >= 0
        if r["bytes_equal"] == files:
            assert r["unequal"] == 0
        changed += r["changed"]
        matched += r["bytes_equal"]
    if probe:
        assert "runs" not in report
    else:
        assert len(report["runs"]) == 2
        for position, run in zip(("first", "second"), report["runs"]):
            assert set(run) == {"temporal", "sequence-sims2", "sequence-sims2_group5"}
            assert set(run["temporal"]) == set(controlled["temporal"])
            check_controlled({**controlled, **run})
            for split in ("sims2", "sims2_group5"):
                scores = run["sequence-" + split]
                base = controlled["sequence-" + split]
                assert scores["videos"] == base["videos"]
                assert scores["rows"][6:] == base["rows"][6:]
                assert (
                    scores["changes"]["program_gain"] == base["changes"]["program_gain"]
                )
                for stream, metric in (("t", "seqText"), ("tav", "seqFull")):
                    r = stats[split + "_" + stream]
                    assert r[position] == scores["averages"][metric]
                    if stream == "tav":
                        difference = scores["changes"]["seq_minus_program"]
                        assert r[position + "_minus_program"] == difference
                        assert len(difference[1]) == 2
                        assert all(-100 <= lo <= hi <= 100 for lo, hi in difference[1])
        if not changed:
            for split in ("sims2", "sims2_group5"):
                assert (
                    report["runs"][0]["sequence-" + split]
                    == report["runs"][1]["sequence-" + split]
                )
    return {
        "probe": probe,
        "deterministic": report["deterministic"],
        "files": count,
        "identical_logits": matched,
        "changed_predictions": changed,
        "predictions": info["aligned_rows"],
        "identical_checkpoints": info["equal_checkpoints"],
    }


def check_stability_set(extra, controlled):
    groups = extra["stability"]
    flags = {
        "default_probe": (True, False),
        "deterministic_probe": (True, True),
        "deterministic_full": (False, True),
    }
    assert set(groups) == set(flags)
    for name, (probe, deterministic) in flags.items():
        assert (groups[name]["probe"], groups[name]["deterministic"]) == (
            probe,
            deterministic,
        )
    return {k: check_stability(groups[k], controlled) for k in flags}


def check_replication(extra, controlled, native):
    """Check released follow-ups against the original runs, never a replacement reference."""
    repeat = extra["sequence_repeat"]
    comparison = extra["prediction_comparison"]
    partial = repeat["temporal"]
    expected = {
        f"{p}tav-{s}"
        for p in ["", *[f"cv{i}-" for i in range(5)]]
        for s in records.SEEDS
    }
    assert set(partial) == expected
    assert set(repeat) == {"temporal", "sequence-sims2", "sequence-sims2_group5"}
    second = {**controlled, **repeat, "temporal": {**controlled["temporal"], **partial}}
    check_controlled(second)
    changes = list(differences(controlled, second, "controlled"))
    assert all(training_key(x["key"]) for x in changes)
    changed = {}
    for cohort, n, files in (("sims2", 1034, 3), ("sims2_group5", 4403, 15)):
        for key, stream in (("t", "seqText"), ("tav", "seqFull")):
            k = f"{cohort}_{key}"
            r = comparison[k]
            assert r["n"] == 3 * n and r["files"] == files
            assert 0 <= r["bytes_equal"] <= files and 0 <= r["changed"] <= r["n"]
            assert r["changed"] <= r["unequal"] <= 3 * r["n"]
            assert (r["unequal"] == 0) == (r["max_abs"] == 0)
            for label, run in (("first", controlled), ("second", second)):
                metrics = run["sequence-" + cohort]
                assert r[label] == metrics["averages"][stream]
                if key == "tav":
                    assert (
                        r[label + "_minus_program"]
                        == metrics["changes"]["seq_minus_program"]
                    )
            if key == "t":
                assert (
                    r["first"] == r["second"]
                    and r["bytes_equal"] == files
                    and r["unequal"] == 0
                )
            else:
                changed[cohort] = r["changed"]
    order = extra["layout_pairs"]
    assert (
        order["posts"] == 4088
        and order["pairs"] == 1748
        and order["checked_states"] == 13
    )
    for label in ("polarity", "opposite", "neutrality"):
        r = order["order"][label]
        base = native["image_order"][label]
        n = r["pairs"]
        assert n == base["pairs"] and r["methods"] == len(base["rates"])
        for ref in records.REFS:
            x = r["separate_minus_joint"][ref]
            a, b = [
                base["rates"][ref + "_" + arm + "/restored"]["matches"]
                for arm in records.PRIMARY
            ]
            assert a == x["separate_matches"] and b == x["joint_matches"]
            l, h = x["interval_pp"]
            assert -100 <= l <= h <= 100
            close(x["gap_pp"], 50 * (a - b) / n)
            win, loss, tie = (
                x["pairs_favoring_separate"],
                x["pairs_favoring_joint"],
                x["pairs_equal_count"],
            )
            assert win + loss + tie == n and min(win, loss, tie) >= 0
            assert win - 2 * loss <= a - b <= 2 * win - loss
    return dict(
        stability=check_stability_set(extra, controlled),
        lora_folds=check_lora_folds(extra["lora_folds"]),
        first_repeat_changed_predictions=changed,
        first_repeat_changed_fields=len(changes),
        polarity_layout_comparison=order["order"]["polarity"]["separate_minus_joint"],
    )


def training_key(key):
    parts = key.split("/")
    if len(parts) < 3 or parts[0] != "controlled":
        return False
    if parts[1] == "temporal":
        return (
            "tav-" in parts[2]
            and len(parts) >= 4
            and parts[3] in ("test", "selected_validation_macro", "best_epoch")
        )
    if parts[1] in ("sequence-sims2", "sequence-sims2_group5") and len(parts) >= 4:
        return (
            (parts[2] == "averages" and parts[3] == "seqFull")
            or (parts[2] == "changes" and parts[3] in ("seq_gain", "seq_minus_program"))
            or (parts[2] == "rows" and parts[3] in ("3", "4", "5"))
        )
    return False


def check_manifest():
    seen = set()
    for row in (HOME / "SHA256SUMS").read_text().splitlines():
        h, name = row.split("  ", 1)
        f = HOME / name
        if name in seen or not f.resolve().is_relative_to(HOME) or f.is_symlink():
            raise ValueError("Bad manifest entry " + name)
        if hashlib.sha256(f.read_bytes()).hexdigest() != h:
            raise ValueError("Digest mismatch " + name)
        seen.add(name)
    assert {
        "reference/native.json",
        "reference/controlled.json",
        "reference/replication.json",
    } <= seen


def main():
    if sys.version_info < (3, 10) or not __debug__:
        raise SystemExit("Use Python 3.10+ with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, help="New report directory outside the repository"
    )
    p.add_argument(
        "--native-run", type=Path, help="Path passed to replay.py native --work"
    )
    p.add_argument(
        "--controlled-run", type=Path, help="Path passed to replay.py controlled --work"
    )
    args = p.parse_args()
    check_manifest()
    extra = check_replication(
        *(records.get(REFERENCE, k) for k in ("replication", "controlled", "native"))
    )
    selected = {
        k: v
        for k, v in (("native", args.native_run), ("controlled", args.controlled_run))
        if v is not None
    }
    summary = {}
    delta = []
    rows = []
    for profile in selected or ("controlled", "native"):
        ref = records.get(REFERENCE, profile)
        obj = ref
        if profile in selected:
            obj = getattr(records, profile)(selected[profile] / "results")
            delta.extend(differences(ref, obj, profile))
        if profile == "controlled":
            a = check_controlled(obj)
            print(
                "Controlled",
                "%d/%d disagreements" % (a["disagreements"], a["restorations"]),
            )
        else:
            a, rows = check_native(obj)
            print("Native", len(rows), "conditions")
            for r in a["fits_and_restorations"]:
                print(
                    r["question"],
                    r["reference"],
                    r["program"],
                    f"fit={r['fit']:.2f}% worst restoration={r['worst']:.2f}%",
                )
        summary[profile] = a
    print("Source", "private replay" if selected else "released aggregates")
    if selected:
        print("Differences", len(delta))
        print(
            "Including trained multimodal sequence-control fields",
            sum(training_key(x["key"]) for x in delta),
        )
        for x in delta[:5]:
            print(x)
    if args.out:
        out = args.out
        if out.resolve().is_relative_to(HOME.parent):
            raise ValueError("Keep audit output outside the repository")
        out.mkdir(mode=0o700)
        (out / "report.json").write_text(
            json.dumps(
                dict(
                    source="replay" if selected else "reference",
                    results=summary,
                    differences=delta,
                    trained_control_differences=sum(
                        training_key(x["key"]) for x in delta
                    ),
                    published_followups=extra,
                ),
                allow_nan=False,
                indent=2,
            )
            + "\n"
        )
        if rows:
            with (out / "native.csv").open("w", newline="", encoding="utf8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    if delta:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
