"""Read the named aggregate summaries. No data arrays, prompts with user text, or fitted parameters."""

import json
from pathlib import Path

SEEDS = (17, 31, 47)
REFS = ("gray", "noimage")
TASKS = ("joint", "rewrite-joint")
PRIMARY = ("distinct64", "joint64")
GRID = tuple(f"{a}{k}" for k in [16, 64, 256] for a in ("distinct", "joint", "random"))
CORPORA = ("sims2", "mosei", "meld", "crema")


def get(folder, name):
    return json.loads((Path(folder) / (name + ".json")).read_text(encoding="utf8"))


def native(folder):
    names = [
        "direction",
        "vote_intervals",
        "exchange",
        "projection",
        "image_order",
        "captions",
    ]
    for ref in REFS:
        names.extend(["fit_" + ref, "permissions_" + ref])
    for q in TASKS:
        names.append("suffix_" + q)
        for ref in REFS:
            key = f"{q}_{ref}"
            names.extend(
                [f"bound_{key}", f"effect_direct_{key}", f"effect_suffix_{key}"]
            )
            names.extend(
                f"rollback_{key}_{a}" for a in (GRID if q == "joint" else PRIMARY)
            )
    return {k: get(folder, k) for k in names}


def sequence(folder):
    """Read only the sequence baseline produced by a full run or sequence_repeat.py."""
    result = {k: get(folder, k) for k in ("sequence-sims2", "sequence-sims2_group5")}
    summaries = {}
    for fold in (None, 0, 1, 2, 3, 4):
        for inputs in ("t", "tav"):
            for seed in SEEDS:
                name = ("" if fold is None else f"cv{fold}-") + f"{inputs}-{seed}"
                z = get(folder, "temporal-" + name)
                assert z["name"] == name and z["seed"] == seed and z.get("fold") == fold
                summaries[name] = {k: z[k] for k in ("n", "epochs", "test")}
                if fold is None:
                    winner = max(z["dev"], key=lambda x: x["macro"])
                    assert winner["epoch"] == z["best_epoch"]
                    summaries[name].update(
                        parameters=z["parameters"],
                        best_epoch=z["best_epoch"],
                        selected_validation_macro=winner["macro"],
                    )
    result["temporal"] = summaries
    return result


def controlled(folder):
    names = [
        "fold_bridge",
        "span",
        "qplain",
        "qprompts",
        "qgeneration",
        *("span_test_" + c for c in CORPORA),
    ]
    result = {k: get(folder, k) for k in names}
    result.update(sequence(folder))

    # The private illustration files also contain two selected examples. Keep only counts and checks.
    def counts(z):
        return dict(
            n=z["n"],
            other=z["other"],
            corrected=z["corrected"]["count"],
            introduced=z["introduced"]["count"],
        )

    result["illustration"] = {
        k: counts(v) for k, v in get(folder, "illustration").items()
    }
    z = get(folder, "illustration_native")
    result["illustration"]["direct"] = counts(z)
    result["illustration"]["checks"] = {
        s: {k: z["errors"][s][k] for k in ("gaps", "max_abs")}
        for s in ("off", "on", "restoreP", "restoreN")
    }
    return result
