"""Separate deterministic experiment fields from host timings and memory measurements."""

import math

MIXED = {
    "matched": {"build", "latency"},
    "withdrawal": set(),
    "controls": {"cost", "text_cost", "neural_costs", "neural_seeds", "erasure"},
    "decoder": set(),
}
ENVIRONMENT = {"device", "torch"}
DURATIONS = {
    "build": {"common_fit", "calibrate", "packing", "total"},
    "latency": {"q1", "ms", "q3", "ms_per_clip"},
    "cost": {"fit_s", "cal_s", "pack_s", "build_s"},
    "text_cost": {"extract_s"},
    "neural_costs": {
        "fit_s",
        "validation_s",
        "serialization_s",
        "duration_all_s",
        "fit_selection_s",
    },
    "neural_seeds": {
        "fit_s",
        "validation_s",
        "serialization_s",
        "duration_all_s",
        "fit_selection_s",
    },
    "erasure": {"fit_s"},
}
MEMORY = {"initial_MiB", "peak_MiB", "extra_peak_MiB"}


def host_fields(table, columns):
    """Return only fields that can vary with machine configuration or load."""
    kind = table.rsplit("/", 1)[-1]
    if kind not in DURATIONS:
        raise ValueError("Unknown measurement table")
    measures = DURATIONS[kind] | MEMORY
    keys = {k + s for k in measures for s in ("", "_min", "_max", "_q1", "_q3")}
    return sorted((keys | ENVIRONMENT).intersection(columns))


def invalid_readings(fields, reference, row):
    """Check measurement units and ordering. Do not use reference speed as a threshold."""
    values = {}
    for key in fields:
        field = row[key].strip()
        if not field:
            if not reference[key].strip():
                continue
            yield key, "missing_measurement"
            continue
        if key in ENVIRONMENT:
            continue
        try:
            value = float(field)
        except ValueError:
            yield key, "invalid_measurement"
            continue
        if not math.isfinite(value) or value < 0:
            yield key, "invalid_measurement"
        else:
            values[key] = value
    for key, center in values.items():
        for lo, hi in [(key + "_min", key + "_max"), (key + "_q1", key + "_q3")]:
            if lo in values and hi in values and not values[lo] <= center <= values[hi]:
                yield key, "invalid_measurement_order"
    if {"q1", "q3", "ms"} <= values.keys():
        if not values["q1"] <= values["ms"] <= values["q3"]:
            yield "ms", "invalid_measurement_order"
        batch = int(row["batch"])
        if batch and (
            "ms_per_clip" not in values
            or not math.isclose(
                values["ms_per_clip"], values["ms"] / batch, rel_tol=1e-8, abs_tol=1e-10
            )
        ):
            yield "ms_per_clip", "invalid_batch_average"
        if not batch and "ms_per_clip" in values:
            yield "ms_per_clip", "unexpected_batch_average"
