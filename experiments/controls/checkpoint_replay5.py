"""Read-only replay of held-out decisions from all archived training controls.
No training, no optimization and no reuse of text embeddings for this check.
The ordinary and fold computations use the same stable length batching as before.
"""

from neural5 import *
from folds5 import pool, subset, validate_plan
import collections


def check_fields(score, z):
    for key in ("idx", "group", "y"):
        assert np.array_equal(score[key], z[key]), key


def compare(phase, dataset, arm, seed, fold, kind, got, stored, classes=True):
    assert got.shape == stored.shape
    assert np.isfinite(got).all() and np.isfinite(stored).all()
    return dict(
        phase=phase,
        dataset=dataset,
        method=arm,
        seed=seed,
        fold=fold,
        kind=kind,
        n=int(got.shape[-2]),
        elements=int(got.size),
        exact=bool(np.array_equal(got, stored)),
        max_difference=float(np.max(abs(got.astype(float) - stored))),
        label_differences=(
            int((got.argmax(-1) != stored.argmax(-1)).sum()) if classes else None
        ),
    )


def replay(row, z, paths):
    ds = row["dataset"]
    arm = row["method"]
    s = int(row["seed"])
    f = int(row["fold"])
    phase = row["phase"]
    loc, out = paths
    for p, h in (
        (loc / "model.safetensors", "checkpoint"),
        (loc / "locked.json", "lock"),
        (out / "scores.npz", "scorefile"),
    ):
        assert sha(p) == row[h], (ds, arm, s, f, h)
    setup(s)
    net = Model(ds, arm, z["a"].shape[1], z["v"].shape[1])
    result = net.load_state_dict(
        load_file(str(loc / "model.safetensors")), strict=False
    )
    assert not result.unexpected_keys and not set(result.missing_keys) & {
        k for k, p in net.named_parameters() if p.requires_grad
    }
    net.cuda().eval().requires_grad_(False)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    findings = []

    def check(kind, got, stored, classes=True):
        findings.append(compare(phase, ds, arm, s, f, kind, got, stored, classes))

    g = packed(z)
    with np.load(out / "scores.npz", allow_pickle=False) as score:
        check_fields(score, z)
        check("held_out", predict(net, g), score["raw" if f < 0 else "pred"])
        if arm in ("lora", "late"):
            val = predict(net, g, parts=True).astype(float).transpose(1, 0, 2)
            check("parts", val, score["components"], False)
            check("text", val[0] @ BASIS.T, score["text"])
            if f < 0:
                for j, name in enumerate(AX):
                    check(
                        "without_" + name, predict(net, g, skip=j), score["raw_" + name]
                    )
        if arm == "mag":
            for j, b in enumerate(["without_A", "without_V", "text"]):
                check(b, predict(net, g, skip=j), score[b][0] if j < 2 else score[b])
    del net, g
    return findings


def hostcheck():
    validate_plan()
    manifest = rows5("fit_manifest")
    assert len(manifest) == 105
    findings = []
    for ds in DATASETS:
        for phase in ["standard", "fold"]:
            batch = [r for r in manifest if r["dataset"] == ds and r["phase"] == phase]
            if not batch:
                continue
            full = pool(ds) if phase == "fold" else None
            for f in sorted(set(int(r["fold"]) for r in batch)):
                if f < 0:
                    z = data5(ds, "test")
                    sub = Path("neural") / ds
                else:
                    tr, z = subset(ds, f, full, standardize=False)
                    sub = Path("folds") / ds / str(f)
                    q = load(PATCH / sub / "features.npz")
                    assert np.array_equal(q["idx"], tr["idx"])
                    assert not set(tr["group"]) & set(z["group"])
                    for stream in "av":
                        mean, std = norm5(tr[stream])
                        assert np.array_equal(
                            mean, q[stream + "_mean"]
                        ) and np.array_equal(std, q[stream + "_sd"])
                        z[stream] = ((z[stream] - mean) / std).astype("f4")
                    del tr
                for r in batch:
                    if int(r["fold"]) != f:
                        continue
                    target = sub / r["method"] / r["seed"]
                    cells = replay(r, z, (PATCH / target, OUT / target))
                    findings.extend(cells)
                    print(
                        ds,
                        phase,
                        r["method"],
                        r["seed"],
                        f,
                        cells[0]["n"],
                        sum(v["label_differences"] or 0 for v in cells),
                        max(v["max_difference"] for v in cells),
                        now(),
                        flush=True,
                    )
                    gc.collect()
                    torch.cuda.empty_cache()
                del z
            del full
    report = {}
    for key, part in [
        ("full_decisions", [r for r in findings if r["kind"] == "held_out"]),
        (
            "ablation_decisions",
            [r for r in findings if r["kind"] not in ("held_out", "parts")],
        ),
        ("components", [r for r in findings if r["kind"] == "parts"]),
    ]:
        report[key] = dict(
            arrays=len(part),
            rows=sum(v["n"] for v in part),
            elements=sum(v["elements"] for v in part),
            exact_arrays=sum(v["exact"] for v in part),
            max_difference=max(v["max_difference"] for v in part),
            label_differences=(
                sum(v["label_differences"] or 0 for v in part)
                if key != "components"
                else None
            ),
        )
    assert (
        report["full_decisions"]["arrays"] == 105
        and report["full_decisions"]["rows"] == 233157
    )
    print(report, flush=True)
    record(CHECK / "checkpoint_replay.json", dict(summary=report, details=findings))
    assert all(
        v["label_differences"] in (None, 0) and v["max_difference"] < 1e-4
        for v in findings
    )


if __name__ == "__main__":
    hostcheck()
