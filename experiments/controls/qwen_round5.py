"""Post hoc common-offset diagnostic. These are readout counterfactuals, not another decoder patch."""

from qwen_diagnostics5 import *


def b16(x):
    return torch.from_numpy(np.asarray(x)).to(torch.bfloat16).float().numpy()


def fn_score(s, op):
    if op == "raw":
        return s
    if op == "round":
        return b16(s)
    u = s.astype("f8")
    shift = u.mean(-1, keepdims=True)
    if op == "center_first":
        return b16(u - shift)
    if op == "center_last":
        return b16(u).astype("f8") - b16(u).astype("f8").mean(-1, keepdims=True)
    raise ValueError(op)


def main():
    check_protocol()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    z = arrays("test")
    M = load(QP / "coeff.npz")
    ext = external(z, M)
    rows = []
    detail = []
    for stage in ("fp32last", "norm"):
        q = load(QD / "scale" / stage / "4.npz")
        del q["normalizer"]
        full = q["full"][0].astype(float)
        refs = {}
        for control in ("raw", "round", "center_first", "center_last"):
            s = {k: fn_score(v, control) for k, v in q.items()}
            true = load(
                QD / "scale" / ("rounded" if stage == "fp32last" else "bf16") / "4.npz"
            )
            total = sum(v.size // 3 for v in s.values())
            extra = {
                "mean_absolute_common_logit": abs(full.mean(1)).mean(),
                "mean_centered_magnitude": np.abs(
                    full - full.mean(1, keepdims=True)
                ).mean(),
                "score_rows": total,
                "compared_with_returned_bf16": sum(
                    np.sum(pred(v) != pred(true[k])) for k, v in s.items()
                ),
                "projection_max_difference": max(
                    abs((v.astype(float) - true[k]) @ BASIS).max() for k, v in s.items()
                ),
            }
            rec, d = measure(z, ext, s, 4, stage, control, extra)
            rows.append(rec)
            detail += d
            # At exact negative/positive ties, tiny errors from subtracting two independently
            # reconstructed teacher scores can perturb the nominal ideal. Keep both conventions.
            ties = []
            ft = []
            unavoidable = []
            poss = []
            for j, k in enumerate(AX):
                base = s["full"][0].astype(float) / 4
                actual = s[k][0].astype(float) / 4
                ideal = base - (ext["full"] - ext[k])

                def eq(v):
                    return v >= np.max(v, axis=-1, keepdims=True) - 1e-10

                A, B = eq(actual), eq(ideal)
                ties.append((A.sum(1) > 1) | (B.sum(1) > 1))
                ft.append(A.argmax(1) != B.argmax(1))
                unavoidable.append(~(A & B).any(1))
                poss.append(np.logical_or(A, B).sum(1) > 1)
            rec.update(
                tied=np.sum(ties),
                stable=np.sum(ft),
                minimum=np.sum(unavoidable),
                maximum=np.sum(poss),
            )
            refs[control] = rec
            save(QD / "round" / stage / (control + ".npz"), **s)
        for key in ("max_E", "stable", "f1", "acc", "minimum", "maximum"):
            assert abs(refs["round"][key] - refs["center_last"][key]) < 1e-5
    tab5("qwen_center", rows)
    tab5("qwen_center_effects", detail)


if __name__ == "__main__":
    main()
