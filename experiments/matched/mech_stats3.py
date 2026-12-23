"""No-gradient decomposition of full-minus-rollback effects, plus a held-out one-step prediction.
Uses actual pre-change responses, with no post-change scores for prediction.
"""

from stats3 import *


def rms(q):
    return np.sqrt(np.mean(q * q))


def corr(a, b):
    x = a.reshape(-1)
    y = b.reshape(-1)
    if len(x) < 2 or min(np.std(x), np.std(y)) < 1e-15:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def respond(q):
    return np.concatenate([(q[0] - q[j : j + 12]) for j in [1, 13]], axis=-1)


def eu(r, i):
    return np.sqrt((r[..., i] ** 2).mean(0))


def analyze(key):
    rows = []
    slices = []
    tails = []
    checks = []
    magnitudes = []
    meta = load(ofile(key, "meta"))
    ok = meta["movable"]
    gate = meta["gate"]
    assert ok.any()
    for scheme in ("initial", "mean", "ridge"):
        d = load(D3 / key / "mechanism" / (scheme + ".npz"))
        raw = load(ofile(key, "dedicated_" + scheme))
        baseline = respond(d["full_d"])
        assert np.max(abs(dresp(raw["full"]) / 4 - baseline)) < 1.0e-12
        known = load(ofile(key, "external"))

        def cutoff(x):
            return np.quantile(x[ok], [1 / 3, 2 / 3])

        for i, u in enumerate(AX):
            j = i % 2
            base = dict(model=key, calibration=scheme, action=u)
            step = d["desired"][:, :, i : i + 1]
            am = d["amplitude"][:, :, i : i + 1]
            e = np.eye(2)[j]
            ideal = step * e
            np.testing.assert_allclose(
                ideal, (known["full"] - known[u]) @ BASIS, atol=1.0e-11
            )
            JV = d["JV"][..., j]
            tight = d["tight"][..., j]
            actual = d["actual"][:, :, i]
            orig = d["old"][:, :, i]
            late = am * JV
            linear = am * e
            scale = am * (JV[:, :, j : j + 1] - 1) * e
            cross = am * JV * (1 - e)
            probe = am * (tight - JV)
            curve = d["silent"][:, :, i] - am * tight
            numeric = actual - d["silent"][:, :, i] - orig
            out = dict(
                gate=linear - ideal,
                scale=scale,
                cross=cross,
                probe=probe,
                curve=curve,
                old=orig,
                numeric=numeric,
            )
            assert np.max(abs(ideal + sum(out.values()) - actual)) < 1.0e-11

            # E from the measured pre-response and estimated deleted contrast.
            def residual(step):
                err = -respond(step)
                err[..., i] += baseline[..., i]
                return err

            truth = residual(actual)
            prev = dresp(raw[u]) / 4
            obs = prev - baseline
            obs[..., i] = prev[..., i]
            assert np.max(abs(obs - truth)) < 1.0e-11
            predicted = residual(late)
            naive = residual(linear)

            def evaluate(v, selection):
                denom = np.mean(baseline[:, selection] ** 2, axis=(0, 1))
                f = np.sqrt(np.mean(v[:, selection] ** 2, axis=(0, 1)) / denom)
                return 100 * np.max(f)

            expected = evaluate(truth, ok)
            measured = next(
                float(r["E"])
                for r in readtab(key + "/responses")
                if r["state"] == "dedicated_" + scheme and r["action"] == u
            )
            assert abs(measured - expected) < 1.0e-9
            for variant, estimate in [
                ("external_term", ideal),
                ("identity", linear),
                ("local", late),
                ("directional", am * tight),
                ("silent", d["silent"][:, :, i]),
                ("restored64", d["silent"][:, :, i] + orig),
            ]:
                pred = residual(estimate)
                rows.append(
                    dict(
                        **base,
                        method=variant,
                        n=int(ok.sum()),
                        true_E=expected,
                        pred_E=evaluate(pred, ok),
                        abs_E_gap=abs(expected - evaluate(pred, ok)),
                        residual_RMS=rms(truth[:, ok]),
                        prediction_rmse=rms((truth - pred)[:, ok]),
                        relative_RMSE=rms((truth - pred)[:, ok]) / rms(truth[:, ok]),
                        fixed_rms=rms((actual - ideal)[0]),
                        fixed_rmse=rms((estimate - actual)[0]),
                        fixed_corr=corr((estimate - ideal)[0], (actual - ideal)[0]),
                        error_corr=corr(pred[:, ok], truth[:, ok]),
                        fixed_cross_corr=corr(
                            estimate[0, :, 1 - j], actual[0, :, 1 - j]
                        )
                    )
                )
            # Components have signs and may cancel. Do not add their RMS values.
            for k, v in dict(**out, total=actual - ideal).items():
                magnitudes.append(
                    dict(
                        **base,
                        component=k,
                        n=len(gate),
                        fixed_RMS=rms(v[0]),
                        post_target_RMS=rms(v[0, :, j]),
                        post_other_RMS=rms(v[0, :, 1 - j]),
                        response_RMS=rms(respond(v)[:, ok]),
                        max_fixed=float(np.max(abs(v[0])))
                    )
                )
            tt = np.sqrt((truth**2).mean(0)).max(-1)
            pt = np.sqrt((predicted**2).mean(0)).max(-1)
            sn = np.abs(step[0, :, 0])
            features = {"strength": sn, "gate": gate, "baseline": eu(baseline, i)}
            errors = np.max(np.sqrt(((truth - predicted) ** 2).mean(0)), axis=1)
            for which, x in features.items():
                l, h = cutoff(x)
                for tag, ind in [
                    ("low", x <= l),
                    ("mid", (x > l) & (x <= h)),
                    ("high", x > h),
                ]:
                    use = ind & ok
                    if use.sum() < 2:
                        continue
                    slices.append(
                        dict(
                            **base,
                            feature=which,
                            stratum=tag,
                            n=int(use.sum()),
                            ng=len(np.unique(meta["group"][use])),
                            low=float(x[use].min()),
                            high=float(x[use].max()),
                            true_E=evaluate(truth, use),
                            pred_E=evaluate(predicted, use),
                            pred_bias=(pt[use] - tt[use]).mean(),
                            true_abs=tt[use].mean(),
                            pred_abs=pt[use].mean(),
                            mean_deviation=abs(pt[use] - tt[use]).mean(),
                            rms_prediction_error=rms((truth - predicted)[:, use]),
                            corr=corr(predicted[:, use], truth[:, use])
                        )
                    )
            for label, metric in [("absolute", tt), ("prediction_error", errors)]:
                indices = np.where(ok)[0]
                s = indices[np.argmax(metric[indices])]
                tails.append(
                    dict(
                        **base,
                        ranking=label,
                        clip_index=int(s),
                        source=int(meta["group"][s]),
                        amplitude=sn[s],
                        gate=gate[s],
                        pre_rms=features["baseline"][s],
                        obs=tt[s],
                        est=pt[s],
                        error=errors[s],
                        max_numeric=np.max(abs(numeric[:, s])),
                        gold=int(meta["y"][s]),
                        pred_in=int(raw["full"][0, s].argmax()),
                        pred_out=int(raw[u][0, s].argmax())
                    )
                )
            v = np.sqrt((baseline**2).mean(0))
            rel = np.divide(
                tt,
                np.min(v, axis=1),
                out=np.zeros_like(tt),
                where=np.min(v, axis=1) > 0,
            )
            save(
                D3 / key / "mechanism" / ("pred_" + scheme + "_" + u + ".npz"),
                error=truth,
                local=predicted,
                linear=naive,
                amplitude=sn,
                pre=features["baseline"],
                obs=tt,
                est=pt,
                gate=gate,
                eligible=ok,
            )
    table(key + "/mechanism_prediction", rows)
    table(key + "/mechanism_strata", slices)
    table(key + "/mechanism_components", magnitudes)
    dump(D3 / key / "mechanism" / "failure_rows.json", tails)
    table(
        key + "/mechanism_failures",
        [
            {k: v for k, v in r.items() if k not in ("clip_index", "source")}
            for r in tails
        ],
    )
    for r in rows:
        if r["action"] == "VP" and r["method"] == "local":
            print(
                key,
                r["calibration"],
                [
                    round(r[k], 6)
                    for k in (
                        "true_E",
                        "pred_E",
                        "relative_RMSE",
                        "fixed_rms",
                        "fixed_rmse",
                        "error_corr",
                    )
                ],
            )


if __name__ == "__main__":
    for x in sys.argv[1:]:
        analyze(x)
