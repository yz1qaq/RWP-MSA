"""End-to-end, native shape audit of both precision paths after mean-score cancellation."""

from qwen_centering5 import *
from qwen_diagnostics5 import sha_model, shape_scores, verify
from tie5 import report

P = CCPATCH / "standard"


def native_review():
    guard()
    qinit()
    net = loadmodel()
    z = arrays("test")
    state = sha_model(net)
    assert state == read(CHECK / "qwen_rollback.json")["before"]
    lock = read(P / "locked.json")

    def patch(k):
        f = P / (k + ".safetensors")
        assert sha(f) == lock["patches"][k]
        return load_file(str(f))

    old = patch("pretrained")
    q = patch("subtract14")
    assert all(
        torch.equal(a, old[k])
        for k, a in snapshot(net, old["slots"].tolist(), z.av.shape[1]).items()
    )
    matched = CCOUT / "standard"
    ext = load(matched / "external.npz")
    batches = qbatches(z.t["length"])
    subset = [batches[j] for j in np.linspace(0, len(batches) - 2, 8, dtype=int)]
    logs = []
    scores = []
    effects = []
    for prec in PRECISION:
        change_type(net, prec)
        fixed = load(matched / "subtract14" / (prec + ".npz"))
        shaped = {}
        folder = CCOUT / "native" / prec
        for act in APPLY:
            cur = edit(q, old, act)
            vals = shape_scores(net, z, act, cur, prec, batches)
            shaped[act] = vals
            ref = fixed[act]
            for rep in ([0] if vals.ndim == 2 else [0, 1, 13]):
                data = SimpleNamespace(
                    **{**vars(z), "av": versions(z, act)[rep] if rep else z.av}
                )
                idx, trip, vocab, delta = nativecheck(
                    net, data, cur, prec, batches if rep == 0 else subset
                )
                assert delta == 0
                a = (vals if vals.ndim == 2 else vals[rep])[idx]
                b = (ref if vals.ndim == 2 else ref[rep])[idx]

                def diag(x, k):
                    return {
                        k + "_abs": abs(x - vocab).max(),
                        k + "_diff": (pred(x) != pred(vocab)).sum(),
                    }

                logs.append(
                    dict(
                        precision=prec,
                        action=act,
                        order=rep,
                        n=len(idx),
                        prefix_abs=delta,
                        **diag(trip, "three"),
                        **diag(a, "shaped"),
                        **diag(b, "fixed"),
                        fixed_shape_max=abs(ref - vals).max(),
                        fixed_shape_diff=(pred(ref) != pred(vals)).sum(),
                        size=np.prod(vals.shape[:-1])
                    )
                )
                save(
                    folder / (act + "_" + str(rep) + ".npz"),
                    idx=idx,
                    triplet=trip,
                    vocabulary=vocab,
                    shaped=a,
                    fixed=b,
                )
            print(prec, act, "replayed", now())
        chk = snapshot(net, old["slots"].tolist(), z.av.shape[1])
        assert all(torch.equal(v, old[k]) for k, v in chk.items())
        save(folder / "scores.npz", **shaped)
        rec, detail = measure(z, ext, shaped, 4, "subtract14", "native_" + prec)
        rec.update(report(shaped, ext, 4))
        scores.append(rec)
        effects += detail
    tab5("centering_native", logs)
    tab5("centering_shapes", scores)
    tab5("centering_shape_effects", effects)
    d = verify(net, z, old)
    assert state == d
    record(
        CHECK / "centering_rollback.json",
        dict(
            before=state,
            after=d,
            unchanged=state == d,
            unedited_labels_and_logits_exact=len(z.t["logits"]),
            token_forward=True,
            precision="original BF16",
            grad=torch.is_grad_enabled(),
            parameters=sum(x.numel() for x in net.parameters()),
            test_scores=digest(z.t["logits"]),
        ),
    )
    print("verified", d, now())


if __name__ == "__main__":
    with torch.inference_mode():
        native_review()
