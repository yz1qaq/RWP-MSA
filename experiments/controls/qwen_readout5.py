"""Permissions control. Frozen BF16 decoder state, only the last linear map is allowed to change."""

from qwen_centering5 import *
from qwen_english5 import ENG_IDS, eng_arrays
from tie5 import report

READ = [
    "bf16",
    "fp32_rows",
    "center_fp32_round",
    "center_bf16",
    "vocabulary_bf16",
    "center_fp32",
]
RO = OUT / "readout"
RP = PATCH / "readout"


def confirm():
    guard()
    for line in (F5 / "protocol/readout.lock").read_text().splitlines()[1:]:
        h, s = line.split()
        assert sha(F5 / s) == h


def test(net, k, avg):
    en = k in ("mosei", "meld")
    if en:
        z = eng_arrays(k, "test")
    else:
        _, z, _, _, _ = split_center(k)
    ids = ENG_IDS if en else QIDS
    folder = CCPATCH / k
    q = load_file(str(folder / "original12.safetensors"))
    old = load_file(str(folder / "pretrained.safetensors"))
    W = net.lm_head.weight[ids].clone()
    assert W.dtype == torch.bfloat16
    C = W.float() - W.float().mean(0, keepdim=True)
    A = W.float() - avg
    save(
        RP / ("english" if en else "chinese") / "rows.npz",
        ids=np.asarray(ids),
        original=convert(W),
        centered=convert(C),
        center_bf16=convert(C.bfloat16()),
        average=convert(avg),
        all_bf16=convert(A.bfloat16()),
    )
    ans = {p: {} for p in READ}
    chk = load(CCOUT / k / "original12/bf16.npz")
    for act in ["text", "full"] + AX:
        patch = edit(q, old, act)
        write5(net, patch)
        scores = []
        for av in versions(z, act):
            batches = []
            for j in batch5(len(z.x), 256):
                residual = internal(net, z.x[j], z.r[j], patch, av[j], "bf16")
                hidden = net.model.norm(residual)
                assert hidden.dtype == W.dtype
                u = fn.linear(hidden, W)
                f = fn.linear(hidden.float(), W.float())
                c = fn.linear(hidden.float(), C)
                t = fn.linear(hidden, C.bfloat16())
                g = fn.linear(hidden, A.bfloat16())
                batches.append(
                    convert(
                        torch.stack(
                            [
                                u.float(),
                                f,
                                c.bfloat16().float(),
                                t.float(),
                                g.float(),
                                c,
                            ]
                        )
                    )
                )
            scores.append(np.concatenate(batches, 1))
        for j, p in enumerate(READ):
            ans[p][act] = np.stack(scores, 1)[j] if act != "text" else scores[0][j]
        assert np.array_equal(ans["bf16"][act], chk[act])
        if k == "standard":
            stored = load(OUT / "qwen_diagnostics/scale/norm/4.npz")
            assert np.array_equal(stored[act], ans["fp32_rows"][act])
    write5(net, old)
    assert all(
        torch.equal(v, old[j])
        for j, v in snapshot(net, old["slots"].tolist(), z.av.shape[1]).items()
    )
    gap = max(
        abs(
            (ans["fp32_rows"][a].astype(float) - ans["center_fp32"][a].astype(float))
            @ BASIS
        ).max()
        for a in ans["bf16"]
    )
    assert gap < 0.0001, gap
    for p in READ:
        save(RO / k / (p + ".npz"), **ans[p])
    record(
        RO / k / "verified.json",
        dict(
            rows=digest(convert(W)),
            common=digest(convert(avg)),
            n=len(z.x),
            max_numerator_error=gap,
            baseline_all_scores_equal=True,
            original_recovered=True,
        ),
    )
    print("checked", k, len(z.x), gap, now())


def summary(key):
    keys = [str(j) for j in range(5)] if key == "videos" else [key]
    meta = [load(CCOUT / k / "meta.npz") for k in keys]
    z = SimpleNamespace(
        z={j: np.concatenate([r[j] for r in meta]) for j in ("y", "group", "movable")}
    )
    ext = {
        j: np.concatenate([load(CCOUT / k / "external.npz")[j] for k in keys])
        for j in ["full", "text"] + AX
    }
    results = []
    effects = []
    for p in READ:
        data = [load(RO / k / (p + ".npz")) for k in keys]
        scores = {
            j: np.concatenate([r[j] for r in data], 0 if j == "text" else 1)
            for j in data[0]
        }
        r, det = measure(z, ext, scores, 4, key, p)
        r.update(report(scores, ext, 4))
        r["common"] = abs(scores["full"][0].astype(float).mean(1)).mean()
        results.append(r)
        effects += det
        if p == "bf16":
            base = (
                next(
                    v
                    for v in rows5("centering/" + key + "_conditions")
                    if v["precision"] == "bf16" and v["arm"] == "original12"
                )
                if (TC / "centering" / (key + "_conditions.csv")).exists()
                else None
            )
            if base:
                for k in ["max_E", "acc", "f1", "raw"]:
                    assert abs(float(base[k]) - r[k]) < 1.0e-7
    tab5("readout/" + key + "_decisions", results)
    tab5("readout/" + key + "_actions", effects)


@torch.inference_mode()
def main():
    confirm()
    qinit()
    net = assemble()
    assert net.lm_head.weight.dtype == torch.bfloat16
    avg = net.lm_head.weight.mean(0, dtype=torch.float32)
    for key in sys.argv[1:] or ["standard", "videos", "mosei", "meld"]:
        for k in ([str(i) for i in range(5)] if key == "videos" else [key]):
            test(net, k, avg)
        summary(key)


if __name__ == "__main__":
    main()
