"""Independent application to two English corpora. One loading of the checkpoint, no test tuning."""

from qwen_centering5 import *
from qwen_diagnostics5 import sha_model, shape_scores, verify
import gc

ENG_IDS = [8225, 20628, 6785]
ENG_LABS = [" negative", " neutral", " positive"]
ENG_SUFFIX = "\nSentiment (negative, neutral, positive):"
ENP = PATCH / "english"
ENF = CACHE / "english"
ENO = OUT / "english"


def check():
    guard()
    qinit()
    for line in (F5 / "protocol/english.lock").read_text().splitlines()[1:]:
        h, s = line.split()
        assert sha(F5 / s) == h
    assert QIDS == [99572, 15946, 52801]
    t = AutoTokenizer.from_pretrained(str(QROOT), local_files_only=True)
    assert [t.encode(w, add_special_tokens=False) for w in ENG_LABS] == [
        [i] for i in ENG_IDS
    ]
    # The original helpers reference this one list of vocabulary IDs. A separate process always starts on v2.
    QIDS[:] = ENG_IDS
    assert (
        QIDS
        == geth.__globals__["QIDS"]
        == logits.__globals__["QIDS"]
        == build.__globals__["QIDS"]
    )
    return t


def cache_two(ds, net, t):
    suffix = t.encode(ENG_SUFFIX, add_special_tokens=False)
    z = readcache(ds)
    seq = t(
        [str(v).replace("[MASK]", "").strip() for v in z["text"]],
        add_special_tokens=False,
        truncation=True,
        max_length=112 - len(suffix),
    )["input_ids"]
    seq = [p + suffix for p in seq]
    lens = np.array(list(map(len, seq)))
    tokens = np.asarray(
        [v + [t.pad_token_id] * (112 - len(v)) for v in seq], dtype="i4"
    )
    assert 1 <= lens.min() <= lens.max() <= 112
    del z
    for s in ("train", "test"):
        dest = ENF / ds / (s + ".npz")
        meta = data5(ds, s)
        ix = meta["idx"]
        if dest.is_file():
            info = read(dest.with_suffix(".json"))
            assert sha(dest) == info["sha"]
            assert info["ids"] == ENG_IDS and info["suffix"] == ENG_SUFFIX
            print("reusing", ds, s, now())
            continue
        tok = tokens[ix]
        l = lens[ix]
        r = np.empty((len(ix), 4096), "f4")
        h = np.empty_like(r)
        y = np.empty((len(ix), 3), "f4")
        t0 = sec()
        for j, k in enumerate(qbatches(l)):
            a, m, p = batch5q(tok, l, k)
            g, u, sc = geth(net, a, m, p)
            r[k], h[k], y[k] = convert(g), convert(u), convert(sc)
            if j % 100 == 0:
                print(ds, s, j, now())
        duration = sec() - t0
        save(dest, idx=ix, tokens=tok, length=l, r=r, h=h, logits=y)
        record(
            dest.with_suffix(".json"),
            dict(
                n=len(ix),
                sha=sha(dest),
                seconds=duration,
                ids=ENG_IDS,
                words=ENG_LABS,
                suffix=ENG_SUFFIX,
                token_limit=112,
                mean_tokens=float(l.mean()),
                max_tokens=int(l.max()),
                original=sha(QF / "model.json"),
            ),
        )
        print("saved", ds, s, round(duration, 1), now())
        del meta, r, h, y


def eng_arrays(ds, s):
    q = data5(ds, s)
    data = load(ENF / ds / (s + ".npz"))
    assert np.array_equal(q["idx"], data["idx"])
    raw = part(readcache(ds), q["idx"])
    assert np.array_equal(q["y"], np.sign(raw["reg"]) + 1)
    return SimpleNamespace(
        z=q,
        x=data["h"],
        r=data["r"],
        t=data,
        raw=raw,
        av=np.column_stack([raw["a"], raw["v"]]).astype("f4"),
    )


def primal(h):
    reg = 0.001 * np.mean((h * h).sum(1))
    return solve(h.T @ h + reg * np.eye(h.shape[1]), h.sum(0), assume_a="pos")


def check_primal():
    a = load(QF / "train.npz")["h"].astype(float)
    gap = np.max(abs(primal(a) - load(QP / "coeff.npz")["carrier"]))
    assert gap < 1.0e-9
    record(CHECK / "primal.json", dict(n=len(a), max_abs=gap))


def derive_english(net, z, reference):
    ff = net.model.layers[-1].mlp
    change_type(net, "fp32last")
    h = z.x.astype(float)
    r = z.r
    y = np.eye(3)[z.z["y"]]
    sel = centerall("host", len(h))
    x = dev(h[sel])
    impact = (ff.act_fn(ff.gate_proj(x)) * ff.up_proj(x)).square().mean(
        0
    ).sqrt() * ff.down_proj.weight.norm(dim=0)
    slots = impact.argsort()[:12].cpu().numpy()
    old = snapshot(net, slots.tolist(), z.av.shape[1])
    aft = np.vstack(
        [
            convert(internal(net, z.x[i], z.r[i], None, None, "fp32last"))
            for i in batch5(len(h), 128)
        ]
    ).astype(float)
    c = float(np.sqrt((aft**2).mean(-1) + net.model.norm.variance_epsilon).mean())
    D = (convert(net.lm_head.weight[QIDS]).T @ BASIS) * convert(net.model.norm.weight)[
        :, None
    ]
    V = c * D @ np.linalg.inv(D.T @ D)
    assert np.max(abs(D.T @ V / c - np.eye(2))) < 1.0e-10
    base = aft @ D / c
    T = mat(h, y)
    oldhat = mat(h, base, 0.05)
    carrier = primal(h)
    m = {}
    for ch in "av":
        W = mat(z.raw[ch], y, 1.0, True)
        W[-1] -= y.mean(0)
        assert np.max(abs(W - reference[ch])) < 1e-9
        m[ch] = W
    M = dict(
        t=T,
        **m,
        compensation=oldhat,
        carrier=carrier,
        V=V,
        readout=D,
        c=c,
        slot=slots,
        impact=convert(impact)[slots],
        basis=BASIS,
        probe_idx=z.z["idx"][sel],
        scale=4.0
    )
    q = {k: torch.zeros_like(v) for k, v in old.items()}
    q["slots"] = old["slots"].clone()
    for j in range(6):
        arm = j // 2
        i = j % 2
        av = np.zeros(z.av.shape[1])
        if arm == 0:
            vec = 4 * T @ BASIS[:, i] - oldhat[:, i]
            gate = vec[:-1] + vec[-1] * carrier
        else:
            a = "a" if arm == 1 else "v"
            vec = 2 * m[a] @ BASIS[:, i]
            gate = vec[-1] * carrier
            start = 0 if arm == 1 else len(m["a"]) - 1
            av[start : start + len(vec) - 1] = vec[:-1]
        for s, k in [(1, 2 * j), (-1, 2 * j + 1)]:
            q["gate"][k] = torch.as_tensor(s * gate)
            q["up"][k] = torch.as_tensor(carrier)
            q["down"][k] = torch.as_tensor(s * V[:, i])
            q["side"][k] = torch.as_tensor(s * av)
    return M, old, q


def fit_all(ds, net):
    z = eng_arrays(ds, "train")
    path = ENP / ds
    ref = load(P / "address" / (ds + "3_standard_test") / "0/fused/coeff.npz")
    m, o, p = derive_english(net, z, ref)
    save(path / "coeff.npz", **m)
    archive(path, "original", o)
    archive(path, "projected", p)
    return build(net, ds, z, path)


def test_all(ds, net, M, old, programs):
    z = eng_arrays(ds, "test")
    b = CCOUT / ds
    ext = external(z, M)
    save(
        b / "meta.npz", **{k: z.z[k] for k in ("idx", "y", "group", "movable", "order")}
    )
    save(b / "external.npz", **ext)
    hashes = {}
    logs = []
    batches = qbatches(z.t["length"])
    chosen = [batches[j] for j in np.linspace(0, len(batches) - 2, 16, dtype=int)]
    for prec in ("bf16", "fp32last"):
        change_type(net, prec)
        for arm in ARMS:
            q = programs[arm]
            loc = b / arm / (prec + ".npz")
            d = {}
            if loc.is_file():
                d = load(loc)
            for key in APPLY:
                cur = edit(q, old, key)
                if key not in d:
                    vals = calc(
                        net,
                        z,
                        (
                            versions(z, key)
                            if key not in ("text", "rollback")
                            else z.av[None]
                        ),
                        cur,
                        prec,
                    )
                    d[key] = vals[0] if key in ("text", "rollback") else vals
                if arm in ("original12", "subtract14"):
                    ref = d[key]
                    matched = shape_scores(net, z, key, cur, prec, chosen)
                    ix, tr, voc, delta = nativecheck(net, z, cur, prec, chosen)
                    assert delta == 0 and len(ix) == 256
                    cmp = (ref if ref.ndim == 2 else ref[0])[ix]
                    same = (matched if matched.ndim == 2 else matched[0])[ix]

                    def diag(x, k):
                        return {
                            k + "_abs": abs(x - voc).max(),
                            k + "_diff": (pred(x) != pred(voc)).sum(),
                        }

                    logs.append(
                        dict(
                            dataset=ds,
                            arm=arm,
                            precision=prec,
                            action=key,
                            n=len(ix),
                            prefix_abs=delta,
                            **diag(tr, "three"),
                            **diag(cmp, "fixed"),
                            **diag(same, "shaped")
                        )
                    )
                    save(
                        ENO / ds / arm / prec / (key + ".npz"),
                        idx=ix,
                        triplet=tr,
                        vocabulary=voc,
                        fixed=cmp,
                        shaped=same,
                    )
                elif key == "rollback":
                    write5(net, cur)
            save(loc, **d)
            hashes[arm + "_" + prec] = sha(loc)
            assert all(
                torch.equal(t, old[k])
                for k, t in snapshot(net, old["slots"].tolist(), z.av.shape[1]).items()
            )
            if arm == "original12":
                rollback = d["rollback"]
            else:
                assert np.array_equal(d["rollback"], rollback)
            q0 = units(d, "program")
            obs = diagnostic(
                q0,
                z.z["y"],
                z.z["movable"],
                q0["full"],
                {k: q0["full"][0] - (ext["full"] - ext[k]) for k in AX},
            )
            print(
                ds,
                arm,
                prec,
                "E",
                round(max(a["E"] for a in obs.values()), 3),
                "abs",
                round(abs(d["full"][0].mean(1)).mean(), 3),
                "F1",
                round(quick(z.z["y"], d["full"][0])["f1"], 3),
                now(),
            )
    tab5(ds + "/english_native", logs)
    digest = verify(net, z, old)
    record(
        b / "complete.json", dict(lock=sha(CCPATCH / ds / "locked.json"), hashes=hashes)
    )
    return digest, len(z.z["y"])


@torch.inference_mode()
def main():
    t = check()
    check_primal()
    net = loadmodel()
    s = sha_model(net)
    assert s == read(CHECK / "qwen_rollback.json")["before"]
    for ds in sys.argv[1:] or ["mosei", "meld"]:
        assert ds in ("mosei", "meld")
        cache_two(ds, net, t)
        M, o, p = fit_all(ds, net)
        gc.collect()
        torch.cuda.empty_cache()
        d, n = test_all(ds, net, M, o, p)
        assert s == d
        record(
            CHECK / (ds + "_qwen_rollback.json"),
            dict(
                dataset=ds,
                before=s,
                after=d,
                unchanged=s == d,
                unedited_labels_and_logits_exact=n,
                token_forward=True,
                precision="original BF16",
                grad=torch.is_grad_enabled(),
                parameters=sum(q.numel() for q in net.parameters()),
            ),
        )
        print("restored", ds, d, now())
        del M, o, p
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
