"""Fixed-rule construction profile and unrelated masking checks. Study host only."""

from forward_columns import *
from retention import distribution, background
from safetensors.torch import save as serialize


def guards():
    def block(*a, **kw):
        raise AssertionError("Backward or optimizer use is prohibited")

    torch.Tensor.backward = torch.autograd.backward = torch.autograd.grad = block
    torch.optim.Optimizer.__init__ = block


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def pack(p):
    return len(serialize({k: v.detach().contiguous().cpu() for k, v in p.items()}))


def external(tr, ft, mods):
    Y = np.eye(3)[tr["y"]]
    d = {}
    for c in mods:
        w = n.matfit(covariate(tr, ft, c), Y, 1.0, c != "t")
        if c != "t":
            w[-1] -= Y.mean(0)
        d[c] = w
    return d


def build(net, t, lang, ix, tr, ft, mods, ref, task, r, method):
    assert not torch.is_grad_enabled() and not any(
        q.requires_grad for q in net.parameters()
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    startmem = torch.cuda.memory_allocated()
    start = clock()
    if method == "external":
        M = external(tr, ft, mods)
        F = pick(M, mods, mods)
        split = clock()
        d = np.vstack(
            [q[:-1] for q in F.values()] + [sum(q[-1] for q in F.values())[None, :]]
        )
        extra_at = clock()
        size = pack(dict(combined=torch.from_numpy(d.astype("f4"))))
        undo = 0
    else:
        M, probe = fit_components(net, t, lang, 3, tr, ft, mods)
        if method != "shared":
            M = routed_mat(M, net, tr, ft, 3, mods)
        split = clock()
        if method == "ridge":
            v, suff, info = project(net, ix, M, mods, tr, ft)
            M = dict(M, V=v["ridge"])
        extra_at = clock()
        p = patch(M, pick(M, mods, mods)) if method == "shared" else bank(M, mods)
        old = backup(net, M["slots"])
        with n.written(net, p):
            size = pack(p)
            undo = pack(old)
    end = clock()
    peak = torch.cuda.max_memory_allocated()
    if method == "external":
        assert all(np.array_equal(M[k], ref[k]) for k in mods)
    else:
        if method == "shared":
            path = (
                P
                / "fixed"
                / task
                / "0"
                / ("write_" + mods[1:].upper() + ".safetensors")
            )
        else:
            path = (
                P
                / "columns"
                / (task.split("_")[0][:-1] + "_original")
                / ("ridge.safetensors" if method == "ridge" else "original.safetensors")
            )
        archived = load_file(str(path))
        assert all(torch.equal(archived[k], p[k]) for k in p)
        assert is_back(net, old)
    print(task, method, r, round(end - start, 4), size, undo, flush=True)
    return dict(
        task=task,
        run=r,
        method=method,
        n=len(tr["y"]),
        fitting=split - start,
        probe=extra_at - split,
        install_pack=end - extra_at,
        seconds=end - start,
        peak_bytes=peak,
        initial_bytes=startmem,
        incremental_bytes=peak - startmem,
        forward_bytes=size,
        undo_bytes=undo,
        exact=True,
        backward_calls=0,
    )


def retention_test(net, t, lang, ix, task, te, mods, out):
    h, gold = background(net, t, lang, True)
    base = distribution(net, h)
    assert len(gold) == 640
    idx = torch.arange(len(gold), device=base.device)
    gt = torch.tensor(gold, dtype=torch.long, device=base.device)
    result = dict(gold=gold)
    av = extra(te, mods)[:640]

    def compare(name, q):
        lp = q[idx, gt]
        result[name + "_pred"] = q.argmax(-1).cpu().numpy()
        result[name + "_nll"] = (-lp).cpu().numpy()
        result[name + "_kl"] = (
            (base.exp() * (base - q)).sum(1).clamp_min(0).cpu().numpy()
        )

    compare("base", base)
    folder = P / "address" / task / "0/fused"
    pats = dict(
        shared=P
        / "fixed"
        / task
        / "0"
        / ("write_" + mods[1:].upper() + ".safetensors"),
        text=folder / "keep_T.safetensors",
        separate=folder / "all.safetensors",
        ridge=P
        / "columns"
        / (task.split("_")[0][:-1] + "_original")
        / "ridge.safetensors",
    )
    for name, path in pats.items():
        p = load_file(str(path))
        with n.written(net, p):
            compare(name, distribution(net, h))
            if name in ("separate", "ridge"):
                I, O, L = n.modules(net)
                u = I(h)
                u[:, p["positions"].tolist()] += n.as32(av, net) @ p["avRows"].to(h).T
                q = n.F.log_softmax(net.cls(L(h + O(n.F.gelu(u)))), dim=-1)
                compare(name + "_unrelated", q)
        with n.written(net, load_file(str(path))):
            assert np.array_equal(
                distribution(net, h).argmax(-1).cpu().numpy(), result[name + "_pred"]
            )
        assert torch.equal(distribution(net, h), base)
    again, g = background(net, t, lang, True)
    assert torch.equal(again, h) and np.array_equal(g, gold)
    save(out / "retention.npz", **result)


@torch.inference_mode()
def main(ds):
    guards()
    check(("06",))
    net, t, lang, ix, tag, mods, tr, te, ft, fe, M, state = data(ds, "original")
    out = D / "engineering" / tag
    if (out / "complete.json").exists():
        return
    gen = np.random.default_rng(seed("engineering/" + tag))
    # Touch the common path once. Exclude weight, cache and driver loading from builds.
    x = n.as32(ft["pre"][:32], net)
    _ = distribution(net, x)
    trial = []
    for r in range(3):
        for method in gen.permutation(
            ["external", "shared", "separate", "ridge"]
        ).tolist():
            trial.append(build(net, t, lang, ix, tr, ft, mods, M, tag, r, method))
    assert state == parameter_sha(net)
    retention_test(net, t, lang, ix, tag, te, mods, out)
    assert state == parameter_sha(net)
    dump(
        out / "complete.json",
        dict(
            state=state,
            device=torch.cuda.get_device_name(0),
            card=os.getenv("CUDA_VISIBLE_DEVICES"),
            cuda=torch.version.cuda,
            torch=torch.__version__,
            trials=trial,
        ),
    )
    print("passed", tag, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
