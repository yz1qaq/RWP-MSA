"""Synchronized construction and deployment accounting. Traces, medians, IQR and serialized tensors."""

from matched3 import *
import engineering as eg
from safetensors.torch import save as encode
from safetensors.torch import save_file


def portable(key, stem, p):
    q = {k: v.detach().contiguous().cpu() for k, v in p.items()}
    f = P3 / key / "deployment" / (stem + ".safetensors")
    f.parent.mkdir(exist_ok=True, parents=True)
    if not f.is_file():
        save_file(q, str(f))
    saved = load_file(str(f))
    assert all(torch.equal(saved[k], v) for k, v in p.items())
    return f.stat().st_size


def ext(M):
    return {
        **{
            k: torch.tensor(
                M[k] @ BASIS * (1 if k == "t" else 0.5), dtype=torch.float32
            )
            for k in "tav"
        },
        "basis": torch.tensor(BASIS, dtype=torch.float32),
        "switch": torch.ones(2, 2),
    }


def packed(a, p, mode):
    if mode == "external":
        return p, {}
    if mode == "parallel":
        return {
            **{k: v for k, v in p.items() if k != "positions"},
            "switch": torch.ones(6),
        }, {}
    undo = pe.backup(a.net, p["positions"])
    if mode == "compact":
        # Reproduce the rounded biases of each of the four one-term deletions.
        extra = []
        for m in ("tv", "ta"):
            s = pe.patch(dict(a.M, slots=a.M["slots"][:4]), pe.pick(a.M, "tav", m))
            extra.append(s["b1"])
        undo.update(single_term_bias=torch.stack(extra))
    return p, undo


def sizes(a, mode):
    f = P3 / a.key
    if mode == "external":
        p = ext(a.M)
    else:
        p = load_file(str(f / (mode + "_ridge") / "full.safetensors"))
    applied, back = packed(a, p, mode)
    count = lambda d: sum(q.numel() for q in d.values())
    bs = lambda d: sum(q.numel() * q.element_size() for q in d.values())
    outside = mode == "external"
    ff = 0 if outside else sum(p[k].numel() for k in ["W1", "W2", "b1"])
    return dict(
        model=a.key,
        method=mode,
        overwritten=0 if mode == "parallel" else ff,
        added_gelu=ff if mode == "parallel" else 0,
        added_av_nonzero=0 if outside else int(torch.count_nonzero(p["avRows"])),
        added_av_dense=0 if outside else p["avRows"].numel(),
        external_coeff=count({k: p[k] for k in "tav"}) if outside else 0,
        external_basis=6 if outside else 0,
        switches=applied["switch"].numel() if "switch" in applied else 0,
        indices=applied["positions"].numel() if "positions" in applied else 0,
        raw_bytes=bs(applied),
        old_float_entries=sum(
            v.numel() for k, v in back.items() if k in ["W1", "W2", "b1"]
        ),
        bias_bank=8 if mode == "compact" else 0,
        undo_payload=bs(back),
        disk_bytes=portable(a.key, mode, applied),
        undo_disk_bytes=portable(a.key, mode + "_undo", back) if back else 0,
    )


def build(a, mode):
    net = a.net
    assert not torch.is_grad_enabled()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t0 = sec()
    if mode == "external":
        M = eg.external(a.tr, a.ft, "tav")
        mid = sec()
        p = ext(M)
        end = sec()
    else:
        m, stat = pe.fit_components(net, a.t, a.lang, 3, a.tr, a.ft, "tav")
        M = ad.routed_mat(m, net, a.tr, a.ft, 3, "tav")
        mid = sec()
        v, h, z = calibrate(SimpleNamespace(**dict(vars(a), M=M)), mode)
        end = sec()
        p = projection(dict(M, V=v["ridge"]), mode)
    applied, back = packed(a, p, mode)
    with n.written(net, p) if mode in ("dedicated", "compact") else nullcontext():
        b = eg.pack(applied)
        u = eg.pack(back) if back else 0
    finish = sec()
    peak = torch.cuda.max_memory_allocated() - base
    for m in "tav":
        assert np.array_equal(M[m], a.M[m]), m
    if mode != "external":
        stored = load_file(str(P3 / a.key / (mode + "_ridge") / "full.safetensors"))
        assert all(torch.equal(t, stored[k]) for k, t in p.items())
    assert b == sizes(a, mode)["disk_bytes"] and u == sizes(a, mode)["undo_disk_bytes"]
    return dict(
        common_fit=mid - t0,
        calibrate=end - mid,
        packing=finish - end,
        total=finish - t0,
        extra_peak_MiB=peak / 2**20,
    )


@torch.inference_mode()
def go(key):
    eg.guards()
    a = inputs(key)
    assert not a.transfer
    kinds = ["external", "compact", "dedicated", "parallel"]
    st = []
    tr = []
    sz = [sizes(a, m) for m in kinds]
    table(key + "/storage", sz)
    draw = rng("build/" + key)
    for itr in range(8):
        for method in draw.permutation(kinds):
            vals = build(a, method)
            print(key, itr, method, round(vals["total"], 4), flush=True)
            tr.append(dict(model=key, run=itr, method=method, **vals))
    for method in kinds:
        row = dict(
            model=key,
            method=method,
            ntrain=len(a.tr["y"]),
            backprop=0,
            optimizer_steps=0,
            probes=(0 if method == "external" else 2 * 1024 * a.ft["pre"].shape[1]),
        )
        for v in vals:
            d = [r[v] for r in tr if r["run"] and r["method"] == method]
            row.update(zip([v + "_q1", v, v + "_q3"], np.percentile(d, [25, 50, 75])))
        st.append(row)
    assert parameter_sha(a.net) == a.state
    table(key + "/build", st)
    dump(
        D3 / key / "build_trace.json", dict(hardware=hardware(), records=tr, exclude=0)
    )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        go(key)
