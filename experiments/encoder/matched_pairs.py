"""Matched-column search. Derived from search_pairs.py at 07.lock. Study host only. Uses no target labels."""

from forward_columns import *
from itertools import combinations


def squares(z, ref, ok, groups):
    def response(q):
        return np.stack(
            [
                (q[0:1].astype(float) - q[u : u + 12].astype(float)) @ n.basis(3)
                for u in (1, 13)
            ],
            axis=2,
        ).reshape(12, len(ok), 4)

    v = response(z)
    base = response(ref)
    a = np.stack([np.square(w).mean(0) for w in (base, v, v - base)], axis=2)
    cells = np.zeros((len(groups), 4, 3), dtype="f8")
    idx = np.searchsorted(groups, ok[ok >= 0])
    np.add.at(cells, idx, a[ok >= 0])
    return cells


@torch.inference_mode()
def go(ds, case):
    check(("07b",))
    assert ds in ("sims2", "meld") and case in ["adj" + str(i) for i in range(10)]
    key = ds + "_original"
    tag = ds + "3_standard_test"
    v = D / "columns" / key
    out = D / "pairs" / key
    raw = HERE / "detail" / "pairs" / key
    if (out / (case + ".json")).is_file():
        assert sha(raw / (case + ".npz")) == read(out / (case + ".json"))["raw_sha256"]
        return
    z, h = data_for(ds, 3, "confirm", "standard")
    te = part(z, z["split"] == "test")
    fe = part(h, z["split"] == "test")
    net, t, lang, ix = prepare(ds)
    dig = parameter_sha(net)
    assert dig == read(v / "complete.json")["sha256"]
    orig = load(D / "isolation" / tag / "responses_0.npz")
    assert np.array_equal(te["idx"], orig["index"]) and orig["eligible"].all()
    groups = np.where(orig["movable"], orig["group"], -1)
    order = orig["order"]
    assert order.shape == (12, len(groups))
    gh = np.unique(groups[groups >= 0])
    a = extra(te, "tav")
    d = te["a"].shape[1]
    x = fe["pre"]
    N = len(x)
    perms = (
        [a]
        + [np.c_[a[o, :d], a[:, d:]] for o in order]
        + [np.c_[a[:, :d], a[o, d:]] for o in order]
    )
    assert len(perms) == 25
    bundle = torch.as_tensor(np.stack(perms), device="cuda", dtype=torch.float32)
    base = torch.as_tensor(x, device="cuda", dtype=torch.float32)
    fs = P / "columns" / key
    folder = P / "recalibrated" / key
    name = "mix" + case[3:]
    first = load_file(str(fs / (name + ".safetensors")))
    calibrated = load_file(str(fs / "ridge.safetensors"))
    assert all(torch.equal(first[k], calibrated[k]) for k in ("positions", "W1"))
    p = persist(folder, case, {**first, "W2": calibrated["W2"]})
    path = folder / (case + ".safetensors")
    old = load_file(str(fs / "undo.safetensors"))
    ref = {}

    def single(q, of):
        base_value, reassigned = responses(
            net, ix, fe["pre"], te, mods="tav", change=order, p=of
        )
        ref[q] = base_value
        for channel, arr in reassigned.items():
            ref[q + "__" + channel] = arr

    single("full", p)
    for name, pair in zip(["AP", "AN", "VP", "VN"], [[4, 5], [6, 7], [8, 9], [10, 11]]):
        single(name, replace(p, old, pair))
    save(D / "recalibrated" / key / (case + ".npz"), **ref)
    assert torch.equal(old["positions"], p["positions"]) and is_back(net, old)

    def score(patch):
        I, O, L = n.modules(net)
        loc = patch["positions"].tolist()
        av = patch["avRows"].to(base)
        with n.written(net, patch):
            # Run the actual last FFN for all assignments. Its preactivation without
            # side features is identical for all 25 conditions at a given input.
            U = I(base)
            batches = []
            for j in range(0, 25, 4):
                b = bundle[j : j + 4]
                y = U[None].expand(len(b), N, U.shape[-1]).clone()
                y[:, :, loc] += b @ av.T
                q = L(base[None] + O(n.F.gelu(y)))
                batches.append(n.lm(net, q, ix))
            return torch.cat(batches).cpu().numpy()

    full = score(p)

    def compare(which, x):
        y = np.concatenate([ref[which][None], ref[which + "__A"], ref[which + "__V"]])
        err = float(abs(x - y).max())
        assert err < 0.001
        return [err, int(np.sum(x.argmax(2) != y.argmax(2)))]

    tests = {"full": compare("full", full)}
    other = {}
    declared = {(4, 5): "AP", (6, 7): "AN", (8, 9): "VP", (10, 11): "VN"}
    where = list(combinations(range(12), 2))

    tensors = []
    sq = []
    start = time.time()
    for i, w in enumerate(where):
        q = replace(p, old, list(w))
        assert torch.count_nonzero(q["avRows"][list(w)]) == 0
        result = score(q)
        if w in declared:
            tests[declared[w]] = compare(declared[w], result)
        if i in (0, 12, 33, 54, 65):
            # Check an independent, single-condition physically widened checkpoint.
            with n.written(net, q):
                sel, held = direct(net, t, lang, ix, te, q, a, count=7)
            err = float(abs(held - result[0, sel]).max())
            assert err < 0.001
            other[str(i)] = [
                err,
                int(np.sum(held.argmax(1) != result[0, sel].argmax(1))),
            ]
        assert is_back(net, old)
        sq.append(squares(result, full, groups, gh))
        tensors.append(result)
    assert parameter_sha(net) == dig and len(tests) == 5
    save(
        raw / (case + ".npz"),
        full=full,
        outputs=np.asarray(tensors),
        index=orig["index"],
    )
    where = np.asarray([list(w) + [-1] * (4 - len(w)) for w in where], dtype="i4")
    save(
        out / (case + ".npz"),
        squares=np.stack(sq),
        groups=gh,
        slots=p["positions"].cpu().numpy(),
        selection=where,
    )
    rec = dict(
        task=tag,
        variant=case,
        state=dig,
        patch=sha(path),
        index=sha(D / "isolation" / tag / "responses_0.npz"),
        seconds=time.time() - start,
        examples=N,
        movable=int((groups >= 0).sum()),
        nchoices=len(where),
        reference=tests,
        wide=other,
        raw_sha256=sha(raw / (case + ".npz")),
        included_sha256=sha(out / (case + ".npz")),
    )
    dump(out / (case + ".json"), rec)
    print(
        ds,
        case,
        rec["seconds"],
        rec["movable"],
        max(t[0] for t in tests.values()),
        sum(t[1] for t in tests.values()),
        flush=True,
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        go(*s.split("/"))
