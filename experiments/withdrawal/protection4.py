"""Post hoc sensitivity to protecting the text units, using existing model scores."""

from lib4 import *
from budget4 import getpatch
from budget_stats4 import scores, simple, blocks


def analyze(key):
    base = out4 / "budget" / key
    src = load(base / "sources.npz")
    w = src["draws"].astype(float)
    assert len(w) == 5000 and np.all(w.sum(1) == len(src["source"]))
    w = np.vstack([np.ones(w.shape[1]), w])
    records = []
    choices = []
    mi = []
    assert np.all(np.any(getpatch(key, "compact_ridge")["avRows"].numpy() != 0, axis=1))
    for name in ["dedicated_ridge"] + ["own" + str(i) for i in range(10)]:
        root = base / name
        old = load(root / "bootstrap.npz")["4"]
        z = load(root / "sums.npz")
        lab = load(root / "decisions.npz")
        p = getpatch(key, name)
        assert np.array_equal(p["positions"].numpy(), z["slots"])
        has_aux = np.any(p["avRows"].numpy() != 0, axis=1)
        assert np.array_equal(has_aux, np.arange(12) >= 4)
        masks = z["restore"]
        sizes = masks.sum(1)
        n = len(masks)
        full = dict(blocks(masks))["4"]
        subset = full[~np.any(masks[full, :4], axis=1)]
        assert len(full) == 793 and len(subset) == 162
        G = np.searchsorted(src["source"], z["groups"])
        assert np.array_equal(src["source"][G], z["groups"])
        vals = z["sums"].transpose(1, 0, 2, 3).reshape(len(G), -1)
        bad = lab["decision_by_source"].reshape(len(src["source"]), -1)
        memo = np.empty_like(old)
        axis = np.arange(4)
        for i in range(0, len(w), 128):
            B = w[i : i + 128]
            b = B[:, G]
            d = b @ z["den"]
            ev = scores((b @ vals).reshape(len(B), n, 4, 2), d)
            mismatch = (
                (B @ bad).reshape(len(B), n, 4)
                * 100
                / (B @ lab["source_counts"])[:, None, None]
            )
            ix = np.arange(len(B))[:, None]
            for ii in (full, subset):
                u = ii[np.argmin(ev[:, ii], axis=1)]
                result = np.stack(
                    [ev[ix, u, axis], mismatch[ix, u, axis], sizes[u], u], -1
                )
                if len(ii) == 793:
                    assert np.max(abs(old[i : i + len(B)] - result)) < 1.0e-9
                else:
                    memo[i : i + len(B)] = result
        assert np.min(memo[..., 0] - old[..., 0]) > -1e-9
        for j, ax in enumerate(AX):
            s = memo[:, j, :]
            u = int(s[0, 3])
            records.append(
                dict(
                    model=key,
                    layout=name,
                    action=ax,
                    options=len(subset),
                    chosen=u,
                    unit_ids="+".join(str(int(i) + 1) for i in z["slots"][masks[u]]),
                    selection_rate=np.mean(s[1:, 3] == u),
                    **simple(s)
                )
            )
            ranking = full[np.argsort(lab["candidate_E"][full, j], kind="stable")]
            assert ranking[0] == old[0, j, 3]
            for rank, c in enumerate(ranking, 1):
                n_all = int(np.sum(old[1:, j, 3] == c))
                n_protected = int(np.sum(memo[1:, j, 3] == c))
                if rank > 3 and not (n_all or n_protected):
                    continue
                choices.append(
                    dict(
                        model=key,
                        layout=name,
                        action=ax,
                        rank=rank,
                        candidate=int(c),
                        unit_ids="+".join(
                            str(int(i) + 1) for i in z["slots"][masks[c]]
                        ),
                        n_text=int(masks[c, :4].sum()),
                        E=lab["candidate_E"][c, j],
                        decision=lab["candidate_mismatch"][c, j],
                        disagreements=int(
                            np.sum(lab["actual"][:, c] != lab["ideal"][:, j])
                        ),
                        wins_all=n_all,
                        wins_protected=n_protected,
                    )
                )
        if name.startswith("own"):
            mi.append(memo[:, :, :3])
        save(root / "protected.npz", valid=subset, results=memo)
    for j, ax in enumerate(AX):
        records.append(
            dict(
                model=key,
                layout="mixed_median",
                action=ax,
                options=162,
                **simple(np.median(mi, axis=0)[:, j, :])
            )
        )
    for name in {r["layout"] for r in choices}:
        for ax in AX:
            for k in ["wins_all", "wins_protected"]:
                assert (
                    sum(
                        r[k]
                        for r in choices
                        if r["layout"] == name and r["action"] == ax
                    )
                    == 5000
                )
    csv4(key + "/protected", records)
    csv4(key + "/selected_sets", choices)
    print(
        key,
        "checked all",
        11 * 4 * 5001,
        "unrestricted optima; reselected among 162 candidates",
        flush=True,
    )


if __name__ == "__main__":
    for key in sys.argv[1:] or ["sims2", "meld", "crema"]:
        analyze(key)
