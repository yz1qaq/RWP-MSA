"""Host-only preparation for published pre-extracted features. Restricted NumPy deserializer."""

from study import *

study_host()
from common import NumericOnly, avdata
from dataw import statseq
from fetch import check as verify_file


def verify(*groups):
    for row in read(Q / "files.json"):
        if row["group"] in groups:
            assert verify_file(IN / row["group"] / Path(row["path"]).name, row), row[
                "path"
            ]


def numeric(p):
    with p.open("rb") as f:
        return NumericOnly(f, encoding="latin1").load()


def pooled(a):
    return statseq(a, [len(x) for x in a])


def assign(d):
    return {k: np.asarray(v) for k, v in d.items()}


def stack(groups):
    return {k: np.concatenate([q[k] for q in groups]) for k in groups[0]}


def mustard():
    import h5py

    verify("mustard", "resnet")
    u = IN / "mustard"
    labels = read(u / "sarcasm_data.json")
    a = numeric(u / "audio_features.p")
    folds = numeric(u / "split_indices.p")
    keys = list(labels)
    assert len(keys) == 690 and set(keys) == set(a)
    vs = []
    with h5py.File(IN / "resnet/resnet_pool5.hdf5", "r") as h:
        assert set(h) == set(keys)
        for k in keys:
            assert isinstance(h.get(k, getlink=True), h5py.HardLink) and isinstance(
                h[k], h5py.Dataset
            )
            x = h[k]
            assert (
                x.ndim == 2
                and x.shape[1] == 2048
                and x.shape[0] < 10000
                and x.dtype.kind == "f"
            )
            vs.append(x[:])
    aa = [a[k].T for k in keys]
    assert all(x.shape[1] == 283 for x in aa)
    fold = np.full(len(keys), -1)
    for f, (a, b) in enumerate(folds):
        assert (
            np.array_equal(np.sort(np.r_[a, b]), np.arange(len(keys)))
            and (fold[b] == -1).all()
        )
        fold[b] = f
    assert (fold >= 0).all()
    col = lambda k: np.array([r[k] for r in labels.values()])
    texts = col("utterance")
    show = col("show")
    grp = np.array([r["show"] + "|" + r["speaker"] for r in labels.values()])
    d = dict(
        a=pooled(aa),
        v=pooled(vs),
        fold=fold,
        reg=2 * col("sarcasm").astype(int) - 1,
        text=texts,
        ids=np.array(keys),
        grp=grp,
        source=show,
        split=np.where(show == "FRIENDS", "test", "train"),
    )
    audit_data(
        "mustard",
        d,
        dict(
            folds=np.bincount(fold),
            fold_positives=[int((d["reg"][fold == j] > 0).sum()) for j in range(5)],
            audio_frames=[min(map(len, aa)), max(map(len, aa))],
            video_frames=[min(map(len, vs)), max(map(len, vs))],
            note="Official Python dispatches FRIENDS to test. The docstring gives a different show.",
        ),
    )


def original(ds):
    data = avdata(ds) if ds == "sims" else None
    parts = []
    for sp in SPLITS:
        z = load(ROOT / "cache" / (ds + "_" + sp + ".npz"))
        d = {k: z[k] for k in ["ids", "grp", "reg", "text", "a", "v"]}
        d.update(source=d["grp"].copy(), split=np.full(len(d["ids"]), sp))
        if data:
            m = data[sp]
            assert np.array_equal(m["id"], d["ids"]) and np.allclose(
                m["regression_labels"].reshape(-1), d["reg"]
            )
            for k in "TAV":
                d["human" + k] = np.asarray(m["regression_labels_" + k]).reshape(-1)
                assert np.array_equal(
                    np.sign(d["human" + k]) + 1,
                    np.array(m["classification_labels_" + k]).reshape(-1),
                )
        parts.append(d)
    z = stack(parts)
    audit_data(ds, z)


if __name__ == "__main__":
    for task in sys.argv[1:]:
        if task == "mustard":
            mustard()
        elif task in ["sims", "mosi", "mosei"]:
            original(task)
        else:
            raise ValueError(task)
