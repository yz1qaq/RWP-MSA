"""Create private sequence inputs for an independent MulT-style comparison."""

import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np


class Numbers(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"),
            ("numpy", "dtype"),
            ("numpy", "ndarray"),
            ("numpy.core.numeric", "_frombuffer"),
        }:
            return super().find_class(module, name)
        raise ValueError("Not a numeric array")


def read(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda: f.read(2**23), b""):
            digest.update(x)
        if (
            digest.hexdigest()
            != "c5327d86ff1521395935d7b2929a3d3a56a9770a32edeb1feb16eac89177f8c5"
        ):
            raise ValueError(
                "Use the published CH-SIMS v2 supervised file specified in protocol/files.json"
            )
        f.seek(0)
        return Numbers(f, encoding="latin1").load()


def build(path, meta):
    z = read(path)
    for sp in ("train", "valid", "test"):
        b = z[sp]
        print(sp, {k: np.shape(v) for k, v in b.items()}, flush=True)
        ids = np.asarray(b["id"])
        ix = np.flatnonzero(meta["split"] == sp)
        assert np.array_equal(ids, meta["ids"][ix])
        y = np.sign(np.asarray(b["regression_labels"]).reshape(-1)).astype(int) + 1
        assert np.array_equal(y, np.sign(meta["reg"][ix]) + 1)
        record = dict(idx=ix, group=meta["grp"][ix], y=y)
        for key, name in (("t", "text"), ("a", "audio"), ("v", "vision")):
            X = b[name]
            if key == "t":
                assert X.shape[1] == b["text_bert"].shape[-1]
                length = np.asarray(b["text_bert"][:, 1, :].sum(1), int)
            else:
                length = np.asarray(b[name + "_lengths"], int).reshape(-1)
            L = length.clip(1, X.shape[1])
            record[key + "len"] = L
            # The stored sequences are padded; retain the unaligned time dimension.
            record[key] = np.nan_to_num(
                X[:, : L.max()].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
            )
            print(
                key,
                "range",
                L.min(),
                np.median(L),
                L.max(),
                "width",
                record[key].shape[-1],
                "nonpositive",
                (length <= 0).sum(),
                "clipped",
                (L != length).sum(),
                flush=True,
            )
        np.savez("data/seq_" + sp + ".npz", **record)


if __name__ == "__main__":
    build(Path(sys.argv[1]), dict(np.load(sys.argv[2])))
