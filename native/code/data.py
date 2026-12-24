"""Build the duplicate-group MVSA-M inventory on the compute host. Never export it."""

import hashlib
import io
import os
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def decode(b):
    with Image.open(io.BytesIO(b)) as m:
        if m.width * m.height > 45_000_000:
            raise ValueError("Oversize")
        return ImageOps.exif_transpose(m).convert("RGB")


def build(path):
    z = zipfile.ZipFile(path)
    rows = z.read("MVSA/labelResultAll.txt").decode("utf-8-sig").splitlines()
    vals = {"negative": -1, "neutral": 0, "positive": 1}
    target = {
        int(k): np.array([[vals[x] for x in item.split(",")] for item in ann])
        for k, *ann in (row.strip().split("\t") for row in rows[1:] if row.strip())
    }
    assert len(target) == 19600 and all(a.shape == (3, 2) for a in target.values())

    def majority(x):
        n = np.bincount(x + 1, minlength=3)
        return n.argmax() - 1 if n.max() > 1 else -9

    parent = {i: i for i in target}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(d, h, i):
        a, b = find(d.setdefault(h, i)), find(i)
        parent[max(a, b)] = min(a, b)

    text, images, names, bad, ids = {}, {}, {}, [], []
    for f in z.infolist():
        k = re.fullmatch(r"MVSA/data/([0-9]+)\.(jpg|txt)", f.filename)
        if not k:
            continue
        i = int(k[1])
        b = z.read(f)
        if k[2] == "jpg":
            merge(images, hashlib.sha256(b).digest(), i)
            try:
                decode(b)
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                bad.append(i)
            else:
                ids.append(i)
        else:
            try:
                t = b.decode("utf-8-sig")
            except UnicodeError:
                t = b.decode("cp1252", errors="replace")
            text[i] = " ".join(t.replace("\x00", " ").split())
            key = "".join(
                c
                for c in unicodedata.normalize("NFKC", text[i]).casefold()
                if c.isalnum()
            )
            if len(key) >= 4:
                merge(names, key, i)
    assert set(text) == set(target) == set(ids + bad) and len(ids) == 19596
    ids = np.array(sorted(ids))
    t, v = np.array([[majority(q) for q in target[i].T] for i in ids]).T
    group = np.array([str(find(i)) for i in ids])
    chunks = np.array(
        [
            int(hashlib.sha256(("BERT-R2|mvsam/" + g).encode()).hexdigest()[:8], 16)
            % 10
            for g in group
        ]
    )
    split = np.select([chunks < 2, chunks == 2], ["test", "valid"], default="train")
    ok = (t != -9) & (v != -9)
    proxy = ok & (t * v != -1)
    return dict(
        ids=ids.astype(str),
        text=np.array([text[i] for i in ids]),
        grp=group,
        split=split,
        proxy=proxy,
        opposite=ok & (t * v == -1),
        humanT=t,
        humanV=v,
        reg=np.where(proxy, np.sign(t + v), 0),
    )


if __name__ == "__main__":
    d = build(os.environ["MVSA_ZIP"])
    if "LOCAL_CHECK" in os.environ:
        with np.load(os.environ["LOCAL_CHECK"]) as check:
            assert all(np.array_equal(check[k], a) for k, a in d.items())
        print("Prior split, IDs, text, duplicate groups and vote labels match.")
    for split in ["train", "valid", "test"]:
        m = d["split"] == split
        print(
            split,
            m.sum(),
            len(np.unique(d["grp"][m])),
            d["proxy"][m].sum(),
            d["opposite"][m].sum(),
        )
    Path("data").mkdir(exist_ok=True)
    np.savez("data/index.npz", **d)
