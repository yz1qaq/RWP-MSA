"""Private run paths and utilities. The driver sets ROOT for each run."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["ROOT"])
OUT = ROOT / "results"
P = ROOT / "private"
DR = ROOT / "derived"
B = np.array(
    [
        [-1 / np.sqrt(2), -1 / np.sqrt(6)],
        [0.0, 2 / np.sqrt(6)],
        [1 / np.sqrt(2), -1 / np.sqrt(6)],
    ]
)


def load(f):
    with np.load(f, allow_pickle=False) as z:
        return dict(z)


def filehash(f):
    h = hashlib.sha256()
    with open(f, "rb") as a:
        for chunk in iter(lambda: a.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def put(f, **kw):
    f = Path(f)
    f.parent.mkdir(exist_ok=True, parents=True)
    tt = f.with_suffix(".tmp" + str(os.getpid()))
    with tt.open("wb") as a:
        np.savez(a, **kw)
    tt.replace(f)


def encode(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(str(type(o)))


def save(f, d):
    f = Path(f)
    f.parent.mkdir(exist_ok=True, parents=True)
    t = f.with_suffix(".tmp" + str(os.getpid()))
    t.write_text(
        json.dumps(d, default=encode, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    t.replace(f)


def table(f, rows):
    f = Path(f)
    f.parent.mkdir(exist_ok=True, parents=True)
    tmp = f.with_suffix(".tmp" + str(os.getpid()))
    with tmp.open("w", newline="") as a:
        h = csv.DictWriter(
            a, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        h.writeheader()
        h.writerows(rows)
    tmp.replace(f)


def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))
