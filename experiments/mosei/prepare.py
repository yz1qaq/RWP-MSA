"""MMSA protocol-4 reader. Large ndarrays reference a read-only mapping on the server.
No arbitrary pickle globals, no materialization of 13 GB of arrays in RAM.
"""

from pathlib import Path
import sys, pickle, mmap, struct

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "extensions"))
from ext import *

digest = "ad8b23d50557045e7d47959ce6c5b955d8d983f2979c7d9b7b9226f6dd6fec1f"


class ArrayRecord:
    def __setstate__(self, state):
        if len(state) == 5:
            _, shape, dtype, fortran, buf = state
        else:
            shape, dtype, fortran, buf = state
        assert isinstance(dtype, np.dtype)
        if dtype.hasobject:
            self.value = np.asarray(buf, dtype=object).reshape(
                shape, order="F" if fortran else "C"
            )
        else:
            self.value = np.frombuffer(buf, dtype=dtype).reshape(
                shape, order="F" if fortran else "C"
            )

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.value, dtype=dtype)


def reconstruct(*args):
    return ArrayRecord()


class Mapped(pickle._Unpickler):
    dispatch = pickle._Unpickler.dispatch.copy()

    def __init__(self, mm):
        self.mm = mm
        super().__init__(mm)

    def find_class(self, module, name):
        if (
            module in ("numpy.core.multiarray", "numpy._core.multiarray")
            and name == "_reconstruct"
        ):
            return reconstruct
        if (
            module in ("numpy.core.multiarray", "numpy._core.multiarray")
            and name == "scalar"
        ):
            return np.core.multiarray.scalar
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if (
            module in ("numpy.core.numeric", "numpy._core.numeric")
            and name == "_frombuffer"
        ):
            return np.core.numeric._frombuffer
        raise ValueError((module, name))

    def read_block(self, n):
        if n < 2**20:
            return self.read(n)
        frm = self._unframer.current_frame
        if frm is not None:
            assert frm.tell() == len(frm.getbuffer())
            self._unframer.current_frame = None
        off = self.mm.tell()
        self.mm.seek(off + n)
        return memoryview(self.mm)[off : off + n]

    def bytes4(self):
        self.append(self.read_block(struct.unpack("<I", self.read(4))[0]))

    def bytes8(self):
        self.append(self.read_block(struct.unpack("<Q", self.read(8))[0]))

    dispatch[pickle.BINBYTES[0]] = bytes4
    dispatch[pickle.BINBYTES8[0]] = bytes8
    dispatch[pickle.BYTEARRAY8[0]] = bytes8


def openpack(p):
    with p.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        return Mapped(mm).load()


def check_loader():
    original = avdata("mosi")["train"]
    other = openpack(D / "mosi.pkl")["train"]
    assert original.keys() == other.keys()
    for k in original:
        a = np.asarray(original[k])
        b = np.asarray(other[k])
        assert a.shape == b.shape, (k, a.shape, b.shape)
        if a.dtype.kind in "fi":
            assert np.array_equal(a, b, equal_nan=True), k
        else:
            assert np.array_equal(a, b), k
    print("Reader agrees on MOSI train fields", len(other), flush=True)


def main(final):
    EMO.mkdir(exist_ok=True, parents=True)
    if final:
        gatecheck("mosei", "test")
    p = MO / "input" / "mosei.pkl"
    rec = EMO / "verified.json"
    assert p.stat().st_size == 13652131313
    if not rec.exists() or read(rec)["mtime_ns"] != p.stat().st_mtime_ns:
        assert sha(p) == digest
        dump(rec, dict(mtime_ns=p.stat().st_mtime_ns, digest=digest))
    assert read(rec)["digest"] == digest
    print("MMSA checksum verified", digest, flush=True)
    data = openpack(p)
    print("mapped keys", list(data["train"].keys()), flush=True)
    for sp in (["test"] if final else ["train", "valid"]):
        v = data[sp]
        reg = np.asarray(v["regression_labels"]).reshape(-1)
        text = np.asarray(v["raw_text"], dtype="U")
        ids = np.asarray(v["id"], dtype="U")
        assert len(reg) == {"train": 16326, "valid": 1871, "test": 4659}[sp]
        assert np.isfinite(reg).all() and len(text) == len(reg) == len(ids)
        assert len(set(ids)) == len(ids) and all("$_$" in k for k in ids)
        fields = {}
        meta = {}
        for key, name in [("audio", "a"), ("vision", "v")]:
            arr = np.asarray(v[key])
            lens = np.asarray(v[key + "_lengths"]).reshape(-1)
            fields[name] = statseq(arr, lens)
            meta[key] = dict(
                shape=arr.shape,
                n_empty=int((lens <= 0).sum()),
                frame_min=int(lens.min()),
                frame_max=int(lens.max()),
            )
        grp = np.array([i.split("$_$")[0] for i in ids], dtype="U")
        assert len(set(grp)) < len(grp)
        np.savez_compressed(
            split_path("mosei", sp), ids=ids, reg=reg, text=text, grp=grp, **fields
        )
        detail = dict(
            n=len(text),
            groups=len(set(grp)),
            blank=sum(not x.strip() for x in text),
            counts3=np.bincount(np.sign(reg).astype(int) + 1),
            counts2=np.bincount((reg[reg != 0] > 0).astype(int)),
            features=meta,
        )
        if "classification_labels" in v:
            detail["labels_differ_from_sign"] = int(
                np.sum(
                    np.sign(reg) + 1
                    != np.asarray(v["classification_labels"]).reshape(-1)
                )
            )
        if sp != "train":
            earlier = ["train", "valid"] if final else ["train"]
            previous = [ext_data("mosei", s, 3) for s in earlier]
            detail["prior_groups_overlap"] = len(
                set(grp) & set(np.concatenate([i["grp"] for i in previous]))
            )
            norm = lambda s: "".join(s.lower().split())
            seen = {norm(x) for i in previous for x in i["text"]}
            detail["text_overlap"] = sum(norm(x) in seen for x in text)
        dump(R / f"mosei_audit_{sp}.json", detail)
        print(sp, detail, flush=True)


if __name__ == "__main__":
    if "--reader-check" in sys.argv:
        check_loader()
    else:
        main("--final" in sys.argv)
