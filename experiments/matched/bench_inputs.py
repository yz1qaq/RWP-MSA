"""Freeze 24 uniformly spaced complete test items per English corpus. No measurement uses outcome labels."""

from base3 import *
import tarfile, zipfile
from contextlib import closing


def samples(key):
    z = load(ofile(key, "meta"))
    select = np.linspace(0, len(z["idx"]) - 1, 24, dtype=int)
    indices = z["idx"][select]
    if key == "crema":
        cache = load(K3 / "crema.npz")
    else:
        cache = readcache(key)
    ids = cache["ids"][indices]
    return select, ids


def prepare(key):
    sel, ids = samples(key)
    dest = K3 / "bench" / key
    dest.mkdir(parents=True, exist_ok=True)
    manifest = []

    def put(name, raw):
        i = ids.tolist().index(name)
        loc = dest / (str(i) + ".media")
        if not loc.exists():
            loc.write_bytes(raw)
        assert loc.read_bytes() == raw
        manifest.append(dict(batch=int(i), local_index=int(sel[i]), sha256=sha(loc)))

    if key == "crema":
        with zipfile.ZipFile(R3 / "inputs/crema/CREMA-D.zip") as f:
            for p in f.infolist():
                if p.filename.endswith(".flv") and Path(p.filename).stem in ids:
                    put(Path(p.filename).stem, f.read(p))
    else:
        assert key == "meld"
        with tarfile.open(
            IN / "meld/MELD.Raw.tar.gz", mode="r|*", bufsize=2**20
        ) as outer:
            for member in outer:
                fn = Path(member.name).name
                if (
                    not member.isfile()
                    or "test" not in fn.lower()
                    or not fn.endswith((".tar.gz", ".tgz"))
                ):
                    continue
                print("read", fn, flush=True)
                with closing(outer.extractfile(member)) as b, tarfile.open(
                    fileobj=b, mode="r|*", bufsize=2**18
                ) as clips:
                    for item in clips:
                        if not item.name.endswith(".mp4"):
                            continue
                        name = "test/" + Path(item.name).stem
                        if name in ids:
                            with closing(clips.extractfile(item)) as f:
                                put(name, f.read())
                if len(manifest) == 24:
                    break
    assert len(manifest) == len(ids) == len(set(v["batch"] for v in manifest))
    dump(dest / "manifest.json", sorted(manifest, key=lambda v: v["batch"]))
    print(key, len(manifest), "verified", flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        prepare(key)
