"""Prepare the optional MVSA-Multiple text and image control on the compute host."""

from study import *

study_host()
import zipfile, io, hashlib, itertools
from PIL import Image, ImageOps
from image_encoder import dino, checked
from common import seed as init


def getx():
    check(("01b",))
    checked("mvsam")
    z = zipfile.ZipFile(IN / "mvsam/MVSA-multiple.zip")
    rows = z.read("MVSA/labelResultAll.txt").decode("utf-8-sig").splitlines()
    rows = [q.strip().split("\t") for q in rows[1:] if q.strip()]
    assert len(rows) == len({r[0] for r in rows}) == 19600
    lookup = {"positive": 1, "neutral": 0, "negative": -1}
    target = {
        int(k): np.array([[lookup[v] for v in w.split(",")] for w in labels], int)
        for k, *labels in rows
    }

    def majority(q):
        counts = np.bincount(q + 1, minlength=3)
        return int(counts.argmax()) - 1 if counts.max() > 1 else -9

    groups = {k: k for k in target}
    names = {}
    pixels = {}

    def find(k):
        while groups[k] != k:
            groups[k] = groups[groups[k]]
            k = groups[k]
        return k

    def connect(cache, key, k):
        a = find(cache.setdefault(key, k))
        b = find(k)
        groups[max(a, b)] = min(a, b)

    txt = {}
    errors = collections.Counter()
    fail = []
    cols = []
    idx = []
    buf = []
    imgids = []
    vis = []
    net = dino()

    def flush():
        if buf:
            x = net(buf)
            vis.extend(x)
            idx.extend(imgids)
            buf.clear()
            imgids.clear()

    for f in z.infolist():
        q = re.fullmatch(r"MVSA/data/([0-9]+)\.(txt|jpg)", f.filename)
        if not q:
            continue
        k = int(q[1])
        assert k in target
        b = z.read(f)
        if q[2] == "txt":
            try:
                s = b.decode("utf-8-sig")
            except UnicodeError:
                s = b.decode("cp1252", errors="replace")
                errors["decoded_cp1252"] += 1
            s = " ".join(s.replace("\x00", " ").split())
            txt[k] = s
            u = norm(s)
            if len(u) >= 4:
                connect(names, u, k)
        else:
            connect(pixels, hashlib.sha256(b).digest(), k)
            try:
                with Image.open(io.BytesIO(b)) as m:
                    if m.width * m.height > 45000000:
                        raise ValueError("oversize")
                    rgb = ImageOps.exif_transpose(m).convert("RGB")
                buf.append(rgb)
                imgids.append(k)
            except (
                OSError,
                SyntaxError,
                ValueError,
                Image.DecompressionBombError,
            ) as ex:
                errors[type(ex).__name__] += 1
                fail.append(k)
            if len(buf) == 48:
                flush()
                if len(idx) % 1200 == 0:
                    print("images", len(idx), flush=True)
    flush()
    assert set(target) == set(txt) == set(idx) | set(fail) and not set(idx) & set(fail)
    order = np.argsort(idx)
    keys = np.asarray(idx)[order]
    v = np.array(vis, dtype="f4")[order]
    tm = np.array([majority(target[k][:, 0]) for k in keys])
    vm = np.array([majority(target[k][:, 1]) for k in keys])
    valid = (tm != -9) & (vm != -9)
    opposite = valid & (tm * vm == -1)
    proxy = valid & ~opposite
    parts = np.array([seed("mvsam/" + str(find(k))) % 10 for k in keys])
    split = np.select([parts < 2, parts == 2], ["test", "valid"], default="train")
    grp = np.array([str(find(k)) for k in keys])
    assert all(
        not set(grp[split == a]) & set(grp[split == b])
        for a, b in itertools.combinations(SPLITS, 2)
    )
    # No proxy is constructed for conflicts or ties. The zero is a sentinel gated by the proxy bit.
    d = dict(
        text=np.array([txt[k] for k in keys]),
        a=np.empty((len(keys), 0), dtype="f4"),
        v=v,
        ids=keys.astype(str),
        source=grp,
        grp=grp,
        split=split,
        reg=np.where(proxy, np.sign(tm + vm), 0),
        proxy=proxy,
        opposite=opposite,
        humanT=tm,
        humanV=vm,
    )
    extra = dict(
        source=len(rows),
        image_fail=len(fail),
        decoder_counts=dict(errors),
        image_hashes=len(pixels),
        assignment="component",
        n_proxy=int(proxy.sum()),
        n_conflict=int(opposite.sum()),
        n_tied=int((~valid).sum()),
        counts={
            sp: [int(((split == sp) & q).sum()) for q in (proxy, opposite, ~valid)]
            for sp in SPLITS
        },
        note="The sign_counts field includes conflict and tie sentinels. Only rows with proxy=true enter fused accuracy.",
    )
    print(extra)
    save(C / "mvsam_exclusions.npz", ids=np.array(fail, int))
    audit_data("mvsam", d, extra)


if __name__ == "__main__":
    init()
    getx()
