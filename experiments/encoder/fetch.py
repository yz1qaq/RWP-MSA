"""Check local files against the published input manifest."""

import hashlib


def check(p, row):
    if not p.exists() or p.stat().st_size != row["size"]:
        return False
    d = row["digest"]
    h = (
        hashlib.sha256()
        if len(d) == 64
        else hashlib.sha1(("blob %d\0" % row["size"]).encode())
    )
    with p.open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest() == d
