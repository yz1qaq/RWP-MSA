"""Verify v2 against its metadata. Identify repeated v1 material without using predictions."""

from datasets_r2 import *


def main():
    verify("sims2")
    z = numeric(IN / "sims2/unaligned.pkl")
    old = readcache("sims")
    oldid = set(old["ids"])
    oldgrp = set(old["grp"])
    oldword = {norm(x) for x in old["text"] if norm(x)}
    with (IN / "sims2/meta.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    meta = {r["video_id"] + "$_$" + r["clip_id"]: r for r in rows}
    print("unique", len(meta), len(rows), flush=True)
    data = []
    issues = []
    notes = {}
    for sp in SPLITS:
        b = z[sp]
        ids = np.asarray(b["id"])
        print(sp, len(ids), len(set(ids)), len(set(ids) - set(meta)), flush=True)
        assert all(meta[k]["mode"] == sp for k in ids)
        grp = np.array([k.split("$_$")[0] for k in ids])
        text = np.asarray(b["raw_text"])
        eq = np.array([norm(t) == norm(meta[k]["text"]) for t, k in zip(text, ids)])
        print("text mismatches", int((~eq).sum()))
        good = np.ones(len(ids), bool)
        d = dict(ids=ids, text=text, grp=grp, source=grp, split=np.full(len(ids), sp))
        for k in ["", "_A", "_V", "_T"]:
            p = np.asarray(b["regression_labels" + k]).reshape(-1)
            m = np.array([float(meta[x]["label" + k]) for x in ids])
            i = np.flatnonzero(~np.isclose(m, p, atol=1e-6))
            if len(i):
                print("label mismatches", k, len(i), flush=True)
                issues.extend(
                    dict(
                        split=sp,
                        ordinal=int(j),
                        column="label" + k,
                        meta=m[j],
                        processed=p[j],
                    )
                    for j in i
                )
            good[i] = False
            d["human" + k[-1] if k else "reg"] = p
        d.update(
            exact=good,
            reused_id=np.array([k in oldid for k in ids]),
            reused_group=np.array([g in oldgrp for g in grp]),
            reused_text=np.array([norm(t) in oldword for t in text]),
        )
        d["new"] = (~d["reused_id"]) & (~d["reused_group"]) & (~d["reused_text"])
        supports = {}
        for k, name in (("a", "audio"), ("v", "vision")):
            lens = np.asarray(b[name + "_lengths"])
            d[k] = statseq(b[name], lens)
            supports[k] = dict(
                missing=int((lens == 0).sum()),
                overlong=int((lens > b[name].shape[1]).sum()),
                zero_vector=int((np.max(abs(d[k]), axis=1) == 0).sum()),
            )
        notes[sp] = dict(
            n=len(ids),
            mismatch_text=int((~eq).sum()),
            unequal_label=int((~good).sum()),
            supports=supports,
            **{
                k: int(d[k].sum())
                for k in ["reused_id", "reused_group", "reused_text", "new"]
            }
        )
        print(sp, notes[sp])
        data.append(d)
    d = stack(data)
    assert len(meta) == len(d["ids"]) == len(set(d["ids"]))
    print(
        "all groups",
        len(set(d["grp"])),
        len(set(d["grp"][d["new"]])),
        len(oldid - set(d["ids"])),
        flush=True,
    )
    audit_data(
        "sims2",
        d,
        dict(
            audit=notes,
            discrepancies=issues,
            release_rows=len(rows),
            unique_new_sources=len(set(d["grp"][d["new"]])),
        ),
    )


if __name__ == "__main__":
    main()
