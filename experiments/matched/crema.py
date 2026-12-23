"""Digest-based sample selection. The archive's class/split directories are ignored.
Only compute label-free embeddings and quality covariates in this step.
"""

from study import *

study_host()
from pathlib import Path
import hashlib, zipfile, sys, concurrent.futures as cf, io, os, math

R = Path(os.environ["R"])
out = R / "cache"
origin = R / "inputs/crema/CREMA-D.zip"
# Derive scripts and the documented exclusions from the upstream revision.
manual = (R / "inputs/git/README.md").read_text()
phrases = {
    key: line
    for line, key in re.findall(r"(?m)^- ([^()\n]+?) \(([A-Z]{3})\)\.?\s*$", manual)
    if key in "IEO TIE IOM IWW TAI MTI IWL ITH DFA ITS TSI WSI".split()
}
bad = set(re.findall(r"(?m)^- (\d{4}_[A-Z_]+)\.flv - ", manual))
assert len(phrases) == 12 and len(bad) == 4


def check_item(name, raw, expected):
    fp = hashlib.sha256(raw).hexdigest()
    ptr = f"version https://git-lfs.github.com/spec/v1\noid sha256:{fp}\nsize {len(raw)}\n".encode()
    oid = hashlib.sha1(b"blob " + str(len(ptr)).encode() + b"\0" + ptr).hexdigest()
    return dict(id=name, n=len(raw), fp=fp, match=oid == expected, bad=name in bad)


def audit():
    spec = read(R / "protocol/downloads.json")[0]
    assert origin.stat().st_size == spec["size"] and sha(origin) == spec["digest"]
    f = read(R / "inputs/catalog/git.json")
    src = {
        Path(x["path"]).stem: x["sha"]
        for x in f["tree"]
        if x["path"].startswith("VideoFlash/") and x["path"].endswith(".flv")
    }
    with zipfile.ZipFile(origin) as a:
        records = []
        for p in a.infolist():
            if p.filename.endswith(".flv"):
                name = Path(p.filename).stem
                assert name in src and p.file_size < 60_000_000
                records.append(check_item(name, a.read(p), src[name]))
    ids = [q["id"] for q in records]
    assert len(ids) == len(set(ids))
    summary = dict(
        expected=len(src),
        found=len(records),
        official_match=sum(x["match"] for x in records),
        missing=len(set(src) - set(ids)),
        known_bad=sum(x["bad"] for x in records),
        duplicate_extra=len(records) - len(set(q["fp"] for q in records)),
    )
    print(summary, flush=True)
    dump(out / "crema_item_checks.json", sorted(records, key=lambda x: x["id"]))
    dump(R / "checks/crema_origin.json", summary)


def decode(raw):
    import av

    av.logging.set_level(av.logging.ERROR)
    audio = []
    frames = []
    try:
        resample = av.audio.resampler.AudioResampler(
            format="flt", layout="mono", rate=16000
        )
        with av.open(io.BytesIO(raw), format="flv") as c:
            st = c.streams.audio[0]
            st.thread_count = 1
            for frame in c.decode(st):
                for z in resample.resample(frame):
                    audio.append(z.to_ndarray().reshape(-1))
            for z in resample.resample(None):
                audio.append(z.to_ndarray().reshape(-1))
        x = np.concatenate(audio)
        if len(x) < 400 or np.max(abs(x)) < 1e-7 or not np.isfinite(x).all():
            return None, "audio"
        ns = len(x)
        start = max(0, (ns - 128000) // 2)
        x = x[start : start + 128000]
        with av.open(io.BytesIO(raw), format="flv") as c:
            st = c.streams.video[0]
            st.thread_count = 1
            for f in c.decode(st):
                if len(frames) >= 2400 or f.width * f.height > 25e6:
                    return None, "length"
                frames.append(f)
            if not frames:
                return None, "no_frames"
            take = np.floor(
                (np.arange(min(6, len(frames))) + 0.5)
                * len(frames)
                / min(6, len(frames))
            ).astype(int)
            ims = []
            for q in take:
                f = frames[q]
                s = 256 / min(f.width, f.height)
                ims.append(
                    f.reformat(
                        width=round(s * f.width),
                        height=round(s * f.height),
                        format="rgb24",
                    ).to_image()
                )
        grey = np.stack(
            [np.array(z.convert("L").resize((128, 128)), dtype="f4") for z in ims]
        )
        lap = (
            grey[:, :-2, 1:-1]
            + grey[:, 2:, 1:-1]
            + grey[:, 1:-1, :-2]
            + grey[:, 1:-1, 2:]
            - 4 * grey[:, 1:-1, 1:-1]
        )
        quality = [
            ns,
            len(frames),
            np.sqrt(np.mean(x * x)),
            lap.var((1, 2)).mean(),
            grey.mean(),
            abs(np.diff(grey, axis=0)).mean() if len(grey) > 1 else 0.0,
        ]
        return (x, ims, quality), ""
    except (av.error.FFmpegError, IndexError, ValueError, OverflowError) as e:
        return None, type(e).__name__


def embed():
    from meld import speech, init
    from image_encoder import dino

    init()
    vision = dino()
    sound = speech()
    info = read(out / "crema_item_checks.json")
    seen = set()
    ids = []
    for x in info:
        if x["match"] and not x["bad"] and x["fp"] not in seen:
            ids.append(x["id"])
            seen.add(x["fp"])
    assert len(ids) > 5000
    t0 = time.time()
    parts = []
    with zipfile.ZipFile(origin) as a, cf.ThreadPoolExecutor(2) as pool:
        index = {
            Path(p.filename).stem: p
            for p in a.infolist()
            if p.filename.endswith(".flv")
        }
        for off in range(0, len(ids), 40):
            s = ids[off : off + 40]
            p = out / "crema_batches" / f"{off:05}.npz"
            parts.append(p)
            if p.exists():
                assert np.array_equal(load(p)["ids"], s)
                continue
            jobs = [pool.submit(decode, a.read(index[k])) for k in s]
            A = np.zeros((len(s), 768), "f4")
            V = np.zeros((len(s), 384), "f4")
            Q = np.zeros((len(s), 6))
            errors = []
            stills = []
            sounds = []
            which = []
            lens = []
            for j, fut in enumerate(jobs):
                result, msg = fut.result()
                errors.append(msg)
                if result is None:
                    continue
                wav, ims, Q[j] = result
                which.append(j)
                sounds.append(wav)
                stills.extend(ims)
                lens.append(len(ims))
            if which:
                vv = np.concatenate(
                    [vision(stills[r : r + 64]) for r in range(0, len(stills), 64)]
                )
                V[which] = np.stack(
                    [y.mean(0) for y in np.split(vv, np.cumsum(lens)[:-1])]
                )
                A[which] = sound(sounds)
            save(p, ids=s, a=A, v=V, quality=Q, error=errors)
            if off % 400 == 0:
                print("extract", off, len(ids), round(time.time() - t0, 2), flush=True)
    chunks = [load(p) for p in parts]
    e = {k: np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
    assert np.array_equal(e["ids"], ids)
    ok = e["error"] == ""
    save(out / "crema_av.npz", **part(e, ok))
    print(
        "decoding",
        len(ids),
        int(ok.sum()),
        dict(collections.Counter(e["error"])),
        flush=True,
    )


def vote(x):
    v = [
        {"A": -1, "D": -1, "F": -1, "S": -1, "H": 1, "N": 0}.get(i, 9)
        for i in x.strip().split(":")
    ]
    return v[0] if len(set(v)) == 1 else 9


def split():
    z = load(out / "crema_av.npz")
    # Separate containers can encode identical speech or video. Select without reading ratings.
    ids = z["ids"]
    assert ids.tolist() == sorted(ids.tolist())
    sets = {key: set() for key in ("a", "v")}
    survivors = []
    collision = []
    for i in range(len(ids)):
        keys = {k: hashlib.sha256(z[k][i].tobytes()).hexdigest() for k in sets}
        repeated = [k for k in keys if keys[k] in sets[k]]
        if repeated:
            collision.append(dict(row=i, modalities=repeated))
        else:
            survivors.append(i)
        for k in sets:
            sets[k].add(keys[k])
    dump(out / "crema_decoded_duplicates.json", collision)
    assert len(collision) == 3 and sum("v" in x["modalities"] for x in collision) == 1
    raw_n = len(ids)
    z = part(z, survivors)
    with (R / "inputs/git/summaryTable.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    j = {x["FileName"]: x for x in rows}
    assert len(j) == len(rows)
    ids = z["ids"]
    assert all(i in j for i in ids)
    for name, key in zip(
        ["reg", "humanA", "humanV"], ["MultiModalVote", "VoiceVote", "FaceVote"]
    ):
        z[name] = np.array([vote(j[k][key]) for k in ids])
        z[name + "Tie"] = np.array([":" in j[k][key] for k in ids])
    keep = z["reg"] != 9
    z = part(z, keep)
    ids = z["ids"]
    speaker = np.array([int(k[:4]) for k in ids])
    script = np.array([k.split("_")[1] for k in ids])
    text = np.array([phrases[s] for s in script])
    speakers = sorted(
        set(speaker),
        key=lambda i: hashlib.sha256(("r3/crema/actor/" + str(i)).encode()).hexdigest(),
    )
    assert len(speakers) == 91
    train = np.isin(speaker, speakers[:60])
    z.update(
        group=factor(speaker),
        block=factor(speaker.astype("i8") * 100 + factor(script)),
        speaker=speaker,
        script=script,
        text=text,
        idx=np.arange(len(ids)),
        proxy=np.ones(len(ids), bool),
        split=np.where(train, "train", "test"),
        y=(z["reg"] + 1).astype(int),
    )
    assert not set(speaker[train]) & set(speaker[~train])
    assert not set(ids[train]) & set(ids[~train])
    overlap = len(set(text[train]) & set(text[~train]))
    assert overlap == 12
    joined = np.concatenate([z["a"], z["v"]], 1)
    assert len(np.unique(joined, axis=0)) == len(ids)
    audit = dict(
        decodable=raw_n,
        excluded_duplicate_audio=3,
        also_duplicate_visual=1,
        usable_audio_video=len(keep),
        no_unique_joint_valence=int((~keep).sum()),
        rows=len(ids),
        actors=len(speakers),
        overlapping_scripts=overlap,
        duplicate_feature_pairs=0,
        duplicate_actors=0,
        duplicate_files=0,
        blocks="actor by script",
        split_method="ascending SHA256 of r3/crema/actor/ plus decimal actor ID, first 60 train, last 31 held out",
    )
    for name, sel in [("train", train), ("test", ~train)]:
        audit[name] = dict(
            n=int(sel.sum()),
            speakers=len(set(speaker[sel])),
            scripts=len(set(script[sel])),
            identifier_digest=hashlib.sha256("\n".join(ids[sel]).encode()).hexdigest(),
        )
    save(out / "crema.npz", **z)
    dump(R / "checks/crema_split.json", audit)
    print(audit, flush=True)


if __name__ == "__main__":
    for task in sys.argv[1:]:
        {"audit": audit, "embed": embed, "split": split}[task]()
