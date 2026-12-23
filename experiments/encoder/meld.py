"""MELD raw clips. The nested tar streams never extract file paths to disk."""

from study import *

study_host()
import av, torch, tarfile, io, math, itertools, concurrent.futures as cf
from PIL import Image
from image_encoder import checked, dino
from common import seed as init
from transformers import WavLMModel
from fetch import check as verify
from contextlib import closing

av.logging.set_level(av.logging.ERROR)
raw = IN / "meld/MELD.Raw.tar.gz"


def speech():
    checked("wavlm")
    m, info = WavLMModel.from_pretrained(
        IN / "wavlm",
        local_files_only=True,
        output_loading_info=True,
        weights_only=True,
        attn_implementation="eager",
    )
    print("WavLM", info["missing_keys"][:5], info["unexpected_keys"][:5], flush=True)
    assert not info["missing_keys"] and not info["mismatched_keys"]
    m.eval().requires_grad_(False).cuda()

    @torch.inference_mode()
    def forward(samples):
        # Individual length-based buckets also fix group-norm padding across different test batches.
        results = np.zeros((len(samples), 768), "f4")
        buckets = collections.defaultdict(list)
        for i, s in enumerate(samples):
            buckets[math.ceil(len(s) / 8000) * 8000].append(i)
        for width, indices in sorted(buckets.items()):
            for off in range(0, len(indices), 24):
                ix = indices[off : off + 24]
                values = np.zeros((len(ix), width), "f4")
                mask = np.zeros_like(values, dtype="i8")
                for j, i in enumerate(ix):
                    s = samples[i]
                    values[j, : len(s)] = s
                    mask[j, : len(s)] = 1
                pad = torch.from_numpy(mask).cuda()
                h = m(
                    torch.from_numpy(values).cuda(), attention_mask=pad
                ).last_hidden_state
                active = m._get_feature_vector_attention_mask(h.shape[1], pad)
                lens = m._get_feat_extract_output_lengths(pad.sum(1))
                assert torch.equal(lens, active.sum(1)) and (lens > 0).all()
                results[ix] = (
                    ((h * active.unsqueeze(-1)).sum(1) / lens[:, None]).cpu().numpy()
                )
        assert np.isfinite(results).all()
        return results

    return forward


def decode(rawbytes):
    sound = []
    frames = []
    ex = {}
    try:
        resample = av.audio.resampler.AudioResampler(
            format="flt", layout="mono", rate=16000
        )
        with av.open(
            io.BytesIO(rawbytes),
            format="mp4",
            options={"protocol_whitelist": "file,pipe"},
        ) as c:
            st = c.streams.audio[0]
            st.thread_count = 1
            for frame in c.decode(st):
                for z in resample.resample(frame):
                    sound.append(z.to_ndarray().reshape(-1))
            for z in resample.resample(None):
                sound.append(z.to_ndarray().reshape(-1))
        signal = np.concatenate(sound)
        assert len(signal) >= 400 and np.isfinite(signal).all()
        ex["audio_samples"] = len(signal)
        start = max(0, (len(signal) - 128000) // 2)
        signal = signal[start : start + 128000]
    except (
        av.error.FFmpegError,
        ValueError,
        IndexError,
        AssertionError,
        OverflowError,
    ) as e:
        return None, None, dict(error="audio_" + type(e).__name__)
    try:
        with av.open(
            io.BytesIO(rawbytes),
            format="mp4",
            options={"protocol_whitelist": "file,pipe"},
        ) as c:
            st = c.streams.video[0]
            st.thread_count = 1
            # Keep only a small, fixed-resolution thumbnail of each decoded frame before temporal sampling.
            for f in c.decode(st):
                assert 0 < f.width * f.height < 25000000
                if len(frames) >= 2400:
                    raise ValueError("unexpected duration")
                w, h = f.width, f.height
                scale = 256 / min(w, h)
                w1, h1 = round(w * scale), round(h * scale)
                frames.append(
                    f.reformat(width=w1, height=h1, format="rgb24").to_image()
                )
        assert frames
        ex["frames"] = len(frames)
        chosen = np.floor(
            (np.arange(min(6, len(frames))) + 0.5) * len(frames) / min(6, len(frames))
        ).astype(int)
        return signal, [frames[i] for i in chosen], ex
    except (
        av.error.FFmpegError,
        ValueError,
        IndexError,
        AssertionError,
        OverflowError,
    ) as e:
        return None, None, dict(error="video_" + type(e).__name__)


def annotations():
    checked("csv")
    rows = []
    for sp in SPLITS:
        label = "dev" if sp == "valid" else sp
        with (IN / "csv" / (label + "_sent_emo.csv")).open(encoding="utf-8-sig") as f:
            for q in csv.DictReader(f):
                dia = sp + "/dia" + str(int(q["Dialogue_ID"]))
                rows.append(
                    dict(
                        ids=dia + "_utt" + str(int(q["Utterance_ID"])),
                        split=sp,
                        grp=dia,
                        source=str(q["Season"]) + "-" + str(q["Episode"]),
                        text=q["Utterance"],
                        reg=dict(negative=-1, positive=1, neutral=0)[q["Sentiment"]],
                    )
                )
    assert len(rows) == len(set(q["ids"] for q in rows)) == 13708
    return {k: np.asarray([q[k] for q in rows]) for k in rows[0]}


def records(d):
    wanted = {k: i for i, k in enumerate(d["ids"])}
    assert raw.stat().st_size == next(
        q["size"] for q in read(Q / "files.json") if q["group"] == "meld"
    )
    # fetch.py already verified the SHA256 of the entire archive after concatenation.
    seen = set()
    extra = collections.Counter()
    with tarfile.open(raw, mode="r|*", bufsize=2**20) as outer:
        for member in outer:
            if not member.isfile() or not member.name.endswith((".tar.gz", ".tgz")):
                continue
            name = Path(member.name).name
            sp = (
                "train"
                if "train" in name
                else (
                    "test"
                    if "test" in name
                    else "valid" if any(k in name for k in ["dev", "val"]) else None
                )
            )
            print("nested", name, sp, member.size, flush=True)
            if not sp:
                continue
            with closing(outer.extractfile(member)) as buf, tarfile.open(
                fileobj=buf, mode="r|*", bufsize=2**18
            ) as clips:
                for item in clips:
                    if not item.isfile() or not item.name.endswith(".mp4"):
                        continue
                    k = sp + "/" + Path(item.name).stem
                    if k not in wanted:
                        extra[sp] += 1
                        continue
                    assert k not in seen and item.size < 200000000
                    seen.add(k)
                    with closing(clips.extractfile(item)) as clip:
                        yield wanted[k], clip.read()
    print(
        "clip count",
        len(seen),
        "not in csv",
        dict(extra),
        "missing",
        len(set(wanted) - seen),
        flush=True,
    )
    assert all(
        sum(s.startswith(sp + "/") for s in seen) > 0.95 * (d["split"] == sp).sum()
        for sp in SPLITS
    )
    dump(
        D / "inputs/meld_members.json",
        dict(
            seen=len(seen),
            extra=dict(extra),
            missing=sorted(wanted[k] for k in set(wanted) - seen),
        ),
    )


def aligned():
    init()
    data = annotations()
    vision = dino()
    audio = speech()
    cache = C / "meld_batches"
    cache.mkdir(exist_ok=True)
    it = records(data)
    chunks = []
    t0 = time.time()

    def batch(q):
        entries = list(itertools.islice(it, 48))
        return [(i, q.submit(decode, b)) for i, b in entries]

    with cf.ThreadPoolExecutor(3) as pool:
        seq = 0
        while True:
            entries = list(itertools.islice(it, 48))
            if not entries:
                break
            tag = cache / f"{seq:04d}.npz"
            chunks.append(tag)
            ids = [k for k, _ in entries]
            if tag.exists():
                assert np.array_equal(load(tag)["index"], ids)
            else:
                pending = [pool.submit(decode, b) for _, b in entries]
                a = np.zeros((len(ids), 768), "f4")
                v = np.zeros((len(ids), 384), "f4")
                keep = []
                errors = []
                meta = []
                samples = []
                stills = []
                lens = []
                for j, f in enumerate(pending):
                    s, p, m = f.result()
                    errors.append(m.get("error", ""))
                    meta.append((m.get("audio_samples", 0), m.get("frames", 0)))
                    if s is None:
                        continue
                    samples.append(s)
                    stills.extend(p)
                    lens.append(len(p))
                    keep.append(j)
                if keep:
                    h = np.concatenate(
                        [vision(stills[r : r + 64]) for r in range(0, len(stills), 64)]
                    )
                    v[keep] = np.stack(
                        [x.mean(0) for x in np.split(h, np.cumsum(lens)[:-1])]
                    )
                    a[keep] = audio(samples)
                save(
                    tag,
                    index=ids,
                    a=a,
                    v=v,
                    error=np.asarray(errors),
                    sizes=np.asarray(meta),
                )
            if seq % 10 == 0:
                print("batch", seq, "seconds", round(time.time() - t0), flush=True)
            seq += 1
    n = len(data["ids"])
    av_ok = np.zeros(n, bool)
    lengths = np.zeros((n, 2), int)
    a = np.zeros((n, 768), "f4")
    v = np.zeros((n, 384), "f4")
    errs = np.full(n, "missing", dtype="U60")
    for p in chunks:
        q = load(p)
        idx = q["index"]
        a[idx] = q["a"]
        v[idx] = q["v"]
        lengths[idx] = q["sizes"]
        errs[idx] = q["error"]
        av_ok[idx] = q["error"] == ""
    data.update(a=a, v=v, complete=av_ok)
    info = {
        sp: dict(
            n=int((data["split"] == sp).sum()),
            complete=int((av_ok & (data["split"] == sp)).sum()),
            truncated=int(((lengths[:, 0] > 128000) & (data["split"] == sp)).sum()),
            errors=dict(collections.Counter(errs[(~av_ok) & (data["split"] == sp)])),
        )
        for sp in SPLITS
    }
    print("coverage", info, flush=True)
    save(D / "inputs/meld_quality.npz", complete=av_ok, lengths=lengths, errors=errs)
    audit_data("meld", data, info)


if __name__ == "__main__":
    aligned()
