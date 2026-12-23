"""Raw-input quality replication on the already archived MELD split. No labels enter extraction."""

from base3 import *
import meld
import concurrent.futures as cf, itertools


def quality(raw):
    x, frames, meta = meld.decode(raw)
    if x is None:
        return np.zeros(6), False
    grey = np.stack(
        [np.array(z.convert("L").resize((128, 128)), dtype="f4") for z in frames]
    )
    lap = (
        grey[:, :-2, 1:-1]
        + grey[:, 2:, 1:-1]
        + grey[:, 1:-1, :-2]
        + grey[:, 1:-1, 2:]
        - 4 * grey[:, 1:-1, 1:-1]
    )
    return (
        np.array(
            [
                meta["audio_samples"],
                meta["frames"],
                np.sqrt(np.mean(x * x)),
                lap.var((1, 2)).mean(),
                grey.mean(),
                abs(np.diff(grey, axis=0)).mean() if len(grey) > 1 else 0.0,
            ]
        ),
        True,
    )


def main():
    z = readcache("meld")
    old = load(D / "inputs/meld_quality.npz")
    assert np.array_equal(meld.annotations()["ids"], z["ids"])
    it = meld.records(z)
    store = K3 / "meld_q_batches"
    t0 = time.time()
    sizes = np.zeros((len(z["ids"]), 6))
    avail = np.zeros(len(sizes), bool)
    with cf.ThreadPoolExecutor(3) as pool:
        for k in itertools.count():
            pack = list(itertools.islice(it, 32))
            if not pack:
                break
            p = store / (str(k) + ".npz")
            indices = np.array([i for i, f in pack])
            if not p.exists():
                results = [pool.submit(quality, raw) for i, raw in pack]
                q, ok = zip(*(f.result() for f in results))
                save(p, index=indices, value=q, valid=ok)
            a = load(p)
            assert np.array_equal(indices, a["index"])
            sizes[indices] = a["value"]
            avail[indices] = a["valid"]
            if k % 32 == 0:
                print("progress", k * 32, round(time.time() - t0), flush=True)
    assert np.array_equal(avail, old["complete"]) and np.array_equal(
        avail, z["complete"]
    )
    assert np.array_equal(sizes[avail, :2], old["lengths"][avail])
    save(K3 / "meld_quality.npz", quality=sizes, complete=avail)
    print("verified", avail.sum(), flush=True)


if __name__ == "__main__":
    main()
