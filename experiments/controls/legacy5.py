"""Read the base mask-only SIMS-T-2 ledger. Reconstruct both class F1s and margin transitions."""

from lib5 import *


def run():
    path = ROOT / "results/native_base/test/simt2.npz"
    dev = load(path.parent.parent / "valid/simt2.npz")
    te = load(path)
    y = te["y"]
    assert len(y) == 457 and y.sum() == 121

    def get(d, k):
        return d["scores"][list(d["methods"]).index(k)].astype(float)

    def margin(z):
        return abs(z[:, 1] - z[:, 0])

    margins = margin(get(te, "external_R"))
    H = np.quantile(margin(get(dev, "external_R")), [0.25, 0.5, 0.75])
    x = pred(get(te, "external_R"))
    v = pred(get(te, "R"))
    assert (x != v).sum() == 11
    scores = []
    for name, z in [("external", x), ("internal", v)]:
        tn, fp, fn, tp = np.bincount(2 * y + z, minlength=4)
        f1p = 200 * tp / (2 * tp + fp + fn)
        f1n = 200 * tn / (2 * tn + fp + fn)
        scores.append(
            dict(
                condition=name,
                n=len(z),
                positive_true=y.sum(),
                positive_pred=z.sum(),
                TP=tp,
                TN=tn,
                FP=fp,
                FN=fn,
                pos_recall=100 * tp / (tp + fn),
                neg_recall=100 * tn / (tn + fp),
                positive_f1=f1p,
                negative_f1=f1n,
                macro_f1=0.5 * (f1n + f1p),
                acc=100 * (tp + tn) / len(z),
                sha256=sha(path),
            )
        )
    rows = []
    for g, a, b in itertools.product([0, 1], repeat=3):
        m = (y == g) & (x == a) & (v == b)
        ms = margins[m]
        rows.append(
            dict(
                truth=g,
                external=a,
                internal=b,
                n=m.sum(),
                lower_band=(ms <= H[0]).sum(),
                q1=H[0],
                q2=H[1],
                q3=H[2],
                median=np.median(ms) if len(ms) else "",
                largest=ms.max() if len(ms) else "",
            )
        )
    tab5("simt_classes", scores)
    tab5("simt_transitions", rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    run()
