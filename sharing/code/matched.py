"""Choose arithmetic path solely from the unedited residual, never from targets or candidate updates."""

import numpy as np
import torch
import torch.nn.functional as F
from nativekit import Replay, arr, asdev, digest, watch


class Match(Replay):
    def __init__(self, vl, h, vocab=None, labels=None, bs=16):
        super().__init__(vl, h, vocab, labels, bs)
        self.cols = [32, 256]
        self.kind = None
        self._select()
        self.y = self.score(self.q)
        assert np.array_equal(self.y, h["y"]), watch(self.y, h["y"])

    def _select(self):
        losses = torch.stack(
            [((self.p + self.down(shape)) != self.q).sum(1) for shape in self.cols]
        )
        ok = losses.min(0).values == 0
        candidates = arr(losses.argmin(0))
        if not ok.all():
            raise ValueError("No arithmetic path: " + str(int((~ok).sum())))
        self.kind = candidates
        self.work = []
        for j, rows in enumerate(self.cols):
            ix = np.flatnonzero(self.kind == j)
            if not len(ix):
                continue
            n = len(ix)
            step = 512 if rows == 32 else rows
            a = self.a[asdev(ix)]
            pad = (-n) % step
            a = F.pad(a, (0, 0, 0, pad))
            self.work.append((asdev(ix), a, step, n))
        assert torch.equal(self.p + self.proj(), self.q)

    def proj(self):
        out = torch.empty_like(self.p)
        for ix, a, step, n in self.work:
            tmp = torch.cat([F.linear(t, self.w) for t in a.split(step)])
            out.index_copy_(0, ix, tmp[:n])
        return out

    def score(self, q):
        if self.vocab is None:
            return self.out(q, "labels")
        return self.stride_head(q, True, False)[0]

    def run(self, cols=None, installed=None):
        self.load(cols, installed)
        return self.score(self.p + self.proj())

    def stride_head(self, q, full=False, do_digest=True):
        z = self.norm(q)
        res = []
        dx = []
        for j in range(0, len(z), self.bs):
            t = z[j : j + self.bs]
            seq = int(self.length[j : j + self.bs].max())
            a = t.new_empty((len(t), seq, len(t[0])))
            a[:, -1] = t
            l = F.linear(a[:, -1:], self.vocab if full else self.E)[:, 0]
            if full and do_digest:
                dx.append(digest(l))
            if full:
                l = l[:, self.labels]
            res.append(l)
        return arr(torch.cat(res).float()), np.array(dx)
