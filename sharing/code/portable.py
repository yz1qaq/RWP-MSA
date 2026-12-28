"""Replay preserving the original batch at split boundaries. Never group test rows into new forward batches."""

import numpy as np
import torch
import torch.nn.functional as F
from nativekit import arr
from thin import Lite


class Portable(Lite):
    def _select(self):
        self.extra = []
        avail = torch.ones(len(self.q), dtype=torch.bool, device=self.q.device)
        self.work = []
        self.kind = np.full(len(self.q), -1)
        for rows in [32, 256, 16, 64, 128]:
            if not avail.any():
                break
            ix = torch.where(avail)[0]
            a = self.a[ix]
            pad = (-len(a)) % rows
            val = torch.cat(
                [F.linear(t, self.w) for t in F.pad(a, (0, 0, 0, pad)).split(rows)]
            )[: len(a)]
            same = (self.p[ix] + val == self.q[ix]).all(1)
            take = ix[same]
            if not len(take):
                continue
            avail[take] = False
            self.kind[arr(take)] = rows
            k = rows
            n = len(take)
            blocks = F.pad(self.a[take], (0, 0, 0, (-n) % k))
            self.work.append((take, blocks, k, n))
        if avail.any():
            for i in sorted(set(arr(torch.where(avail)[0] // self.bs).tolist())):
                sl = slice(i * self.bs, min(len(self.q), (i + 1) * self.bs))
                L = int(self.length[sl].max())
                self.extra.append((sl, L))
        assert torch.equal(self.p + self.proj(), self.q), (
            "down mismatches",
            int(torch.count_nonzero(self.p + self.proj() != self.q)),
        )

    def proj(self):
        out = super().proj()
        for sl, L in self.extra:
            a = self.a[sl]
            z = a.new_zeros((len(a), L, a.size(1)))
            z[:, -1] = a
            out[sl] = F.linear(z, self.w)[:, -1]
        return out

    def score(self, q):
        if self.size == -1:
            return self.out(q, "labels")
        return super().score(q)


def stable(vl, h):
    errors = []
    for size in [3, 16, 32, 1024, -1]:
        try:
            return Portable(vl, h, size), f"checked_strided_{size}"
        except (AssertionError, ValueError) as e:
            errors.append(str(e)[:160])
    raise ValueError(errors)
