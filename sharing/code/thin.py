"""Check whether a narrow, strided BF16 head matches all archived output labels, including ties."""

import torch
import torch.nn.functional as F
from matched import Match
from nativekit import arr


class Lite(Match):
    def __init__(self, vl, h, cols=512, labels=None, bs=16):
        self.size = cols
        self.labelslots = [0, 1, 2]
        super().__init__(vl, h, None, labels, bs)

    def fhead(self, q, m):
        inp = self.norm(q)
        weight = F.pad(self.E, (0, 0, 0, m - len(self.E)))
        # Stride is the sequence length, as in the last token of a noncontiguous prefill.
        L = int(self.length.max())
        a = inp.new_empty((self.bs, L, inp.shape[1]))
        pieces = []
        for j in range(0, len(inp), self.bs):
            z = inp[j : j + self.bs]
            n = len(z)
            seq = int(self.length[j : j + self.bs].max())
            t = (
                a.flatten()
                .narrow(0, 0, n * seq * inp.shape[1])
                .view(n, seq, inp.shape[1])
            )
            t[:, -1] = z
            pieces.append(F.linear(t[:, -1:], weight)[:, 0, :3].contiguous())
        return arr(torch.cat(pieces).float())

    def score(self, q):
        return self.fhead(q, self.size)
