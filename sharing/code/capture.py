"""Extra frozen observations, same Q1 loader/BS. No change to the language model."""

import functools
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from native import Runner, atomic, pack, rows

root = Path(os.environ["ROOT"])


@torch.inference_mode()
def main(modes):
    r = Runner()
    raw = r.image
    for mode in modes:
        dest = root / "private" / mode
        dest.mkdir(exist_ok=True)
        r.image = raw
        obs = {}
        hooks = []
        if mode == "bridge":

            def save(key, mod, x):
                obs[key] = x[0][:, -1].detach().contiguous()

            for key, mod in [
                ("a2", r.net.layers[-2].mlp.down_proj),
                ("q2", r.net.layers[-1].input_layernorm),
            ]:
                hooks.append(
                    mod.register_forward_pre_hook(functools.partial(save, key))
                )
            atomic(dest / "meta.npz", D=pack(r.net.layers[-2].mlp.down_proj.weight))
        else:
            raise ValueError(mode)
        for sp in ["valid", "test", "train"]:
            folder = dest / sp
            folder.mkdir(exist_ok=True)
            data, bs = rows(sp)
            start = time.time()
            for b, idx in enumerate(bs):
                target = folder / ("%05d.npz" % idx[0])
                if target.is_file():
                    assert np.array_equal(np.load(target)["idx"], idx)
                    continue
                line = r.capture(data, idx, "joint", False)
                base = np.load(Path("caches/joint") / sp / target.name)
                assert np.array_equal(line["len"], base["len"]) and np.array_equal(
                    line["idx"], base["idx"]
                )
                if mode == "bridge":
                    line.update(
                        p=pack(r.obs["p"]), **{k: pack(v) for k, v in obs.items()}
                    )
                    line["a_diff"] = np.count_nonzero(pack(r.obs["a"]) != base["a"])
                    line["q_diff"] = np.count_nonzero(pack(r.obs["q"]) != base["q"])
                    line["y_diff"] = np.count_nonzero(line["y"] != base["y"])
                assert np.isfinite(line["y"]).all()
                atomic(target, **line)
                if b % 50 == 0 or b + 1 == len(bs):
                    print(
                        mode,
                        sp,
                        b + 1,
                        len(bs),
                        "elapsed",
                        round(time.time() - start, 1),
                        "changed",
                        line.get("a_diff"),
                        line.get("y_diff"),
                    )
        for h in hooks:
            h.remove()


if __name__ == "__main__":
    main(sys.argv[1:])
