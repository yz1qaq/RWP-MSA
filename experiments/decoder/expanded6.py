"""Mechanism follow-up. R5 projections and number of units are separate factors."""

import torch
from safetensors.torch import load_file
import numpy as np
from inputs6 import OLD, ROOT, read, sha, dump, legacy, save, SPLITS
import q6
from q6 import start, finish, installed, batches, sync
from offtask6 import read_z, for_batch, batch_forward, compare_states, put, rollback

ARMS = [
    "original12",
    "orthogonal12",
    "silent14",
    "constant14",
    "subtract14",
    "reverse14",
]


def verify_inputs(name, files):
    folder = OLD / "patches/centering" / name
    metadata = read(folder / "locked.json")
    digests = metadata["patches"]
    assert not metadata["autograd"] and set(digests) == set(ARMS + ["pretrained"])
    arms = {}
    for arm in digests:
        p = folder / (arm + ".safetensors")
        assert sha(p) == files[p.relative_to(OLD).as_posix()] == digests[arm]
        x = load_file(str(p), device="cpu")
        assert len(x["slots"]) == (14 if arm == "pretrained" else int(arm[-2:]))
        arms[arm] = x
    o = arms["pretrained"]
    assert len(set(o["slots"].tolist())) == 14
    base = arms["original12"]
    proj = arms["orthogonal12"]
    corr = arms["subtract14"]
    for arm in ARMS:
        x = arms[arm]
        n = len(x["slots"])
        assert torch.equal(x["slots"], o["slots"][:n])
        assert set(x) == set(base)
        for k in x:
            assert x[k].dtype == base[k].dtype
            if k != "down" or arm == "original12":
                assert torch.equal(x[k][:12], base[k])
            else:
                assert torch.equal(x[k][:12], proj[k])
            if n == 14:
                last = x[k][-2:]
                ref = corr[k][-2:]
                if k == "down" and arm == "silent14":
                    assert (
                        torch.count_nonzero(last) == 0 and torch.count_nonzero(ref) > 0
                    )
                elif k == "gate" and arm == "constant14":
                    assert not torch.equal(last, ref)
                elif k == "down" and arm == "reverse14":
                    assert torch.equal(last, -ref)
                else:
                    assert torch.equal(last, ref)
        assert not torch.count_nonzero(x["bias"]) and not torch.count_nonzero(
            x["up_bias"]
        )
    assert not torch.equal(base["down"], proj["down"])
    return arms, digests


def evaluate(net, lang, d):
    z = read_z(lang)
    n = len(z["gold"])
    weight = net.lm_head.weight
    bundle = {}
    seen = np.zeros(n, dtype="i2")
    order = batches(z["lengths"] - 1)
    for j, ids in enumerate(order):
        x, mask, where, loc, truth = for_batch(z, ids)
        assert np.unique(loc).size == len(loc) and not seen[loc].any()
        seen[loc] += 1
        base = batch_forward(net, x, mask, where)
        for tag, arms in d.items():
            for key in ARMS:
                with installed(net, "bf16", arms, key):
                    active = batch_forward(net, x, mask, where)
                y = compare_states(base, active, truth, weight)
                put(bundle, tag + "_" + key, loc, n, y)
        back = rollback(base, batch_forward(net, x, mask, where), weight)
        assert all(not v.any() for v in back.values())
        if j % 5 == 0 or j == len(order) - 1:
            print(lang, j + 1, len(order), int(seen.sum()), sync(), flush=True)
    assert (seen == 1).all()
    records = {}
    run = ROOT / "arrays/controls"
    run.mkdir(exist_ok=True)
    for name, r in bundle.items():
        p = run / (name + ".npz")
        save(p, **r)
        records[name] = dict(positions=n, sha256=sha(p))
        print(name, int((r["base"] != r["edit"]).sum()), n, flush=True)
    return records


@torch.inference_mode()
def run():
    # This separate process also installs the four other R5 variants.
    # Isolate its width map from the unchanged two-arm protocol.
    q6.SIZE = {arm: int(arm[-2:]) for arm in ARMS}
    files = legacy()
    patches = {}
    digests = {}
    for tag in SPLITS:
        patches[tag], digests[tag] = verify_inputs(tag, files)
    print("21 digests and all arm identities checked", flush=True)
    net, metadata = start()
    out = {}
    for lang in ["zh", "en"]:
        out.update(
            evaluate(net, lang, {k: p for k, p in patches.items() if SPLITS[k] == lang})
        )
    finish(net, metadata)
    dump(
        ROOT / "checks/controls.json",
        dict(metadata=metadata, patches=digests, outputs=out),
    )


if __name__ == "__main__":
    run()
