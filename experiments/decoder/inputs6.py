"""Verify provenance and recreate unrelated probes from existing local source tables."""

import csv
from pathlib import Path
import hashlib
import json
import os
import random
import numpy as np

ROOT = Path(os.environ["R6"])
OLD = Path(os.environ["F"])
B = Path(os.environ["B"])
BASE = Path(os.environ["QWEN_ROOT"])

INPUT = {
    "en": "de0f64205b5e4bed9b66566b11806d9fb8a0356471816880c41eae381822a4a9",
    "zh": "dea8354080b7d26eff5da861e688cfcef3e58a47ce61c9612683f28592cd639d",
}
SPLITS = {"standard": "zh", "mosei": "en", "meld": "en"}
SIZE = {"original12": 12, "subtract14": 14}
SETTINGS = ("bf16", "fp32last")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for s in iter(lambda: f.read(4194304), b""):
            h.update(s)
    return h.hexdigest()


def dump(p, x):
    j = (
        json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
    if p.exists():
        assert p.read_text(encoding="utf8") == j, p
    else:
        with p.open("x", encoding="utf8") as f:
            f.write(j)


def save(file, **d):
    if file.exists():
        with np.load(file, allow_pickle=False) as z:
            assert set(z.files) == set(d)
            for k, v in d.items():
                assert z[k].dtype == v.dtype and np.array_equal(z[k], v), (file, k)
    else:
        tmp = file.with_suffix(".part")
        with tmp.open("xb") as f:
            np.savez_compressed(f, **d)
        tmp.rename(file)


def load(file):
    with np.load(file, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def legacy():
    if not (OLD / "SHA256SUMS").is_file():
        raise ValueError("Freeze the control outputs first")
    d = {line[66:]: line[:64] for line in (OLD / "SHA256SUMS").read_text().splitlines()}
    assert d and all(len(h) == 64 for h in d.values())
    return d


def check_inputs():
    import subprocess
    from transformers import AutoTokenizer

    m = legacy()
    paths = [
        "cache/qwen/model.json",
        "checks/qwen_rollback.json",
        "checks/centering_rollback.json",
        "checks/mosei_qwen_rollback.json",
        "checks/meld_qwen_rollback.json",
        "tables/prompt_decisions.csv",
        "tables/prompt_responses.csv",
        "tables/centering_native.csv",
        "code/qwen_cache5.py",
        "code/qwen_english5.py",
    ]
    for ds in SPLITS:
        for key in ["pretrained", *SIZE]:
            paths.append(f"patches/centering/{ds}/{key}.safetensors")
        paths.extend(
            [
                f"patches/centering/{ds}/locked.json",
                f"outputs/centering/{ds}/meta.npz",
                f"outputs/centering/{ds}/complete.json",
                f"cache/{'qwen' if ds == 'standard' else 'english/' + ds}/test.npz",
            ]
        )
        for key in SIZE:
            for precision in SETTINGS:
                paths.append(f"outputs/centering/{ds}/{key}/{precision}.npz")
        paths.append(f"tables/{'sims2' if ds == 'standard' else ds}/withdrawal.csv")
    for suf in ("P0/original", "P2/fixed", "P2/refit", "Grade/fixed", "Grade/refit"):
        for k in ("labels", "scores"):
            paths.append("outputs/prompts/" + suf + "/" + k + ".npz")
    records = {}
    for rel in paths:
        digest = sha(OLD / rel)
        assert m[rel] == digest, rel
        records[rel] = digest
    print("R5 files validated", len(records), flush=True)
    meta = read(OLD / "cache/qwen/model.json")
    for name, h in meta["checkpoint_files"].items():
        if name.endswith(".safetensors"):
            continue
        assert sha(BASE / name) == h, name
    t = AutoTokenizer.from_pretrained(
        str(BASE), trust_remote_code=False, local_files_only=True
    )
    inputs = {}
    spec = set(t.all_special_ids)
    for lang, key, least in (("zh", "sentence", 14), ("en", "text", 100)):
        source = B / "data" / f"preserve_{lang}.parquet"
        inp = B / "data" / f"preserve_{lang}.json"
        assert sha(inp) == INPUT[lang]
        base_python = Path(os.environ.get("ARROW_PYTHON", __import__("sys").executable))
        table = subprocess.run(
            [
                str(base_python),
                "-I",
                "-B",
                "-c",
                "import pyarrow.parquet as pq,json,sys;print(json.dumps(pq.read_table(sys.argv[1],columns=[sys.argv[2]]).column(0).to_pylist()))",
                str(source),
                key,
            ],
            check=True,
            capture_output=True,
        )
        items = [
            s.strip() for s in json.loads(table.stdout) if s and len(s.strip()) >= least
        ]
        random.Random(517).shuffle(items)
        assert items[:768] == read(inp)
        s = items[:768]
        tok = t(s, add_special_tokens=False, truncation=True, max_length=112)[
            "input_ids"
        ]
        assert all(2 <= len(x) <= 112 and not spec.intersection(x) for x in tok)
        seen = set()
        keep = []
        for x in tok:
            u = tuple(x)
            keep.append(u not in seen)
            seen.add(u)
        fresh = np.asarray(keep[128:], dtype=bool)
        b = tok[128:]
        lens = np.asarray([len(x) for x in b], dtype="i4")
        x = np.full((len(b), 112), t.pad_token_id, dtype="i4")
        for j, row in enumerate(b):
            x[j, : len(row)] = row
        assert len(b) == 640 and not (x[:, 0] == t.pad_token_id).any()
        offset = np.cumsum(np.r_[0, lens - 1], dtype=np.int64)
        gold = np.concatenate([x[i, 1:L] for i, L in enumerate(lens)])
        outfile = ROOT / "arrays" / (lang + "_inputs.npz")
        save(outfile, tokens=x, lengths=lens, gold=gold, offsets=offset, fresh=fresh)
        inputs[lang] = dict(
            source_sha256=sha(source),
            sample_sha256=sha(inp),
            cache_sha256=sha(outfile),
            rows=len(b),
            positions=len(gold),
            min_tokens=int(lens.min()),
            max_tokens=int(lens.max()),
            raw_unique=len(set(s[128:])),
            raw_overlap=len(set(s[128:]) & set(s[:128])),
            fresh_rows=int(fresh.sum()),
            fresh_positions=int(sum(lens[fresh] - 1)),
            special_tokens=0,
        )
        print(lang, inputs[lang], flush=True)
    dump(
        ROOT / "checks/inputs.json",
        dict(
            inputs=inputs,
            previous_sha256=sha(OLD / "SHA256SUMS"),
            files=records,
            expected_model_digest=read(OLD / "checks/qwen_rollback.json")["before"],
            fetch_source=sha(B / "src/fetch_preserve.py"),
            checkpoint_inputs=meta["checkpoint_files"],
        ),
    )


if __name__ == "__main__":
    check_inputs()
