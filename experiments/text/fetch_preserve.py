"""Prepare from the two local Parquet files containing unrelated unlabeled text for the MLM retention probe."""

from pathlib import Path
import json, hashlib
import pyarrow.parquet as pq

for lang, key in [("en", "text"), ("zh", "sentence")]:
    p = Path("data") / ("preserve_" + lang + ".parquet")
    f = pq.ParquetFile(p)
    print(lang, hashlib.sha256(p.read_bytes()).hexdigest(), f.schema.names)
    items = [
        r[key].strip()
        for r in f.read(columns=[key]).to_pylist()
        if r[key] and len(r[key].strip()) >= (100 if lang == "en" else 14)
    ]
    import random

    random.Random(517).shuffle(items)
    assert len(items) >= 768
    p.with_suffix(".json").write_text(json.dumps(items[:768], ensure_ascii=False))
    print(len(items[:768]))
