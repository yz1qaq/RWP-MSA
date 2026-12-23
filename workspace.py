"""Local, offline workspaces. This module has no GPU or package dependencies."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil

SOURCE = Path(__file__).resolve().parent
BLOCKS = {
    "text": "base/src",
    "extra": "base/extensions",
    "mosei": "base/replication/mosei/code",
    "encoder": "base/classic/code",
    "matched": "matched/code",
    "withdrawal": "withdrawal/code",
    "controls": "controls/code",
    "decoder": "decoder/code",
}
CLASSIC = (
    "sims2",
    "csv",
    "meld",
    "wavlm",
    "dino",
    "mustard",
    "resnet",
    "mvsam",
    "zhbase",
    "unlabeled",
)
MATCHED = ("crema", "git", "catalog", "distil", "electra")
MANIFESTS = ("files", "extra_inputs", "zhbase", "unlabeled", "downloads", "electra")


def sha(file, blob=False):
    h = (
        hashlib.sha1(("blob %d\0" % file.stat().st_size).encode())
        if blob
        else hashlib.sha256()
    )
    with file.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def write(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("x", encoding="utf8") as f:
        f.write(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def inventory():
    database = SOURCE / "protocol"
    files = read(database / "core.json")
    for group in MANIFESTS:
        for item in read(database / (group + ".json")):
            dest = item["group"] + "/" + Path(item["path"]).name
            assert dest not in files
            files[dest] = item["digest"]
    return files


def required(groups):
    files = inventory()
    missing = set(groups) - {"catalog"} - {k.split("/")[0] for k in files}
    if missing:
        raise ValueError(f"Unknown input groups {sorted(missing)}")
    return {k: h for k, h in files.items() if k.split("/")[0] in groups}


def validate(assets, groups):
    files = required(groups)
    missing = [rel for rel in files if not (assets / rel).is_file()]
    if "catalog" in groups and not (assets / "catalog/git.json").is_file():
        missing.append("catalog/git.json")
    if missing:
        raise FileNotFoundError(
            "Missing local inputs. See docs/inputs.md\n" + "\n".join(missing)
        )
    for rel, h in files.items():
        if sha(assets / rel, len(h) == 40) != h:
            raise ValueError(
                f"Digest mismatch for {rel}. Check release, filename and upstream revision."
            )
    if "catalog" in groups:
        item = next(
            x for x in read(SOURCE / "protocol/downloads.json") if x["group"] == "git"
        )
        tree = read(assets / "catalog/git.json")
        if (
            tree.get("truncated", True)
            or tree["sha"] != item["commit"]
            or not isinstance(tree.get("tree"), list)
            or not tree["tree"]
        ):
            raise ValueError(
                "Expected the complete upstream Git tree at the pinned commit"
            )
    return files


def lock(root, name, items):
    """In a fresh run bind the executable sources, and later any upstream results."""
    lines = ["Locally generated for this reproduction. SHA-256."]
    lines.extend(sha(p) + "  " + os.path.relpath(p, root) for p in sorted(items))
    assert len(lines) > 1
    dest = root / "protocol" / (name + ".lock")
    content = "\n".join(lines) + "\n"
    if dest.is_file():
        if dest.read_text() != content:
            raise ValueError(f"Changed stage inputs for {dest}")
    else:
        with dest.open("x") as f:
            f.write(content)


def revision():
    """The programs, runner and configuration used by one run, independent of absolute paths."""
    paths = [SOURCE / k for k in ("workspace.py", "reproduce.py")]
    paths += sorted((SOURCE / "experiments").glob("*/*.py"))
    paths += sorted((SOURCE / "protocol").glob("*.json"))
    return {str(p.relative_to(SOURCE)): sha(p) for p in paths}


def initialize(root, assets):
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    if not assets.is_dir():
        raise FileNotFoundError(assets)
    if (
        root == assets
        or assets in root.parents
        or root in assets.parents
        or SOURCE in root.parents
    ):
        raise ValueError(
            "Use a new sibling for the run, outside the repository and asset tree"
        )
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    base = root / "base"
    classic = base / "classic"
    for d in (
        base,
        classic,
        *(root / k for k in ("matched", "withdrawal", "controls", "decoder")),
    ):
        for sub in (
            "tmp",
            "protocol",
            "results",
            "artifacts",
            "patches",
            "tables",
            "checks",
            "cache",
            "outputs",
            "inputs",
            "logs",
        ):
            (d / sub).mkdir(parents=True)
    for sub in (
        "base/data",
        "base/replication/mosei/input",
        "base/revision/inputs",
        "steps",
        "logs",
    ):
        (root / sub).mkdir(parents=True)
    sources = {}
    for part, path in BLOCKS.items():
        for p in sorted((SOURCE / "experiments" / part).glob("*.py")):
            dest = root / path / p.name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(p, dest)
            sources[str(dest.relative_to(root))] = sha(p)
    for sub in (
        "files",
        "extra_inputs",
        "selection",
        "zhbase",
        "unlabeled",
        "downloads",
        "electra",
    ):
        d = root / "matched" if sub in ("downloads", "electra") else classic
        p = SOURCE / "protocol" / (sub + ".json")
        shutil.copyfile(p, d / "protocol" / p.name)
    for p in (SOURCE / "protocol").glob("*.json"):
        if p.name.startswith("config_"):
            shutil.copyfile(p, base / "protocol" / p.name[7:])
    for name in set(i.split("/")[0] for i in read(SOURCE / "protocol/core.json")):
        if name != "mosei.pkl":
            (base / "data" / name).symlink_to(assets / name)
    (base / "replication/mosei/input/mosei.pkl").symlink_to(assets / "mosei.pkl")
    (base / "revision/inputs/cased").symlink_to(assets / "cased")
    for d, groups in ((classic, CLASSIC), (root / "matched", MATCHED)):
        for name in groups:
            (d / "inputs" / name).symlink_to(assets / name)
    text_files = list((base / "src").glob("*.py")) + list(
        (base / "protocol").glob("*.json")
    )
    write(
        base / "protocol/lock.json",
        {"files": {str(p.relative_to(base)): sha(p) for p in text_files}},
    )
    for family in ("base", "mosei"):
        write(
            base / f"extensions/seal_{family}.json",
            {
                "code": {
                    str(p.relative_to(base)): sha(p)
                    for p in (base / "extensions").glob("*.py")
                }
            },
        )

    def stage_files(d):
        return list((d / "code").glob("*.py")) + list((d / "protocol").glob("*.json"))

    for name in "01 src 01b 01c 02 02c 02d 02e 03 03a 04 05 05a 06 07 07b rule".split():
        lock(classic, name, stage_files(classic) + text_files)
    for name in ("plan", "independent"):
        lock(root / "matched", name, stage_files(root / "matched"))
    for name in (
        "plan",
        "folds",
        "matched",
        "neutral",
        "centering",
        "english",
        "readout",
    ):
        if (root / "controls/code").exists():
            lock(root / "controls", name, stage_files(root / "controls"))
    for p in root.glob("**/protocol/*.json"):
        sources[str(p.relative_to(root))] = sha(p)
    write(
        root / "workspace.json",
        {
            "assets": str(assets),
            "sources": sources,
            "revision": revision(),
            "version": 1,
        },
    )


def namespace(root):
    data = read(root / "workspace.json")
    if data.get("version") != 1 or data.get("revision") != revision():
        raise ValueError(
            "This run used a different source or protocol version. Use that checkout or a new --work path."
        )
    for rel, h in data["sources"].items():
        if sha(root / rel) != h:
            raise ValueError("Changed executable source " + rel)
    return Path(data["assets"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    initialize(args.work.expanduser().resolve(), args.assets.expanduser().resolve())
    print("Initialized", args.work)
