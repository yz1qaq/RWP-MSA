"""List exact input revisions and check local files without importing a model."""

import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from urllib.parse import quote
from urllib.request import urlopen

from reproduce import Pipeline, PROFILES
from workspace import SOURCE, MANIFESTS, read, required, sha, validate


def groups(profile):
    runner = Pipeline(SimpleNamespace(plan=True, work=Path("."), decoder_python=None))
    runner.schedule(profile)
    return runner.inputs


def sources():
    folder = SOURCE / "protocol"
    data = read(folder / "core_sources.json")
    for manifest in MANIFESTS:
        for record in read(folder / (manifest + ".json")):
            dest = record["group"] + "/" + Path(record["path"]).name
            if dest in data:
                raise ValueError("Conflicting source for " + dest)
            data[dest] = record
    return data


def tree_url():
    record = sources()["git/README.md"]
    return (
        "https://api.github.com/repos/"
        + record["repo"]
        + "/git/trees/"
        + record["commit"]
        + "?recursive=1"
    )


def list_inputs(profile):
    selected = groups(profile)
    pinned = sources()
    table = required(selected)
    print("Local file\tExpected digest\tSource\tRevision\tUpstream path")
    for name, digest in sorted(table.items()):
        if name == "mosei.pkl":
            print(name, digest, "join the 13 parts below in order", "-", "-", sep="\t")
            names = sorted(k for k in pinned if k.startswith("mosei/"))
        else:
            names = [name]
        for k in names:
            item = pinned[k]
            prefix = {"model": "HF model", "git": "GitHub", "repo": "HF dataset"}[
                item["provider"]
            ]
            print(
                k,
                table.get(k, item["digest"]),
                prefix + " " + item["repo"],
                item["commit"],
                item["path"],
                sep="\t",
            )
    if "catalog" in selected:
        print(
            "catalog/git.json", "complete pinned tree", tree_url(), "-", "-", sep="\t"
        )


def matches(file, digest):
    return file.is_file() and sha(file, len(digest) == 40) == digest


@contextlib.contextmanager
def staged(dest):
    """Use an adjacent temporary file. A failed or interrupted copy never replaces a file."""
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(f"Will not replace {dest}")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        yield temp
        os.link(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


def join_mosei(assets):
    expected = required({"mosei.pkl"})["mosei.pkl"]
    dest = assets / "mosei.pkl"
    if matches(dest, expected):
        print("Verified", dest)
        return
    files = sources()
    parts = sorted(k for k in files if k.startswith("mosei/"))
    if parts != [f"mosei/mosei_unaligned_50.pkl.part{i:02d}" for i in range(13)]:
        raise ValueError("Incomplete MOSEI manifest")
    with staged(dest) as temp:
        with temp.open("wb") as out:
            for name in parts:
                path = assets / name
                if not matches(path, files[name]["digest"]):
                    raise ValueError("Missing or incorrect fragment " + name)
                with path.open("rb") as src:
                    shutil.copyfileobj(src, out, length=4 << 20)
        if not matches(temp, expected):
            raise ValueError("Incorrect checksum after joining fragments")
    print("Verified", dest)


def fetch_models(assets, profile):
    """Explicitly requested public checkpoints only. No dataset acquisition."""
    pinned = sources()
    for name, digest in sorted(required(groups(profile)).items()):
        if name not in pinned or pinned[name]["provider"] != "model":
            continue
        item = pinned[name]
        dest = assets / name
        if matches(dest, digest):
            print("Verified", name, flush=True)
            continue
        url = "https://huggingface.co/{}/resolve/{}/{}".format(
            item["repo"], item["commit"], quote(item["path"])
        )
        print("Fetching", name, flush=True)
        with staged(dest) as tmp:
            with urlopen(url, timeout=180) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, length=4 << 20)
            if tmp.stat().st_size != item["size"] or not matches(tmp, digest):
                raise ValueError(f"Unexpected file received for {name}")


def catalog(assets):
    dest = assets / "catalog/git.json"
    if not dest.exists():
        url = tree_url()
        with staged(dest) as temp:
            with urlopen(url, timeout=90) as src:
                data = json.load(src)
            if data["truncated"] or data["sha"] != sources()["git/README.md"]["commit"]:
                raise ValueError("Incomplete or unexpected CREMA-D tree")
            temp.write_text(json.dumps(data), encoding="utf-8")
    validate(assets, {"catalog"})
    print("Verified the CREMA-D catalog revision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--assets", type=Path)
    parser.add_argument(
        "--list",
        action="store_true",
        help="Default action. Print a tab-separated file list",
    )
    parser.add_argument(
        "--verify", action="store_true", help="Check local inputs for this profile"
    )
    parser.add_argument(
        "--join-mosei",
        action="store_true",
        help="Join previously obtained parts in assets/mosei/",
    )
    parser.add_argument(
        "--fetch-models",
        action="store_true",
        help="Download only the required public Hugging Face models",
    )
    parser.add_argument(
        "--fetch-catalog",
        action="store_true",
        help="Get the public CREMA-D Git tree metadata only",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O")
    if args.list or not (
        args.join_mosei or args.verify or args.fetch_models or args.fetch_catalog
    ):
        list_inputs(args.profile)
    if args.join_mosei or args.fetch_models or args.fetch_catalog or args.verify:
        if args.assets is None:
            parser.error("Provide --assets")
        root = args.assets.expanduser().resolve()
        if root == SOURCE or SOURCE in root.parents:
            parser.error("Use an asset directory outside this checkout")
        selected = groups(args.profile)
        if args.fetch_catalog and "catalog" not in selected:
            parser.error("This profile does not use the CREMA-D catalog")
        if args.join_mosei and "mosei.pkl" not in selected:
            parser.error("This profile does not use MOSEI")
        os.umask(0o077)
        if args.fetch_catalog:
            catalog(root)
        if args.join_mosei:
            join_mosei(root)
        if args.fetch_models:
            fetch_models(root, args.profile)
        if args.verify:
            files = validate(root, selected)
            print(f"Verified {len(files)} digests for {args.profile}.")
            if "catalog" in selected:
                print("The pinned Git tree revision was checked separately.")


if __name__ == "__main__":
    main()
