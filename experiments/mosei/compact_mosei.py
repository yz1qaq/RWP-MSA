"""MOSEI compact replication using a detector built on SST."""

from base import run
from ext import extract, fresh

if __name__ == "__main__":
    net, tok = fresh("en")
    for split in ("train", "valid", "test"):
        extract(net, tok, "mosei", split, features=True)
        if split != "train":
            for n in (2, 3):
                run(net, tok, split, n)
