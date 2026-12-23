"""Hash-checked preprocessing for one release, preserving original split order."""

import sys
from dataw import prep

if __name__ == "__main__":
    for key in sys.argv[1:]:
        prep(key)
        prep(key, heldout=True)
