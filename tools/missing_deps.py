#!/usr/bin/env python3
"""Print requirement lines from a pinned requirements file that are NOT installed yet.

Used by setup.sh in "reuse" mode so that anything the committee already installed
(mujoco, mujoco-warp, warp, torch, numpy, ...) is never upgraded or downgraded.
Usage: missing_deps.py requirements.txt [--skip name,name]
"""
import sys
from importlib import metadata

from packaging.requirements import Requirement


def main():
    path = sys.argv[1]
    skip = set()
    if "--skip" in sys.argv:
        skip = {s.lower().replace("_", "-") for s in sys.argv[sys.argv.index("--skip") + 1].split(",")}
    for line in open(path):
        line = line.split("#")[0].strip()
        if not line:
            continue
        req = Requirement(line)
        if req.marker is not None and not req.marker.evaluate():
            continue
        name = req.name.lower().replace("_", "-")
        if name in skip:
            continue
        try:
            metadata.version(req.name)
        except metadata.PackageNotFoundError:
            print(f"{req.name}{req.specifier}")


if __name__ == "__main__":
    main()
