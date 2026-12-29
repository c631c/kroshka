#!/usr/bin/env python3
"""Collect license texts of every crate linked into a release build.

Usage: third-party.py OUTPUT TARGET MANIFEST [CARGO_TREE_ARGS...]
"""
import subprocess
import sys
from pathlib import Path

output, target, manifest, *extra = sys.argv[1:]
tree = subprocess.run(
    ["cargo", "tree", "--locked", "--manifest-path", manifest, "--target", target,
     "-e", "normal", "--prefix", "none", "-f", "{p}|{l}|{r}", *extra],
    capture_output=True, text=True, check=True,
).stdout
registries = list((Path.home() / ".cargo/registry/src").iterdir())
crates = {}
for line in tree.splitlines():
    package, license_id, repo = line.replace(" (*)", "").split("|", 2)
    name, version = package.split()[:2]
    if "(/" not in package:
        crates[name, version.lstrip("v")] = (license_id, repo)

parts = ["Third-party software included in Kroshka\n"]
for (name, version), (license_id, repo) in sorted(crates.items()):
    parts.append(f"{'=' * 72}\n{name} {version}\nLicense: {license_id}\n{repo}\n")
    for registry in registries:
        folder = registry / f"{name}-{version}"
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.name.upper().startswith(
                    ("LICENSE", "LICENCE", "COPYING", "COPYRIGHT", "NOTICE", "UNLICENSE")
                ):
                    parts.append(f"--- {path.name} ---\n{path.read_text(errors='replace')}\n")
            break
Path(output).write_text("\n".join(parts), encoding="utf-8")
print(f"{len(crates)} crates -> {output}")
