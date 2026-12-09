# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Per-commit release versions, derived from git tags.

Every commit on a release branch gets its own version. Git tags (``vX.Y.Z``)
record what has been released; the source tree keeps a *base* version that
humans bump for a new release line.

    python3 ci/version.py next --bump patch   # internal master: 0.7.0, 0.7.1, ...
    python3 ci/version.py next --bump minor   # public main:     0.8.0, 0.9.0, ...
    python3 ci/version.py stamp 0.7.3         # write it into the build tree

``--released X.Y.Z`` (repeatable) counts a version as released even without a
tag, e.g. a release that shipped before tagging started.

``--tags-from-remote URL`` (repeatable) also counts the release tags of another
repository, read with ``git ls-remote`` (no objects are fetched). Internal
master uses it to follow the public repo: after public main releases 0.8.0,
the next internal build is 0.8.1. A remote that can't be read is an error, so
a build never silently releases below a version that already shipped.

``next`` rules, in order:

1. HEAD already carries a release tag: print that version (a rebuild of the
   same commit reuses its version rather than burning a new one).
2. No release tag is >= the base version: print the base version. A fresh
   repo, or a human bumping the base to start a new line, starts there.
3. Otherwise bump the highest tag by ``--bump`` (patch: X.Y.Z+1, minor:
   X.Y+1.0).

``stamp`` rewrites the version in the root ``pyproject.toml`` and
``src/agentic_context/__init__.py``. The adapters re-export the core
``__version__``, so those two files are the whole surface. Stamp in CI only;
the stamped files are not committed.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
INIT = ROOT / "src" / "agentic_context" / "__init__.py"

_SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
# Only the [project] table's version line: the first `version = "..."` at the
# start of a line. Dependency pins like `agent-context-sdk>=0.7.0` don't match.
_PYPROJECT_VERSION = re.compile(r'^version = "[^"]*"$', re.MULTILINE)
_INIT_VERSION = re.compile(r'^__version__ = "[^"]*"$', re.MULTILINE)

Version = tuple[int, int, int]


def parse(text: str) -> Version:
    m = _SEMVER.match(text)
    if not m:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {text!r}")
    return int(m[1]), int(m[2]), int(m[3])


def fmt(v: Version) -> str:
    return ".".join(str(n) for n in v)


def parse_tags(names: list[str]) -> list[Version]:
    """Release tags (``vX.Y.Z``) among ``names``; anything else is ignored."""
    out = []
    for name in names:
        m = _TAG.match(name.strip())
        if m:
            out.append((int(m[1]), int(m[2]), int(m[3])))
    return out


def next_version(
    base: Version, tags: list[Version], head_tags: list[Version], bump: str
) -> Version:
    if head_tags:
        return max(head_tags)
    reached = [t for t in tags if t >= base]
    if not reached:
        return base
    major, minor, patch = max(reached)
    if bump == "patch":
        return major, minor, patch + 1
    if bump == "minor":
        return major, minor + 1, 0
    raise ValueError(f"unknown bump: {bump!r}")


def base_version() -> Version:
    m = _INIT_VERSION.search(INIT.read_text())
    if not m:
        raise SystemExit(f"no __version__ line in {INIT}")
    return parse(m[0].split('"')[1])


def _git_tags(*args: str) -> list[Version]:
    out = subprocess.run(
        ["git", "tag", "--list", "v*", *args],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout
    return parse_tags(out.splitlines())


def _remote_tags(url: str) -> list[Version]:
    try:
        out = subprocess.run(
            ["git", "ls-remote", "--tags", "--refs", url, "v*"],
            cwd=ROOT, check=True, capture_output=True, text=True, timeout=60,
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        stderr = getattr(e, "stderr", "") or ""
        raise SystemExit(f"cannot read tags from {url}: {stderr.strip() or e}") from e
    # Lines are "<sha>\trefs/tags/<name>".
    names = [line.rpartition("refs/tags/")[2] for line in out.splitlines()]
    return parse_tags(names)


def stamp(version: str) -> None:
    parse(version)  # validate before touching any file
    for path, pattern, line in (
        (PYPROJECT, _PYPROJECT_VERSION, f'version = "{version}"'),
        (INIT, _INIT_VERSION, f'__version__ = "{version}"'),
    ):
        text = path.read_text()
        new, n = pattern.subn(line, text, count=1)
        if n != 1:
            raise SystemExit(f"no version line found in {path}")
        path.write_text(new)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_next = sub.add_parser("next", help="print the version for HEAD")
    p_next.add_argument("--bump", choices=["patch", "minor"], required=True)
    p_next.add_argument(
        "--released", action="append", default=[], metavar="X.Y.Z",
        help="treat this version as released even if it has no tag",
    )
    p_next.add_argument(
        "--tags-from-remote", action="append", default=[], metavar="URL",
        help="also count the vX.Y.Z tags of this git remote",
    )
    p_stamp = sub.add_parser("stamp", help="write VERSION into the build tree")
    p_stamp.add_argument("version")
    args = parser.parse_args(argv)

    if args.cmd == "next":
        v = next_version(
            base_version(),
            _git_tags()
            + [parse(r) for r in args.released]
            + [t for url in args.tags_from_remote for t in _remote_tags(url)],
            _git_tags("--points-at", "HEAD"),
            args.bump,
        )
        print(fmt(v))
    else:
        stamp(args.version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
