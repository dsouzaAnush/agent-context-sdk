# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Tests for ci/version.py (run by ci/run_tests.sh as the `ci` suite)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "ci_version", Path(__file__).with_name("version.py")
)
version = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(version)


@pytest.mark.parametrize(
    ("base", "tags", "head", "bump", "expected"),
    [
        # No tags yet: the base version is the first release.
        ((0, 7, 0), [], [], "patch", (0, 7, 0)),
        # Internal master: patch bumps from the highest tag.
        ((0, 7, 0), [(0, 7, 0)], [], "patch", (0, 7, 1)),
        ((0, 7, 0), [(0, 7, 0), (0, 7, 2), (0, 7, 1)], [], "patch", (0, 7, 3)),
        # Public main: minor bumps; the base lags behind the tags.
        ((0, 7, 0), [(0, 7, 0)], [], "minor", (0, 8, 0)),
        ((0, 7, 0), [(0, 7, 0), (0, 9, 0)], [], "minor", (0, 10, 0)),
        # A human bumps the base past every tag: the new line starts there.
        ((0, 8, 0), [(0, 7, 0), (0, 7, 4)], [], "patch", (0, 8, 0)),
        ((1, 0, 0), [(0, 12, 0)], [], "minor", (1, 0, 0)),
        # Rebuilding an already-tagged commit reuses its version.
        ((0, 7, 0), [(0, 7, 0), (0, 7, 1)], [(0, 7, 1)], "patch", (0, 7, 1)),
    ],
)
def test_next_version(base, tags, head, bump, expected):
    assert version.next_version(base, tags, head, bump) == expected


def test_parse_tags_ignores_non_release_tags():
    names = ["v0.7.0", "v0.7.1\n", "v0.8.0rc1", "0.9.0", "vfoo", "release-1"]
    assert version.parse_tags(names) == [(0, 7, 0), (0, 7, 1)]


def test_semver_ordering_is_numeric():
    # 0.10.0 > 0.9.0 numerically, though not as strings.
    tags = version.parse_tags(["v0.9.0", "v0.10.0"])
    assert version.next_version((0, 7, 0), tags, [], "minor") == (0, 11, 0)


def test_stamp_rewrites_only_the_version_lines(tmp_path, monkeypatch):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "x"\nversion = "0.7.0"\n'
        'dependencies = ["agent-context-sdk>=0.7.0"]\n'
        '[tool.other]\nversion = "9.9.9"\n'
    )
    init = tmp_path / "__init__.py"
    init.write_text('__all__ = []\n\n__version__ = "0.7.0"\n')
    monkeypatch.setattr(version, "PYPROJECT", pyproject)
    monkeypatch.setattr(version, "INIT", init)

    version.stamp("0.7.3")

    assert pyproject.read_text() == (
        '[project]\nname = "x"\nversion = "0.7.3"\n'
        'dependencies = ["agent-context-sdk>=0.7.0"]\n'
        '[tool.other]\nversion = "9.9.9"\n'
    )
    assert init.read_text() == '__all__ = []\n\n__version__ = "0.7.3"\n'
    assert version.base_version() == (0, 7, 3)


def test_stamp_rejects_a_bad_version(tmp_path, monkeypatch):
    init = tmp_path / "__init__.py"
    init.write_text('__version__ = "0.7.0"\n')
    monkeypatch.setattr(version, "INIT", init)
    with pytest.raises(ValueError):
        version.stamp("0.7")
    assert init.read_text() == '__version__ = "0.7.0"\n'


def test_source_tree_is_stampable():
    # The real files must each carry exactly the line stamp() rewrites.
    assert version._PYPROJECT_VERSION.search(version.PYPROJECT.read_text())
    assert version.base_version() >= (0, 7, 0)


def test_released_counts_as_a_tag(monkeypatch, capsys):
    # Public main: 0.7.0 shipped before tagging, so the first tagged release
    # must be 0.8.0, not 0.7.0 again.
    monkeypatch.setattr(version, "_git_tags", lambda *a: [])
    monkeypatch.setattr(version, "base_version", lambda: (0, 7, 0))
    version.main(["next", "--bump", "minor", "--released", "0.7.0"])
    assert capsys.readouterr().out == "0.8.0\n"
    version.main(["next", "--bump", "patch"])
    assert capsys.readouterr().out == "0.7.0\n"


def test_internal_master_follows_public_releases():
    # master 0.7.1..0.7.3, then public main releases 0.8.0: next is 0.8.1.
    internal = [(0, 7, 0), (0, 7, 1), (0, 7, 2), (0, 7, 3)]
    public = [(0, 8, 0)]
    assert version.next_version((0, 7, 0), internal + public, [], "patch") == (0, 8, 1)
    # ...and master keeps going on the 0.8 line until the next public release.
    internal += [(0, 8, 1), (0, 8, 2)]
    assert version.next_version((0, 7, 0), internal + public, [], "patch") == (0, 8, 3)
    public += [(0, 9, 0)]
    assert version.next_version((0, 7, 0), internal + public, [], "patch") == (0, 9, 1)


def test_tags_from_remote(monkeypatch, capsys):
    class Done:
        stdout = (
            "aaa\trefs/tags/v0.8.0\n"
            "bbb\trefs/tags/v0.9.0\n"
            "ccc\trefs/tags/not-a-release\n"
        )

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return Done()

    monkeypatch.setattr(version.subprocess, "run", fake_run)
    assert version._remote_tags("https://example.com/r.git") == [(0, 8, 0), (0, 9, 0)]
    assert calls == [
        ["git", "ls-remote", "--tags", "--refs", "https://example.com/r.git", "v*"]
    ]


def test_unreadable_remote_fails_the_build(monkeypatch):
    def boom(cmd, **kwargs):
        raise version.subprocess.CalledProcessError(128, cmd, stderr="no route\n")

    monkeypatch.setattr(version.subprocess, "run", boom)
    with pytest.raises(SystemExit, match=r"cannot read tags from .*: no route"):
        version._remote_tags("https://example.com/r.git")
