# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/build_dist.py: the sdist is written again without the build's times, owner names or umask modes, so two
builds of one commit give the same bytes (setuptools' tar ignores SOURCE_DATE_EPOCH; the wheel already honours it)."""
import gzip
import io
import os
import subprocess
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import build_dist  # noqa: E402


def test_linked_worktree_builds_the_committed_tree(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args, input=None):
        # bytes both ways: Windows text-mode stdin would send git mktree \r\n, and the \r stays in the entry's name
        return subprocess.run(
            ["git", "-C", str(root), *args], input=None if input is None else input.encode("utf-8"),
            capture_output=True, check=True,
            env={**os.environ, "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@example.org",
                 "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@example.org"},
        ).stdout.decode("utf-8").strip()

    git("init", "-q")
    blob = git("hash-object", "-w", "--stdin", input="committed\n")
    tree = git("mktree", input=f"100644 blob {blob}\tpyproject.toml\n")
    rev = git("commit-tree", tree, "-m", "initial")
    git("update-ref", "HEAD", rev)
    linked = tmp_path / "linked"
    git("worktree", "add", "--detach", str(linked), rev)
    (linked / "pyproject.toml").write_text("working copy", encoding="utf-8")
    monkeypatch.setattr(build_dist, "ROOT", str(linked))
    for name, revision in (("explicit", rev), ("default", "HEAD")):
        dest = tmp_path / name
        dest.mkdir()
        assert build_dist._tree(revision, str(dest)) == int(git("log", "-1", "--format=%ct", rev))
        assert (dest / "pyproject.toml").read_text(encoding="utf-8") == "committed\n"


def _sdist(path, mtime, uname, mode):
    with tarfile.open(path, "w:gz") as t:
        d = tarfile.TarInfo("celeris-0.4.0")
        d.type, d.mtime, d.uname, d.mode = tarfile.DIRTYPE, mtime, uname, 0o2777
        t.addfile(d)
        for name, data, m in (("celeris-0.4.0/PKG-INFO", b"Name: celeris\n", mode),
                              ("celeris-0.4.0/install.sh", b"#!/bin/sh\n", mode | 0o111)):
            i = tarfile.TarInfo(name)
            i.size, i.mtime, i.uname, i.gname, i.uid, i.mode = len(data), mtime, uname, uname, 1000, m
            t.addfile(i, io.BytesIO(data))


def test_two_builds_give_the_same_sdist(tmp_path):
    (tmp_path / "1").mkdir(), (tmp_path / "2").mkdir()      # (one name: the gzip header holds it)
    a, b = str(tmp_path / "1" / "celeris-0.4.0.tar.gz"), str(tmp_path / "2" / "celeris-0.4.0.tar.gz")
    _sdist(a, 1_800_000_000, "someone", 0o664)
    _sdist(b, 1_800_000_900, "another", 0o644)
    for p in (a, b):
        build_dist.normalize_sdist(p, 1_790_000_000)
    assert open(a, "rb").read() == open(b, "rb").read()
    with tarfile.open(a) as t:
        ms = {m.name: m for m in t.getmembers()}
        assert t.extractfile("celeris-0.4.0/PKG-INFO").read() == b"Name: celeris\n"
    assert [m.mtime for m in ms.values()] == [1_790_000_000] * 3
    assert {(m.uname, m.gname, m.uid, m.gid) for m in ms.values()} == {("", "", 0, 0)}
    assert ms["celeris-0.4.0"].mode == 0o755 and ms["celeris-0.4.0/install.sh"].mode == 0o755
    assert ms["celeris-0.4.0/PKG-INFO"].mode == 0o644
    with gzip.open(a) as g:
        g.read()
        assert g.mtime == 1_790_000_000


def test_package_data_holds_every_tracked_data_file():
    """every git-tracked non-Python file under celeris/ matches a package-data glob, so the wheel ships it (a missed
    structor_data/nucleotides.npz left Structor's nucleic-acid library out of the wheel)."""
    import fnmatch
    import subprocess
    import tomllib
    import pytest
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    try:
        out = subprocess.run(["git", "ls-files", "celeris"], cwd=root, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    with open(os.path.join(root, "pyproject.toml"), "rb") as f:
        globs = tomllib.load(f)["tool"]["setuptools"]["package-data"]["celeris"]
    files = [p[len("celeris/"):] for p in out.splitlines() if not p.endswith(".py")]
    assert "structor_data/nucleotides.npz" in files
    missed = [p for p in files if not any(fnmatch.fnmatch(p, g) and p.count("/") == g.count("/") for g in globs)]
    assert not missed, f"tracked files the wheel would not ship (add them to package-data in pyproject.toml): {missed}"
