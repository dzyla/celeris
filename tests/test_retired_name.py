# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The program's retired name appears in no tracked file: not in a path, not in any file's content, in any letter case.

The name is put together here from two parts, so this file does not contain it either. Nothing is exempt: environment
variables, commands, defaults, stored keys, documentation and tests all use `celeris` / `CELERIS_`. The one exception is
a release tool that must recognise clones whose remote still has the old name: it says so with ALLOW_MARK in its first ten
lines (no file the public repository holds carries it). The check reads
the files that git tracks (a checkout; skipped where git or the repository is not there) and needs no GPU.
"""
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RETIRED = ("celeris" + "2d").encode()
ALLOW_MARK = b"retired-name: allowed"     # a tool that finds and re-points clones of the old repository


def _tracked() -> list[str]:
    if not shutil.which("git") or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True).stdout
    return [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]


def test_retired_name_in_no_tracked_file():
    files = _tracked()
    assert any(p == "pyproject.toml" for p in files)
    bad = [f"path: {p}" for p in files if RETIRED in p.lower().encode("utf-8", "surrogateescape")]
    for p in files:
        f = ROOT / p
        if not f.is_file():                      # (deleted in the working tree, not yet committed)
            continue
        data = f.read_bytes().lower()
        if ALLOW_MARK in b"\n".join(data.split(b"\n")[:10]):
            continue
        if RETIRED in data:
            lines = [i + 1 for i, line in enumerate(data.split(b"\n")) if RETIRED in line]
            bad.append(f"{p}: line {', '.join(map(str, lines[:10]))}")
    assert not bad, "the retired name is still used:\n" + "\n".join(bad)
