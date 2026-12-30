# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A page script that is several files (celeris.webfiles.SPLIT_JS: volume.js, modelview.js, ...; the script's name is
its last file), for tests. `source(name)` is the files' text in loading order (a page's one <script>, a text search),
`bundle(name)` the same as one file (node's require(process.argv[1])), `parts(name)` the names (a page that lists the
files, a folder they are copied to); `expand(names)` a list of scripts with each split one replaced by its files. A
script in one file is itself in all of them."""
import atexit
import os
import shutil
import tempfile

from celeris import webfiles

WEB = webfiles.WEB
_made: dict = {}


def parts(name: str) -> tuple:
    return webfiles.script_files(name)


def paths(name: str) -> list:
    return [os.path.join(WEB, n) for n in parts(name)]


def source(name: str) -> str:
    return webfiles.script_source(name)


def bundle(name: str) -> str:
    """One file holding source(name), made once per process (removed at its end)."""
    if name not in _made:
        d = tempfile.mkdtemp(prefix="celeris-jsparts-")
        atexit.register(shutil.rmtree, d, ignore_errors=True)
        p = os.path.join(d, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(source(name))
        _made[name] = p
    return _made[name]


def expand(names) -> tuple:
    """The scripts `names` as files in loading order: each split script replaced by its files."""
    return tuple(f for n in names for f in parts(n))


def copy_to(folder, name: str) -> None:
    """The script's files in a folder a test serves."""
    for p in paths(name):
        shutil.copy(p, str(folder))


def tags(name: str, prefix: str = "") -> str:
    """<script src> tags of the script's files, in order."""
    return "".join(f'<script src="{prefix}{n}"></script>' for n in parts(name))
