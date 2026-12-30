# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The 3D map viewer's script for tests. It is one script in several files (celeris.webfiles.VOLUME_JS, web/volume.js
the last): `source()` is their text in loading order (a page's one <script>, a text search), `bundle()` the same as one
file (node's require(process.argv[1])), `PARTS` the names (a page that lists the files, a folder they are copied to).
tests/jsparts.py is the same for any script in several files."""
from celeris import webfiles

import jsparts

PARTS = webfiles.VOLUME_JS
WEB = webfiles.WEB


def paths() -> list:
    return jsparts.paths("volume.js")


def source() -> str:
    return webfiles.volume_source()


def bundle() -> str:
    """One file holding source(), made once per process (removed at its end)."""
    return jsparts.bundle("volume.js")


def copy_to(folder) -> None:
    """The viewer's files in a folder a test serves."""
    jsparts.copy_to(folder, "volume.js")


def tags(prefix: str = "") -> str:
    """<script src> tags of the viewer's files, in order."""
    return jsparts.tags("volume.js", prefix)
