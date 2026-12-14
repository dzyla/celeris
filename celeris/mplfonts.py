# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""matplotlib's fonts read from a local copy when they lie on a network file system.

FreeType reads a font file in many small pieces while it lays text out (20,855 reads for 200 short strings), and
matplotlib opens the file again for each thread. On BeeGFS / NFS every such read is a round trip: on the cluster's login
node, with Python and matplotlib installed on BeeGFS, 200 strings took 17.7 s from the installed DejaVuSans.ttf and
0.27 s from a copy in /tmp, and the publication report's flowchart 13-18 s (wall; 3 s CPU). `localize` copies every
font file matplotlib knows that sits on a network file system into a private folder under the local temporary
directory, once per machine and user, and points matplotlib's font list at the copies. Text, metrics and embedded
fonts are the same (same files); nothing changes on a local install."""
from __future__ import annotations

import dataclasses
import hashlib
import os
import shutil
import tempfile
import threading
from . import pathmap

_done = False
_lock = threading.Lock()


def _folder() -> str | None:
    uid = os.getuid() if hasattr(os, "getuid") else os.environ.get("USERNAME", "user")
    d = os.path.join(tempfile.gettempdir(), f"celeris-fonts-{uid}")
    try:
        os.makedirs(d, mode=0o700, exist_ok=True)
        st = os.lstat(d)
    except OSError:
        return None
    if hasattr(os, "getuid"):          # (a predictable name in a shared /tmp: another user may have made it first and
        import stat                     # put fonts or links in it - only our own private folder is used)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            return None
    return d


def _local_copy(src: str, d: str) -> str | None:
    """src copied into d (once: same size = same file, the name carries the source path), or None."""
    try:
        size = os.path.getsize(src)
    except OSError:
        return None
    dst = os.path.join(d, hashlib.sha1(os.path.abspath(src).encode()).hexdigest()[:12] + "-" + os.path.basename(src))
    try:
        if os.path.getsize(dst) == size:
            return dst
    except OSError:
        pass
    part = f"{dst}.part{os.getpid()}.{threading.get_ident()}"
    try:
        shutil.copyfile(src, part)
        pathmap.replace(part, dst)
        return dst
    except OSError:
        try:
            os.remove(part)
        except OSError:
            pass
        return None


def localize(force: bool = False) -> int:
    """Point matplotlib's font list at local copies of the fonts on a network file system; returns how many were
    moved (0 when none is on one, or it was done already in this process). force: also when none looks networked
    (tests)."""
    global _done
    with _lock:
        if _done and not force:
            return 0
        _done = True
        from matplotlib import font_manager as fm
        from . import fsinfo
        net: dict[str, bool] = {}

        def remote(path: str) -> bool:
            folder = os.path.dirname(path)
            if folder not in net:
                net[folder] = force or fsinfo.on_network(folder)
            return net[folder]

        d = None
        moved: dict[str, str] = {}
        fmgr = fm.fontManager
        for i, e in enumerate(list(fmgr.ttflist)):
            src = getattr(e, "fname", "")
            if not src or not remote(src):
                continue
            if d is None:
                d = _folder()
                if d is None or (not force and fsinfo.on_network(d)):
                    return 0
            if os.path.dirname(os.path.abspath(src)) == os.path.abspath(d):
                continue                                # (a copy already)
            dst = moved.get(src) or _local_copy(src, d)
            if not dst:
                continue
            moved[src] = dst
            try:
                fmgr.ttflist[i] = dataclasses.replace(e, fname=dst)
            except (TypeError, ValueError):          # (an older matplotlib's FontEntry: not a dataclass)
                try:
                    e.fname = dst
                except AttributeError:
                    continue
        if not moved:
            return 0
        dflt = vars(fmgr).get("defaultFont")       # (a stored dict in older matplotlib; a property computed from
        if isinstance(dflt, dict):                  # ttflist since 3.9 - reading it looks fonts up: left alone)
            for k, v in list(dflt.items()):
                if v in moved:
                    dflt[k] = moved[v]
        for f in (getattr(type(fmgr), "_findfont_cached", None), getattr(fm, "_get_font", None)):
            try:
                f.cache_clear()
            except AttributeError:
                pass
        return len(moved)
