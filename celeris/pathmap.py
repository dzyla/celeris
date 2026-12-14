# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Paths a project recorded on another system, as this one opens them: WSL <-> native Windows.

A project made on WSL records its external files (movies, gain references, imported stacks, maps, models, .star files)
as /mnt/<drive>/...; opened from native Windows the same files are <DRIVE>:\\... . The reverse holds for a project made
on Windows and run under WSL. native() turns one form into the other at the point of opening; the stored values stay as
they were recorded (old jobs keep their records). located() also says, when the file is missing, what was recorded,
what was tried and why.

native(p):
- Windows: /mnt/<letter>/rest -> <LETTER>:\\rest. Other POSIX paths (/data/x), UNC paths and relative paths unchanged.
- POSIX: <X>:\\rest or <X>:/rest -> /mnt/<x>/rest when /mnt/<x> exists (WSL's drive mounts); unchanged otherwise
  (Linux without WSL, macOS: cluster.map_paths maps a lane's folders separately, on the stored strings).
- rest is normalised (posixpath.normpath); a rest that climbs above the drive's root ("..") is left unmapped: on
  Windows E:\\.. is E:\\, under WSL /mnt/e/.. is /mnt.
"""
import errno
import ntpath
import os
import posixpath
import re
import sys
import time

MOUNT = "/mnt"          # where WSL mounts the Windows drives (its default automount root; tests point it elsewhere)
_WSL = re.compile(r"^/mnt/([A-Za-z])(?=/|$)(.*)$", re.S)
_DRIVE = re.compile(r"^([A-Za-z]):(?:[\\/](.*))?$", re.S)


def _windows() -> bool:
    return os.name == "nt"


_seen_mounts: set = set()       # (mount root, letter) found mounted; a miss is asked again (a drive mounted later)


def _mounted(mount: str, letter: str) -> bool:
    if (mount, letter) in _seen_mounts:
        return True
    if os.path.isdir(f"{mount}/{letter}"):
        _seen_mounts.add((mount, letter))
        return True
    return False


def _rest(rest: str | None) -> str | None:
    """The part after the drive, normalised with / ("" for the root), or None when it climbs above the root."""
    r = posixpath.normpath((rest or "").replace("\\", "/").lstrip("/") or ".")
    if r == ".." or r.startswith("../"):
        return None
    return "" if r == "." else r


def native(path):
    """path as this system opens it (module docstring). An os.PathLike is taken as its os.fspath; None and other
    non-paths are returned as given (optional settings pass through: open_source's project_dir); located() refuses
    them."""
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if not isinstance(path, str) or not path:
        return path
    if _windows():
        m = _WSL.match(path)
        if m is None:
            return path
        rest = _rest(m.group(2))
        if rest is None:
            return path
        return m.group(1).upper() + ":\\" + rest.replace("/", "\\")
    m = _DRIVE.match(path)
    if m is None:
        return path
    letter = m.group(1).lower()
    rest = _rest(m.group(2))
    if rest is None or not _mounted(MOUNT, letter):
        return path
    return f"{MOUNT}/{letter}/{rest}" if rest else f"{MOUNT}/{letter}"


def absolute(path: str) -> str:
    """os.path.abspath for a path being recorded (an import): a Windows drive or UNC path is normalised as Windows does
    (ntpath), not joined to this process's folder (under WSL a drive that is not mounted; tests simulate Windows)."""
    path = os.fspath(path)
    if origin(path) in ("windows", "unc"):
        return ntpath.normpath(path)
    return os.path.abspath(path)


def key(path: str) -> str:
    """A path for comparing recorded and listed files: native(path), and on Windows case-insensitive with one
    separator (ntpath.normcase: e:\\Data and E:/data are one file there). Case-sensitive elsewhere."""
    p = native(path)
    if _windows() and isinstance(p, str):
        return ntpath.normcase(p)
    return p


def join(root: str, name: str) -> str:
    """os.path.join(root, name) with name in this system's form (on Windows os.path.join("E:\\\\p", "/mnt/e/x") gives
    "E:/mnt/e/x"; here E:\\\\x). A drive path that WSL does not mount stays as recorded (not root/E:\\\\x), so that
    the error names it."""
    n = native(name)
    if origin(n) in ("windows", "unc"):
        return n
    return os.path.join(native(root), n)


def origin(path: str) -> str:
    """Where a recorded path was written: "wsl" (/mnt/<letter>/...), "windows" (<X>:\\...), "unc" (\\\\server\\...),
    "posix" (another absolute /...) or "" (relative / not a path)."""
    if not isinstance(path, str) or not path:
        return ""
    if _WSL.match(path):
        return "wsl"
    if _DRIVE.match(path):
        return "windows"
    if path.startswith(("\\\\", "//")):
        return "unc"
    if path.startswith("/"):
        return "posix"
    return ""


REPLACE_TRIES_S = 3.0           # Windows: how long a rename onto, or a removal of, a file someone has open is tried again


def _tried_again(f):
    """f(); on Windows again for up to REPLACE_TRIES_S while it raises PermissionError."""
    if sys.platform != "win32":
        return f()
    end, wait = time.monotonic() + REPLACE_TRIES_S, 0.01
    while True:
        try:
            return f()
        except PermissionError:
            if time.monotonic() >= end:
                raise
            time.sleep(wait)
            wait = min(wait * 2, 0.2)


def rel(path: str, root: str) -> str:
    """path from root as a record holds it: forward slashes on every system; on another Windows drive than root, where no
    relative path leads, the absolute path."""
    try:
        r = os.path.relpath(path, root)
    except ValueError:
        r = os.path.abspath(path)
    return r.replace(os.sep, "/")


def replace(src: str, dst: str):
    """os.replace for every file others may read; on Windows tried again for up to REPLACE_TRIES_S while dst is open
    elsewhere (a reader, the search indexer, an antivirus scan: PermissionError for a moment) - one such moment left job
    057 marked running with no process (JOBS.md, written by set_status). POSIX renames over an open file: one try."""
    _tried_again(lambda: os.replace(src, dst))


def opened(path: str):
    """open(path) to read text others may be replacing: on Windows tried again as replace (a file just being replaced
    cannot be opened for a moment)."""
    return _tried_again(lambda: open(path, encoding="utf-8"))


def stat(path: str):
    """os.stat of a file others may be replacing: on Windows tried again as replace."""
    return _tried_again(lambda: os.stat(path))


def remove(path: str):
    """os.remove of a file others may be reading: on Windows tried again as replace."""
    _tried_again(lambda: os.remove(path))


class Missing(FileNotFoundError):
    """A recorded file that is not where this system looked (located). str(): the explanation alone. Picklable as
    any OSError (raised in movie decoding worker processes)."""

    def __str__(self):
        return str(self.strerror) if self.strerror is not None else super().__str__()


def explain(stored: str, tried: str, what: str = "file") -> str:
    """Why `stored` (as recorded) was not found at `tried` (as opened here), and what to do."""
    posix_on_nt = _windows() and origin(tried) == "posix"
    shown = os.path.abspath(tried) if posix_on_nt else tried     # (Windows opens /data/x on the current drive)
    s = f"{what} not found: the project records {stored}"
    if shown != stored:
        s += f", opened here as {shown}"
    o = origin(stored)
    if _windows() and o == "wsl":
        d = _WSL.match(stored).group(1).upper()
        s += (f". This project was made on WSL; on Windows its files on drive {d}: are expected at {shown}: check "
              f"that drive {d}: is the same disk (connected, with the same letter) and that the file was not moved or "
              f"deleted")
    elif _windows() and o == "posix":
        s += (". The path was recorded on Linux or macOS and names no Windows drive: open the project where that "
              "path exists, or keep the files on a drive that WSL mounts (/mnt/<drive>/...) so both systems find them")
    elif not _windows() and o == "windows":
        d = stored[0].upper()
        mnt = f"{MOUNT}/{d.lower()}"
        if tried != stored:
            s += (f". This project was made on Windows; under WSL its files on drive {d}: are expected at {tried}: "
                  f"check that the file was not moved or deleted")
        else:
            s += (f". This project was made on Windows (drive {d}:), which is not mounted here: under WSL mount it at "
                  f"{mnt} (sudo mkdir -p {mnt} && sudo mount -t drvfs {d}: {mnt}); elsewhere open the project on "
                  f"Windows")
    else:
        s += ": it was moved or deleted, or its disk is not connected"
    return s


def missing(stored: str, tried: str | None = None, what: str = "file") -> Missing:
    """The Missing error for a recorded path (tried: as opened here, default native(stored))."""
    tried = native(stored) if tried is None else tried
    return Missing(errno.ENOENT, explain(stored, tried, what), tried)


def located(path: str, what: str = "file") -> str:
    """native(path) when it exists, else raise Missing naming the recorded and the tried path (a FileNotFoundError,
    so `except OSError` callers keep working). An os.PathLike is taken as its path; None or "" is refused (TypeError /
    ValueError naming what was asked for)."""
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if path is None:
        raise TypeError(f"no {what} path given (None)")
    if not isinstance(path, str):
        raise TypeError(f"{what} path: a str or os.PathLike, not {type(path).__name__}")
    if not path:
        raise ValueError(f"no {what} path given (empty)")
    p = native(path)
    if not os.path.exists(p):
        raise missing(path, p, what)
    return p
