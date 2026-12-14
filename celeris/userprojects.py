# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The user's own list of Celeris projects: every project opened in any dashboard, by `cel.open` or the CLI, newest
first, in one file per user so any dashboard of that user can switch between them (the Project menu's list).

    file    CELERIS_PROJECTS names it, else <config_dir()>/projects.json
    config  CELERIS_CONFIG_DIR, else ~/.config/celeris - the folder of lanes.yaml (the user's clusters) and
            presets.yaml. `~` is the user's home on Linux, macOS and Windows (C:\\Users\\<name>\\.config\\celeris).

Each entry: root (absolute path), opened (time), host (the machine it was opened on: a project on a local disk of
another machine reads as missing here, and is kept, not dropped - a disk not mounted now), name (from project.json
when it has one). Writes are atomic (temp file + os.replace) under a lock file made with O_EXCL (works on every OS
and over NFS; a lock older than LOCK_STALE_S is taken over), and every write merges with the file as it is then,
so two dashboards adding projects at once both keep theirs. The per-dashboard <workdir>/projects.json of older
versions is merged in once (`adopt`).
"""
from __future__ import annotations

import json
import os
import socket
import time
from . import pathmap

N_MAX = 200
LOCK_STALE_S = 10.0


def config_dir() -> str:
    """The user's Celeris folder (created)."""
    d = os.path.expanduser(os.environ.get("CELERIS_CONFIG_DIR")
                           or os.path.join("~", ".config", "celeris"))
    os.makedirs(d, exist_ok=True)
    return d


def path() -> str:
    return os.path.expanduser(os.environ.get("CELERIS_PROJECTS")
                              or os.path.join(config_dir(), "projects.json"))


def _norm(root: str) -> str:
    return os.path.normpath(os.path.abspath(os.path.expanduser(str(root))))


def read() -> list[dict]:
    try:
        with open(path(), encoding="utf-8") as fh:
            items = json.load(fh).get("projects", [])
        return [x for x in items if isinstance(x, dict) and x.get("root")]
    except (OSError, ValueError):
        return []


class _Lock:
    """The O_EXCL lock file, taken inside a flock on <file>.flock where the file system has one (the file stays): the
    take-over of a stale lock file is a check and a remove, and of two writers waiting on a dead writer's lock the
    second removed the lock the first had just made - both wrote, one's entries were lost (8 writers behind a stale
    lock: 112 of 120 entries in 1 run of 6). Under the flock one writer at a time looks at the lock file."""

    def __init__(self):
        self.fn = path() + ".lock"
        self.fl = None

    def _flock(self, t0: float):
        try:
            from . import flocks as fcntl
            fh = open(path() + ".flock", "a")        # noqa: SIM115 - held to __exit__
        except OSError:                              # (a folder not writable: the lock file alone)
            return
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.fl = fh
                return
            except BlockingIOError:
                if time.time() - t0 > 2 * LOCK_STALE_S:
                    break
                time.sleep(0.02)
            except OSError:                          # (a file system without locks)
                break
        fh.close()

    def __enter__(self):
        t0 = time.time()
        self._flock(t0)
        while True:
            try:
                os.close(os.open(self.fn, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return self
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(self.fn) > LOCK_STALE_S:
                        os.remove(self.fn)           # its writer died: take it over
                        continue
                except OSError:
                    continue
                if time.time() - t0 > 2 * LOCK_STALE_S:
                    self._unflock()
                    raise TimeoutError(f"{self.fn} is held")
                time.sleep(0.05)
            except BaseException:
                self._unflock()
                raise

    def _unflock(self):
        if self.fl is not None:
            self.fl.close()                          # (closing it gives the flock back)
            self.fl = None

    def __exit__(self, *a):
        try:
            os.remove(self.fn)
        except OSError:
            pass
        self._unflock()


def _write(items: list[dict]):
    fn = path()
    tmp = f"{fn}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(dict(projects=items[:N_MAX]), fh, indent=1)
    pathmap.replace(tmp, fn)


def _read_for_change() -> list[dict] | None:
    """The entries to change: [] only when there is no file; None when it cannot be read now (a network file system's
    transient error: change nothing). A corrupt file is kept beside it (.corrupt) before the list starts again. read()
    gave [] for both, and the change then wrote fn([]) over every other project of the list."""
    fn = path()
    try:
        with open(fn, encoding="utf-8") as fh:
            items = json.load(fh).get("projects", [])
        return [x for x in items if isinstance(x, dict) and x.get("root")]
    except FileNotFoundError:
        return []
    except ValueError:
        try:
            pathmap.replace(fn, fn + ".corrupt")
        except OSError:
            return None
        return []
    except OSError:
        return None


def _change(fn, written: list | None = None):
    """Apply fn(list) -> list to the file's entries under the lock; never raises (the list is a convenience).
    written: True is appended to it once the change is in the file."""
    try:
        with _Lock():
            cur = _read_for_change()
            if cur is None:
                return read()
            items = fn(cur)
            _write(items)
            if written is not None:
                written.append(True)
            return items
    except (OSError, TimeoutError):
        return read()


def add(root: str, name: str | None = None) -> list[dict]:
    """Remember a project (moved to the top)."""
    r = _norm(root)
    e = dict(root=r, opened=time.time(), host=socket.gethostname())
    if name:
        e["name"] = name
    return _change(lambda items: [e] + [x for x in items if _norm(x["root"]) != r])


def forget(root: str) -> list[dict]:
    """Drop a project from the list (its folder is not touched)."""
    r = _norm(root)
    return _change(lambda items: [x for x in items if _norm(x["root"]) != r])


def adopt(old_file: str):
    """Merge an older per-dashboard projects.json (kept where it is) into the user's list, once per file."""
    try:
        with open(old_file, encoding="utf-8") as fh:
            old = [x for x in json.load(fh).get("projects", []) if isinstance(x, dict) and x.get("root")]
    except (OSError, ValueError):
        return
    mark = os.path.join(config_dir(), ".adopted")
    try:
        done = set(open(mark, encoding="utf-8").read().split("\n"))
    except OSError:
        done = set()
    key = _norm(old_file)
    if key in done:
        return

    def merge(items):
        have = {_norm(x["root"]) for x in items}
        extra = [dict(x, root=_norm(x["root"])) for x in old if _norm(x["root"]) not in have]
        return sorted(items + extra, key=lambda x: -float(x.get("opened") or 0))
    written: list = []
    _change(merge, written)
    if not written:                                  # (lock busy, list unreadable now: merged by a later adopt)
        return
    try:
        with open(mark, "a", encoding="utf-8") as fh:
            fh.write(key + "\n")
    except OSError:
        pass
