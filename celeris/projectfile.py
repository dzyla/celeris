# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""project.json: one way to read and change it.

The file holds the project's name, where it was made (real_root: what storage may delete through links), the format of
its particle stacks, its sample, presets, workflows, cluster lanes, scratch setting and review gate. Seven modules
wrote it, each reading the whole file, changing its own key and writing the whole file back, with no lock between them
(two of them under the same temporary name), and each took a file it could not read as an empty one: a file read cut
short (replaced on another machine and read through a network mount, as Project._summary_file meets it) or two saves at
once left project.json with the last writer's key alone.

    read(root)            the file as a dict; {} without one or when it cannot be read (readers never fail over it)
    change(root, fn)      fn(d) changes the dict in place (its return value is ignored); written atomically. One change at a
                          time per project: a thread lock and a flock on project.json.lock (where the file system has
                          one). A file that is there and cannot be read after RETRIES tries raises Unreadable and
                          nothing is written. An exception of fn leaves the file as it was.
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from . import pathmap

NAME = "project.json"
RETRIES = 4                 # reads of a file that does not parse (a network mount's cached size), RETRY_S apart
RETRY_S = 0.5

_guard = threading.Lock()
_locks: dict = {}           # real path of the project -> RLock (threads of one process: flock is per open file)


class Unreadable(ValueError):
    """project.json exists and is not a JSON object: not replaced by a change."""


def path(root) -> str:
    return os.path.join(str(getattr(root, "root", root)), NAME)


def _load(p: str, strict: bool) -> dict:
    last = None
    for attempt in range(RETRIES if strict else 1):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict):
                return d
            last = ValueError("not a JSON object")
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            last = e
        if strict and attempt + 1 < RETRIES:
            time.sleep(RETRY_S)
    if strict:
        raise Unreadable(f"{p} cannot be read ({type(last).__name__}: {last}): not changed - a change would replace "
                         "the project's name, sample, presets and storage record with an empty file")
    return {}


def read(root) -> dict:
    return _load(path(root), strict=False)


@contextmanager
def _locked(p: str):
    key = os.path.realpath(p)
    with _guard:
        lk = _locks.setdefault(key, threading.RLock())
    with lk:
        fh = None
        try:
            from . import flocks as fcntl
            fh = open(p + ".lock", "a")                # noqa: SIM115 - held to the end of the block
            fcntl.flock(fh, fcntl.LOCK_EX)
        except OSError:                              # (a file system without locks; a folder not writable:
            if fh is not None:                       # the thread lock alone, as before)
                fh.close()
                fh = None
        try:
            yield
        finally:
            if fh is not None:
                fh.close()                           # (closing it gives the flock back)


def change(root, fn) -> dict:
    p = path(root)
    with _locked(p):
        d = _load(p, strict=True)
        fn(d)                                        # (in place; what fn returns is ignored: d.pop(...) returns a value)
        tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=1)
            pathmap.replace(tmp, p)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        return d
