# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Download from EMPIAR (empiar.py), one download per folder: the lock, its gate, the folder's claim by an entry."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "empiar")          # (this file's code runs in empiar's namespace: modparts.include)

import contextlib
import errno
import json
import os
import time

from . import tutorial as _tut
from .empiar_entry import DownloadError, MANIFEST
from .empiar_verify import _fs_offset_ns

LOCK = ".celeris_download.lock"         # in a download folder while a download writes it (host, pid, start, entry)
CLAIM = ".celeris_entry"                # in a download folder: the entry whose files it holds (made once, never changed)
LOCK_BEAT_S = 60.0                      # the lock's mtime is renewed this often
LOCK_CHECK_S = 5.0                      # and read this often: another download's record there stops this one
LOCK_STALE_S = 600.0                    # a lock of another host not renewed for this long: its download has ended
LOCK_CONFIRM_S = 0.5                    # a lock made is held when it is still there this long after (_hold)


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _lock_live(path: str, rec) -> bool:
    """Whether the download holding a lock runs: on this host by its pid and start time; elsewhere (or a lock still
    being written) while it is renewed - its mtime against the folder's clock. A lock whose age cannot be measured
    (its stat fails) is taken as running: a failed check never makes a lock ended."""
    from .catalogdb import _alive, _host
    if isinstance(rec, dict) and rec.get("host") == _host() and rec.get("pid"):
        return _alive(rec)
    try:
        age = time.time() + (_fs_offset_ns(os.path.dirname(path)) or 0) / 1e9 - os.stat(path).st_mtime
    except OSError:
        return True
    return age < LOCK_STALE_S


GATE = ".celeris_download.gate"         # in a download folder: never removed; its file lock serialises lock changes
GATE_WAIT_S = 60.0                      # a start waits this long for another's look at the lock (seconds at most)


@contextlib.contextmanager
def _gate(dest: str):
    """The folder's gate, held while a start makes, judges, takes over or removes the download lock, so no two starts
    change it at once (a start paused between its last look and its takeover could set aside a lock another had just
    made). Yields True when held; False where the file system cannot lock files (then a lock that has ended is not
    taken over: _hold). DownloadError when another start keeps it past GATE_WAIT_S."""
    gate = os.path.join(dest, GATE)
    try:                                                 # (group-writable: a folder shared by a group's accounts)
        fd = os.open(gate, os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0), 0o664)
    except PermissionError:
        try:                                             # (another account's gate without group write: a file lock
            fd = os.open(gate, os.O_RDONLY | getattr(os, "O_BINARY", 0))     # needs only a read descriptor)
        except OSError:
            yield False
            return
    except OSError:
        yield False
        return
    if hasattr(os, "fchmod"):
        with contextlib.suppress(OSError):
            if os.fstat(fd).st_uid == os.getuid():
                os.fchmod(fd, 0o664)                     # (the umask took group write off a new gate)
    held = False
    try:
        try:
            import fcntl

            def take():
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def let_go():
                fcntl.flock(fd, fcntl.LOCK_UN)
        except ImportError:                              # (Windows: a byte range lock, also on SMB shares)
            import msvcrt

            def take():
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

            def let_go():
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        t_end = time.monotonic() + GATE_WAIT_S
        while True:
            try:
                take()
                held = True
                break
            except OSError as e:
                if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES, getattr(errno, "EDEADLOCK", -1),
                                   errno.EDEADLK):
                    break                                # (ENOLCK, EOPNOTSUPP ...: no file locks here)
            if time.monotonic() > t_end:
                raise DownloadError(f"{dest}: another start kept the folder's download lock busy for "
                                    f"{GATE_WAIT_S:.0f} s; try again")
            time.sleep(0.05)
        yield held
    finally:
        if held:
            with contextlib.suppress(OSError):
                let_go()
        os.close(fd)


def _hold(dest: str, eid: str) -> tuple[str, dict]:
    """The folder's lock for this download (O_CREAT | O_EXCL: one process wins, also on network file systems without
    locks); a lock of a download that has ended is taken over - under the folder's gate (_gate), and only where the
    file system can lock files. DownloadError when another download writes there."""
    with _gate(dest) as gated:
        return _hold_gated(dest, eid, gated)


def _hold_gated(dest: str, eid: str, gated: bool) -> tuple[str, dict]:
    from .catalogdb import _host, _proc_start
    path = os.path.join(dest, LOCK)
    me = dict(host=_host(), pid=os.getpid(), start=_proc_start(os.getpid()), entry=str(eid), time=time.time())
    import uuid
    for _ in range(5):
        with contextlib.suppress(FileExistsError):
            _create(path, me)
        other = _read_json(path)
        if other is None or not isinstance(other, dict):
            try:
                os.lstat(path)
            except FileNotFoundError:                    # (gone meanwhile: made again next round)
                continue
            except OSError:                              # (there, but not readable: refused as below)
                pass
            # (empty, cut short or unreadable: whose it is cannot be known - never taken over)
            raise DownloadError(f"{dest}: its download lock {path} cannot be read as a record (being written by "
                                "another start, or left empty or cut short, or not readable). It is not taken over: "
                                f"once no download of this folder is running on any machine, delete {path} by hand, "
                                "then start again")
        if other == me:                                  # (made now, or put back by a start that set it aside) held
            time.sleep(LOCK_CONFIRM_S)                   # once it is still there after the moment another start takes
            if _read_json(path) == me:                   # to look at a lock it set aside and put it back: one taken
                return path, me                          # meanwhile by a third start (made while ours was aside) is
            continue                                     # that start's - this one goes round again and is refused
        if _lock_live(path, other):
            o = other if isinstance(other, dict) else {}
            raise DownloadError(f"{dest}: another download (EMPIAR-{o.get('entry', '?')}, pid {o.get('pid', '?')} on "
                                f"{o.get('host', '?')}) is writing this folder; wait for it to end, or choose "
                                "another folder")
        if not gated:
            raise DownloadError(f"{dest}: the lock of a download that has ended is there ({LOCK}), and this file "
                                "system cannot lock files, so it is not taken over automatically. Make sure no "
                                "download writes this folder, remove that file, then start again")
        o = other if isinstance(other, dict) else {}
        if o.get("host") != me["host"]:
            # (another computer's download, or a record that names none: not renewed is not shown to have ended - a
            # paused or cut-off writer there can go on writing, and a gate is not shared by every network file system)
            raise DownloadError(f"{dest}: a download on {o.get('host') or 'another computer'} (pid {o.get('pid', '?')}) "
                                f"held this folder and has not renewed its lock for {LOCK_STALE_S / 60:.0f} minutes. "
                                f"If it has ended, remove {path} by hand, then start again")
        aside = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}"   # (ended: set aside by an atomic rename - one start
        if _read_json(path) != other:                            # gets it - and looked at there: a live lock another
            continue                                             # start made meanwhile is put back, never removed)
        try:
            os.rename(path, aside)
        except OSError:
            time.sleep(0.05)
            continue
        if _read_json(aside) == other:
            with contextlib.suppress(OSError):
                os.remove(aside)
        else:
            with contextlib.suppress(OSError):
                os.link(aside, path)                             # (back, unless yet another start holds it now)
            with contextlib.suppress(OSError):
                os.remove(aside)
        time.sleep(0.05)
    raise DownloadError(f"{dest}: its download lock could not be taken")


def _create(path: str, rec: dict) -> None:
    """The lock file made with rec (O_CREAT | O_EXCL); FileExistsError when there is one."""
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
        fh.flush()
        with contextlib.suppress(OSError):
            os.fsync(fh.fileno())


def _release(path: str, me: dict) -> None:
    """The lock removed - only while it is still this download's (one taken over after this one was judged ended
    stays); under the folder's gate, as every change of the lock."""
    try:
        with _gate(os.path.dirname(path)):
            _release_gated(path, me)
    except DownloadError:                                # (the gate busy past its wait: the lock stays; this host's
        pass                                             # next start sees its process ended and takes it over)


def _release_gated(path: str, me: dict) -> None:
    import uuid
    if _read_json(path) != me:
        return
    aside = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}"   # (set aside, then looked at: one taken over meanwhile
    try:                                                     # is put back, never removed)
        os.rename(path, aside)
    except OSError:
        return
    if _read_json(aside) != me:
        with contextlib.suppress(OSError):
            os.link(aside, path)
    with contextlib.suppress(OSError):
        os.remove(aside)


ENTRY_KEY = "/entry"                    # .verified.json: the entry whose files the folder holds (no file name: names are
                                        # relative paths)


def _claim_file(dest: str) -> str:
    """The entry .celeris_entry names ("" when there is none). One being written (O_EXCL, then its text) is waited for."""
    path = os.path.join(dest, CLAIM)
    for _ in range(40):
        try:
            with open(path, encoding="utf-8") as fh:
                t = fh.read().strip()
        except FileNotFoundError:
            return ""
        except OSError:                                  # (there, not readable: someone's - never taken as empty)
            return "?"
        if t:
            return t
        time.sleep(0.05)
    with contextlib.suppress(OSError):                   # (still empty: its maker was killed between making and writing
        os.remove(path)                                  # it - claims are made under the folder's lock, so not now)
    return ""


def _make_claim(dest: str, eid: str) -> str:
    """.celeris_entry made for eid unless it exists: a link of a written file (atomic, refused when it exists - also on
    NFS), else O_CREAT | O_EXCL and the text (a reader waits for it). The entry it names after."""
    import uuid
    path = os.path.join(dest, CLAIM)
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(str(eid))
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        except OSError:                                  # (no links on this file system)
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o644)
            except FileExistsError:
                pass
            else:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(str(eid))
    finally:
        with contextlib.suppress(OSError):
            os.remove(tmp)
    return _claim_file(dest)


def _claim(ver, dest: str, eid: str) -> None:
    """The folder for this entry only: one holding another entry's download is refused (same names in two entries -
    data/metadata.xml - were taken for each other with no request). The claim is a file made once across processes
    (_make_claim: two jobs starting in one empty folder at once - each process with its own record and lock - both
    claimed it); a folder of an older version is claimed by the entry its record or manifests name."""
    rec = _read_json(ver.path)                           # (as on disk now: another process may have written it)
    have = _claim_file(dest) or ver.d.get(ENTRY_KEY) or (rec.get(ENTRY_KEY) if isinstance(rec, dict) else None)
    if not have:                                         # (an older version's folder: the manifests it wrote)
        import glob
        ids = {os.path.basename(m)[len("EMPIAR-"):-len("_manifest.json")]
               for m in glob.glob(os.path.join(glob.escape(dest), MANIFEST.format(id="*")))}
        if ids and str(eid) not in ids:
            have = sorted(ids)[0]
    if have and str(have) != str(eid):
        raise DownloadError(f"{dest} holds the download of EMPIAR-{have}: choose another folder for EMPIAR-{eid} "
                            "(files of one name in two entries would be taken for each other)")
    got = _make_claim(dest, eid)                         # (made once: whoever made it first owns the folder)
    if got != str(eid):
        raise DownloadError(f"{dest} holds the download of EMPIAR-{got}: choose another folder for EMPIAR-{eid} "
                            "(files of one name in two entries would be taken for each other)")
    if ver.d.get(ENTRY_KEY) != eid:
        with ver.lock:
            ver.d[ENTRY_KEY] = eid
            with contextlib.suppress(OSError):
                _tut._atomic(ver.path, json.dumps(ver.d, indent=0))
