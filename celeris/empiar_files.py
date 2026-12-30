# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Download from EMPIAR (empiar.py), the files on disk: the destination, what is already there, stale parts, free
space, progress, published checksums, one file's part and sidecar (_File)."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "empiar")          # (this file's code runs in empiar's namespace: modparts.include)

import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

from . import tutorial as _tut
from .project import Project
from .empiar_entry import DownloadError, PUBLISH_S, SEG_MIN, Stopped, _gb, ftp_root, http_root
from .empiar_listing import Item, _norm


# ------------------------------------------------------------------------------------------------- disk
def default_dest(project: Project | None, eid: str) -> str:
    return os.path.join(project.root if project is not None else os.getcwd(), "downloads", f"EMPIAR-{eid}")


def resolve_dest(project: Project | None, dest: str, eid: str) -> str:
    if not str(dest or "").strip():
        return default_dest(project, eid)
    from .moviejobs import _wsl
    p = _wsl(dest)
    if not os.path.isabs(p):
        p = project.abs(p) if project is not None else os.path.abspath(p)
    return os.path.abspath(p)


def _probe(path: str) -> str:
    p = path
    while p and not os.path.isdir(p):
        up = os.path.dirname(p)
        if up == p:
            break
        p = up
    return p or "/"


def _rounding(size: int) -> float:
    """How far a rounded listing size ("1.1M", "54M": _size) may lie from the file's: half its last digit's step."""
    unit = 1
    while unit * 1024 <= size and unit < 1024 ** 4:
        unit *= 1024
    return unit * (0.05 if size < 10 * unit else 0.5) + 1


def present_bytes(dest: str, items) -> int:
    """Bytes of these files already in dest (whole files at their size, segments a .part.json records, a .part's
    length): what a start does not fetch again. Stats only these files."""
    n = 0
    try:                                                     # (a file checked before at its size and mtime is kept)
        with open(os.path.join(dest, _tut.VERIFIED), encoding="utf-8") as fh:
            rec = json.load(fh)
        rec = rec if isinstance(rec, dict) else {}
    except (OSError, ValueError):
        rec = {}
    for i in items:
        full = os.path.join(dest, *i.path.split("/"))
        try:
            st = os.stat(full)
            v = rec.get(i.path)
            if isinstance(v, list) and len(v) > 1 and v[0] == st.st_size and v[1] == st.st_mtime_ns:
                n += st.st_size
                continue
            if i.size is None or st.st_size == i.size or (i.approx and abs(st.st_size - i.size) <= _rounding(i.size)):
                n += st.st_size                              # (what _already keeps: another size is fetched again)
                continue
        except OSError:
            pass
        side = _sidecar(full + ".part")                      # (only what a start keeps: _File.plan)
        ss = side.get("size") if side else None
        if side and os.path.exists(full + ".part") and (i.size is None or ss == i.size or (
                i.approx and isinstance(ss, int) and abs(ss - i.size) <= _rounding(i.size))):
            n += sum(s[2] for s in side.get("segments", []))
    return n


def _regular(st) -> bool:
    import stat as _stat
    return _stat.S_ISREG(st.st_mode)


def _stale_part(dest: str, i) -> tuple[str, int] | None:
    """(path, bytes on disk) of i's .part when a start removes it (its .part.json is for another size: _File.plan),
    else None - also for a .part without a .part.json (not shown to be Celeris's: kept, the file refused), outside the
    download folder through a link (data/ a link or junction elsewhere) or not a plain file. Bytes: allocated blocks
    where the file system tells, else the length."""
    full = os.path.join(dest, *i.path.split("/"))
    part = full + ".part"
    base = os.path.realpath(dest)
    if os.path.realpath(part) != os.path.join(base, *i.path.split("/")) + ".part":   # (no link below the folder - out
        return None                                      # of it or inside it: the cleanup follows none, so none counts)
    try:
        st = os.lstat(part)
    except OSError:
        return None
    if not _regular(st):
        return None
    if os.path.exists(full) and (i.size is None or i.approx or os.path.getsize(full) == i.size):
        return None                                         # (the file is in place: its .part is not looked at)
    side = _sidecar(part)
    if not side or i.size is None or i.approx or side.get("size") == i.size:
        return None
    blocks = getattr(st, "st_blocks", None)
    return part, (min(st.st_size, blocks * 512) if blocks is not None else st.st_size)


def stale_part_bytes(dest: str, items) -> int:
    """Disk space the .part files a start removes hold (_stale_part): freed before anything is fetched
    (_remove_stale_parts)."""
    return sum(x[1] for x in (_stale_part(dest, i) for i in items) if x)


def _remove_stale_parts(dest: str, items) -> None:
    """The .part files a start removes (_stale_part), removed before anything is fetched: the space check counted
    them as free."""
    for i in items:
        x = _stale_part(dest, i)
        if x:
            with contextlib.suppress(OSError):
                _unlink_inside(dest, os.path.relpath(x[0], dest))
            if not os.path.lexists(x[0]):              # (the record only after its .part: a .part left without one -
                with contextlib.suppress(OSError):     # a Windows sharing violation - is refused by the next start)
                    _unlink_inside(dest, os.path.relpath(x[0] + ".json", dest))


def _remove_part(part: str) -> None:
    """A .part and then its record - the record only once the .part is gone (a .part kept without its record, as after
    a Windows sharing violation, is refused by the next start: it would need a hand to move it)."""
    with contextlib.suppress(OSError):
        os.remove(part)
    if not os.path.lexists(part):
        with contextlib.suppress(OSError):
            os.remove(part + ".json")


def _unlink_inside(dest: str, rel: str) -> None:
    """Remove dest/rel, never through a link: each folder below dest opened without following links (a data/ swapped
    for a link after the check fails here). Where folders cannot be opened so (Windows), by name after the check."""
    parts = rel.replace(os.sep, "/").split("/")
    if ".." in parts or not parts[-1]:
        return
    if not (os.unlink in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")):
        os.remove(os.path.join(dest, *parts))
        return
    fd = os.open(dest, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for p in parts[:-1]:
            nfd = os.open(p, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nfd
        a, b = os.fstat(fd), os.stat(os.path.join(dest, *parts[:-1]) if parts[:-1] else dest)
        if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):   # (the folder moved away since it was opened: not there)
            raise OSError(f"{rel}: its folder moved while it was removed")
        os.unlink(parts[-1], dir_fd=fd)
    finally:
        os.close(fd)


def space(dest: str, items, method: str = "https") -> dict:
    """What the download needs on disk at dest against what is free there (rounded sizes count 2 % more); over https /
    ftp the partial files a start removes count as free (aspera leaves them)."""
    total = sum(i.size or 0 for i in items)
    have = present_bytes(dest, items)
    margin = 1.02 if any(i.approx for i in items) else 1.0
    need = max(0, int((total - have) * margin))
    probe = _probe(dest)
    free = shutil.disk_usage(probe).free
    stale = stale_part_bytes(dest, items) if str(method or "https").lower() in ("https", "ftp") else 0
    ok = free + stale >= need
    msg = "" if ok else (f"{probe} has {_gb(free)} free" + (f" (+{_gb(stale)} of partial files fetched again)"
                                                             if stale else "")
                         + f"; this download needs {_gb(need)} ({_gb(total)} in {len(items)} files, {_gb(have)} "
                         "already there)")
    return dict(total_bytes=total, already_bytes=have, need_bytes=need, free_bytes=free, reclaim_bytes=stale, ok=ok,
                checked=probe, approx=margin > 1, message=msg)


# ------------------------------------------------------------------------------------------------- progress
class Progress:
    """The download's state for the page / the terminal: bytes, files, speed over 20 s, ETA, active files."""

    def __init__(self, files_total: int, bytes_total: int, method: str):
        self.lock = threading.Lock()
        self.d = dict(state="running", phase="download", method=method, files_total=files_total, files_done=0,
                      files_failed=0, bytes_total=bytes_total, bytes_done=0, speed_mb_s=0.0, eta_s=None, active=[],
                      started=time.time(), updated=time.time(), error="", via_ftp=0)
        self.window = [(time.time(), 0)]
        self.active = {}

    def have(self, n: int):
        """Bytes found on disk (or taken back): the total moves, the speed does not."""
        with self.lock:
            self.d["bytes_done"] += n
            self.window = [(t, b + n) for t, b in self.window]

    def add(self, n: int, name: str | None = None):
        with self.lock:
            self.d["bytes_done"] += n
            if name in self.active:
                self.active[name][0] += n

    def resize(self, old: int | None, new: int):
        with self.lock:
            self.d["bytes_total"] += new - (old or 0)

    def start_file(self, name: str, done: int, size):
        with self.lock:
            self.active[name] = [done, size]

    def end_file(self, name: str, ok: bool = True):
        with self.lock:
            self.active.pop(name, None)
            self.d["files_done" if ok else "files_failed"] += 1

    def set(self, **k):
        with self.lock:
            self.d.update(k)

    def snapshot(self) -> dict:
        with self.lock:
            now, done = time.time(), self.d["bytes_done"]
            self.window.append((now, done))
            while len(self.window) > 2 and now - self.window[0][0] > 20:
                self.window.pop(0)
            t0, b0 = self.window[0]
            sp = (done - b0) / max(now - t0, 1e-3)
            self.d["speed_mb_s"] = round(sp / 1e6, 2)
            left = max(0, self.d["bytes_total"] - done)
            self.d["eta_s"] = round(left / sp) if sp > 1e3 and self.d["state"] == "running" else None
            self.d["active"] = [dict(name=k, done=v[0], size=v[1]) for k, v in list(self.active.items())[:12]]
            self.d["n_active"] = len(self.active)
            self.d["updated"] = now
            return json.loads(json.dumps(self.d))


def describe(d: dict) -> str:
    eta = d.get("eta_s")
    return (f"{d.get('files_done', 0)} of {d.get('files_total', 0)} files, {_gb(d.get('bytes_done', 0))} of "
            f"{_gb(d.get('bytes_total', 0))}, {d.get('speed_mb_s', 0):.1f} MB/s"
            + (f", {eta / 60:.0f} min left" if eta else "") + (f", {d['files_failed']} failed" if d.get("files_failed") else ""))


# ------------------------------------------------------------------------------------------------- checksums
def parse_checksums(text: str, base: str = "", into: dict | None = None) -> dict:
    """'<hex>  <path>' lines (md5sum / sha1sum / sha256sum, or 'MD5 (path) = hex') -> {entry path: (algo, hex)}, added
    to `into` (the checksums of several files). Paths are read relative to the checksum file's folder (base); a path
    that starts with base is kept as "~path" too (data/md5.txt listing data/x.tif: written from the entry's folder),
    and the file name as "*name" (paths written elsewhere) - a name listed with two different checksums (data/a/gain.mrc,
    data/b/gain.mrc) matches by name no more (None): one file's checksum failed the other, which was removed and
    fetched again on every resume. Look a file up with published()."""
    out = {} if into is None else into
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"^(?:MD5|SHA1|SHA256)\s*\((.+)\)\s*=\s*([0-9a-fA-F]+)$", line)
        if m:
            path, h = m.group(1), m.group(2)
        else:
            m = re.match(r"^([0-9a-fA-F]{32}|[0-9a-fA-F]{40}|[0-9a-fA-F]{64})\s+\*?(.+)$", line)
            if not m:
                continue
            h, path = m.group(1), m.group(2)
        algo = {32: "md5", 40: "sha1", 64: "sha256"}.get(len(h))
        if not algo:
            continue
        v = (algo, h.lower())
        p = _norm(path)
        out[_norm((base + "/" if base else "") + p)] = v
        root_rel = base and (p + "/").startswith(_norm(base) + "/")   # (written from the entry's folder)
        for k in (("~" + p) if root_rel else None, "*" + p.rsplit("/", 1)[-1]):
            if k is not None:
                out[k] = v if out.get(k, v) == v else None        # (two different checksums: neither)
    return out


def published(sums: dict, rel: str):
    """(algo, hex) of an entry file's published checksum, None when there is none (or only an ambiguous one)."""
    return sums.get(rel) or sums.get("~" + rel) or sums.get("*" + rel.rsplit("/", 1)[-1])


def _hash(path: str, algo: str, stop) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while True:
            if stop.is_set():
                raise Stopped()
            b = f.read(1 << 22)
            if not b:
                return h.hexdigest()
            h.update(b)


# ------------------------------------------------------------------------------------------------- https / ftp
_datasync = getattr(os, "fdatasync", os.fsync)     # (the data and the size; a .part's other metadata need not wait)


def _durable(path: str, text: str):
    """text written to path through a temporary file that is fsynced before the rename (a crash leaves the old record
    or the new one whole, never a renamed empty file)."""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        from . import pathmap
        pathmap.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


def _sidecar(part: str) -> dict | None:
    try:
        with open(part + ".json", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


HASH_BLOCK = 8 << 20     # a segment's bytes are checksummed (CRC-32) in blocks of this size from its start, recorded
                         # in the .part.json beside the segments, and checked when a download resumes


def _crc_range(f, start: int, n: int) -> int:
    f.seek(start)
    c = 0
    while n > 0:
        b = f.read(min(n, 1 << 22))
        if not b:
            return -1                                  # (shorter than recorded: never matches)
        c = zlib.crc32(b, c)
        n -= len(b)
    return c


class _File:
    """One file being fetched: its segments [start, end, done], its .part and .part.json.
    Crash safety (after a machine crash the record can reach the disk while some of the data pages it counts do
    not; the .part has its full length, so they would read as zeros and a resume would publish the file as done): the .part
    is fsynced before each record that counts its bytes, the record itself is fsynced before its rename, and each
    segment's bytes carry CRC-32s per HASH_BLOCK (sums: [[block crcs], crc of the rest] per segment) that a resume
    checks - a segment goes on from its first block that does not match (dropped: the bytes fetched again)."""

    def __init__(self, item: Item, dest: str, eid: str):
        self.item, self.rel = item, item.path
        self.full = os.path.join(dest, *item.path.split("/"))
        base = os.path.realpath(dest)
        if not os.path.realpath(self.full).startswith(base.rstrip(os.sep) + os.sep):
            raise ValueError(f"{item.path!r} is outside the download folder: not fetched")
        self.part = self.full + ".part"
        q = "/".join(urllib.parse.quote(p) for p in item.path.split("/"))
        self.https, self.ftp = http_root(eid) + q, ftp_root(eid) + item.path
        self.size = item.size if not item.approx else None
        self.etag = ""
        self.sum_checked = False                       # (a published checksum checks the whole file: _download_http)
        self.mode = "https"                            # (ftp once https failed: the whole file from FTP, never joined)
        self.size_at_end = False
        self.restarts = 0
        self.lost = None                               # (an Event set when the download lost its folder: nothing more
                                                       # is written - the folder is another download's now)
        self.validator = ""                            # (the strong ETag, else Last-Modified, of the answer whose bytes
        self.segs: list[list] = []                     # the .part holds: a resume sends it as If-Range)
        self.host_validator = ""                       # (HEAD's name of the host's copy at this start: plan)
        self.lock = threading.Lock()
        self.gen = 0
        self.remaining = 0
        self.failed = ""
        self.via = set()
        self.saved = 0.0
        self.fd = None
        self.sums: list[list] = []                     # per segment [[CRC-32 of each whole HASH_BLOCK], CRC of the rest]
        self._run: list[list] = []                     # per segment [running CRC, bytes in the current block]
        self.dropped = 0                               # bytes a resume found not matching their checksums
        self.sync_error = None                         # a failed sync of the .part: it is not published

    def _fresh_sums(self):
        self.sums = [[[], 0] for _ in self.segs]
        self._run = [[0, 0] for _ in self.segs]

    def crc_ahead(self, k: int, b):
        """Segment k's checksum state with b (to be written at the end of its bytes) added - computed outside the
        file's lock (only that segment's worker changes its state; zlib releases the GIL), set by crc_apply under the
        lock with the write. None when a reset took segment k away meanwhile."""
        try:
            crc, n = self._run[k]
        except IndexError:
            return None
        done = []
        mv = memoryview(b)
        while len(mv):
            part = mv[:HASH_BLOCK - n]
            crc = zlib.crc32(part, crc)
            n += len(part)
            mv = mv[len(part):]
            if n == HASH_BLOCK:
                done.append(crc)
                crc, n = 0, 0
        return crc, n, done

    def crc_apply(self, k: int, st) -> None:
        crc, n, done = st
        self._run[k] = [crc, n]
        self.sums[k][0].extend(done)
        self.sums[k][1] = crc

    def save(self, force=False) -> bool:
        """The .part.json now (force) or at most every PUBLISH_S; whether it was written. The state is taken, the .part
        fsynced (every byte the record counts is on the disk before it), then the record written - under the lock and
        only if no reset came between (a reset writes its own)."""
        if not force and time.time() - self.saved < PUBLISH_S:
            return False
        if self.lost is not None and self.lost.is_set():
            return False
        with self.lock:
            gen = self.gen
            d = dict(size=self.size, etag=self.etag, validator=self.validator,
                     size_at_end=self.size_at_end, mode=self.mode,
                     segments=[list(s) for s in self.segs], url=self.https,
                     sums=[[list(b), t] for b, t in self.sums] if len(self.sums) == len(self.segs) else None)
            self.saved = time.time()
        try:
            if os.path.exists(self.part) and any(s[2] for s in d["segments"]):
                fd = os.open(self.part, os.O_RDWR | getattr(os, "O_BINARY", 0))
                try:
                    _datasync(fd)
                finally:
                    os.close(fd)
        except OSError as e:
            if getattr(e, "errno", None) not in (errno.ENOENT,):    # (a write-back error is reported once, to the
                self.sync_error = e                                  # descriptor open then: the file is never published)
            return False
        with self.lock:
            if gen != self.gen or (self.lost is not None and self.lost.is_set()):
                return False
            try:
                _durable(self.part + ".json", json.dumps(d))
                return True
            except OSError:
                return False

    def _verify(self, side) -> None:
        """A resume: each segment's recorded bytes checked against its recorded checksums; it goes on from its first
        block that does not match (the bytes from there fetched again: dropped). A record without checksums counts
        no bytes."""
        sums = side.get("sums")
        sums = sums if isinstance(sums, list) and len(sums) == len(self.segs) else [[[], None]] * len(self.segs)
        self.sums, self._run, self.dropped = [], [], 0
        with open(self.part, "rb") as f:
            for seg, rec in zip(self.segs, sums):
                a, n = int(seg[0]), int(seg[2])
                try:
                    blocks, tail = [int(x) for x in rec[0]], rec[1]
                except (TypeError, ValueError, IndexError):
                    blocks, tail = [], None
                good, crcs, run = 0, [], [0, 0]
                whole = n // HASH_BLOCK
                for i in range(whole):
                    if i >= len(blocks) or _crc_range(f, a + i * HASH_BLOCK, HASH_BLOCK) != blocks[i]:
                        break
                    crcs.append(blocks[i])
                    good += HASH_BLOCK
                else:
                    rest = n - whole * HASH_BLOCK
                    if rest and tail is not None:
                        c = _crc_range(f, a + whole * HASH_BLOCK, rest)
                        if c == tail:
                            good, run = n, [c, rest]
                self.dropped += n - good
                seg[2] = good
                self.sums.append([crcs, run[0]])
                self._run.append(run)

    def plan(self, n_conn: int, head) -> int:
        """Segments from the .part.json (resume), or new; bytes already here."""
        side = _sidecar(self.part)
        got = tuple(head()) if head else (self.size, "")
        size, etag = got[0], got[1]
        # what names the host's copy now (a strong ETag, else Last-Modified; "" when HEAD said neither or failed)
        self.host_validator = (got[2] if len(got) > 2 else _strong(etag)) or ""
        if size is None and side and side.get("size") and not side.get("size_at_end"):   # (HEAD failed this time: the
            # parts' own record - unless that size was only where a stream without one ended)
            size, etag = side["size"], side.get("etag") or ""
        if size is not None:
            self.size = size
        self.etag = etag or ""
        self.validator = _strong(self.etag)
        if self._resumable(side):
            self.segs = [list(s) for s in side["segments"]]
            self.validator = side.get("validator") or _strong(side.get("etag") or "")
            self.size_at_end = bool(side.get("size_at_end"))
            self._verify(side)
        else:                                          # (a .part without its record - an older run, another tool -
            # is never a prefix: nothing shows it holds no holes or zeros. st_blocks is wrong on compressed ZFS, NFS,
            # DrvFS and APFS and absent on Windows, where an extended file is zeros, not holes; and a file grown on the
            # host since made an old segmented .part look like a shorter prefix. Nor is it removed: Celeris writes the
            # record before the .part, so one without it is not shown to be Celeris's - kept, the file not fetched)
            if side is None and os.path.lexists(self.part):
                raise OSError(f"{self.rel}.part is kept: it has no .part.json, so it is not a partial download of "
                              "Celeris. Move or remove it, then resume to fetch the file")
            _remove_part(self.part)
            if os.path.exists(self.part + ".json"):    # (a record that is not this start's would count its bytes later)
                raise OSError(f"{self.part}.json of an earlier start could not be removed")
            if self.size is not None and self.size >= 2 * SEG_MIN and n_conn > 1 and (self.validator or self.sum_checked):
                # (segments at once only when the copy is named or a checksum checks the whole: else two copies)
                n = int(min(n_conn, max(2, self.size // SEG_MIN)))
                step = -(-self.size // n)
                self.segs = [[a, min(a + step, self.size), 0] for a in range(0, self.size, step)]
            else:
                self.segs = [[0, self.size, 0]]
            self._fresh_sums()
        os.makedirs(os.path.dirname(self.full), exist_ok=True)
        new = not os.path.exists(self.part)          # (the record before the .part: what shows a .part is Celeris's
        saved = self.save(force=True) if new or len(self.segs) > 1 else True             # at the next start)
        if new and not saved:                         # (a .part without its record is refused by the next start)
            raise OSError(f"{self.rel}.part.json could not be written: nothing fetched (check the folder's space and "
                          "permissions, then resume)")
        if new:
            open(self.part, "wb").close()
        if len(self.segs) > 1 and not saved and not os.path.exists(self.part + ".json"):
            self.segs = [[0, self.size, 0]]            # (the record first: killed before the extension, it says what is
            self._fresh_sums()
                                                       # here; none could be written - one segment, a .part without a
                                                       # record is then always a prefix)
        if len(self.segs) > 1 and os.path.getsize(self.part) < self.size:
            with open(self.part, "r+b") as f:
                f.truncate(self.size)                  # (sparse) room for every segment
        return sum(s[2] for s in self.segs)

    def _resumable(self, side) -> bool:
        """Whether a .part and its record go on: the same size and ETag as the host's now, every recorded range within
        the .part's length (a record written before a truncation names bytes that are not there), and the bytes
        already there tied to the answer they came from (a validator: without one, a changed copy on the host would
        be joined to them)."""
        if not side or self.size is None or side.get("size") != self.size or not os.path.exists(self.part):
            return False
        if (side.get("mode") or "https") != self.mode and not self.sum_checked:   # (bytes of the other protocol: two
            return False                                                         # copies, nothing to tell them apart)
        if side.get("url") and side["url"] != self.https:   # (another URL - a mirror: ETags name versions of one
            return False                                     # resource only)
        if side.get("etag") and self.etag and side["etag"] != self.etag:
            return False
        if self.validator and side.get("validator") and side["validator"] != self.validator:
            return False                                     # (the bytes came from another copy than the host's now:
                                                             # a restarted GET keeps its answer's ETag only there)
        host = self.host_validator
        if host and side.get("validator") and side["validator"] != host:
            return False                                     # (a GET that named its copy by Last-Modified only)
        try:
            segs = [(int(a), None if e is None else int(e), int(n)) for a, e, n in side["segments"]]
            length = os.path.getsize(self.part)
        except (KeyError, TypeError, ValueError, OSError):
            return False
        if any(n < 0 or a + n > length or (e is not None and a + n > e) for a, e, n in segs):
            return False
        if segs and all(e is not None and a + n == e for a, e, n in segs) and not self.sum_checked \
                and not (host.startswith('"') and side.get("validator") == host):     # (a strong ETag: quoted)
            # every byte here and no GET left to ask If-Range: published as it is only when the host's copy now has the
            # strong ETag the bytes came with, or a checksum checks them - else fetched again (Last-Modified has a
            # second's resolution: a same-size copy made within it would pass)
            return False
        return not any(n for _, _, n in segs) or self.sum_checked or \
            bool(side.get("validator") or _strong(side.get("etag") or ""))   # (a checksum checks a join at the end)

    def reset_single(self, gen: int, mode: str | None = None):
        """The server sent the whole file to a range request (or it changed): one segment from the start. None when
        another segment of the same file has done it already (gen moved on)."""
        with self.lock:
            if gen != self.gen:
                return None
            self.gen += 1                                # (every segment of the old plan stops at its next write:
            self.restarts += 1                           # each writes under this lock after checking gen)
            if mode:
                self.mode = mode
            done = sum(s[2] for s in self.segs)
            self.size, self.etag, self.validator = None, "", ""   # (a changed file: its size from the next answer)
            self.size_at_end = False
            self.segs = [[0, None, 0]]
            self._fresh_sums()
            self.remaining = 1
            try:                                         # (a record of the new plan, not none: the .part stays shown
                _durable(self.part + ".json", json.dumps(dict(       # to be Celeris's - a start keeps one without)
                    size=None, etag="", validator="", size_at_end=False, mode=self.mode, segments=[[0, None, 0]],
                    url=self.https, sums=[[[], 0]])))
                self.saved = time.time()
            except OSError as e:                         # (the old record and the .part stay as they were: emptied
                raise DownloadError(                     # under a record that names old segments, or with none, the
                    f"{self.rel}: its .part.json could not be rewritten ({e.strerror or e}); stopped before its .part "
                    "was emptied - resume fetches it again") from None   # next start could not use it)
            with open(self.part, "wb"):
                pass
        return done


def _strong(etag: str) -> str:
    """An ETag that may go in If-Range (a strong one), else ""."""
    etag = (etag or "").strip()
    return "" if not etag or etag.startswith("W/") else etag


def _validator(headers) -> str:
    """What names the copy an answer came from: its strong ETag, else its Last-Modified; "" when it has neither."""
    return _strong(headers.get("ETag") or "") or (headers.get("Last-Modified") or "").strip()
