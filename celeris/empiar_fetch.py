# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Download from EMPIAR (empiar.py), HTTPS / FTP transfer: ranges in segments, restarts, the move to FTP."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "empiar")          # (this file's code runs in empiar's namespace: modparts.include)

import contextlib
import ftplib
import http.client
import os
import queue
import re
import threading
import urllib.error
import urllib.parse
import urllib.request

from . import pathmap
from . import netssl
from . import tutorial as _tut
from .empiar_entry import DownloadError, MAX_RESTARTS, RETRIES, SEG_MIN, Stopped, _urlopen
from .empiar_files import Progress, _File, _remove_part, _rounding, _validator, published
from .empiar_verify import _Settle, _already, _begin, _check, _forget, _head, _record, _remember, _ver_tag


class _Restart(Exception):
    pass


class _ToFtp(_Restart):
    """https failed for a segment: the whole file again from FTP (bytes of two copies are never joined)."""


def _pause(stop, seconds: float) -> bool:
    """The back-off between attempts; True when stopped meanwhile (tests make it instant)."""
    return stop.wait(seconds)


def _ftp_size(url: str):
    u = urllib.parse.urlparse(url)
    netssl.allowed()                                    # (the administrator's policy: downloads)
    f = ftplib.FTP(u.hostname, timeout=30)
    try:
        f.login()
        f.voidcmd("TYPE I")
        return f.size(u.path)
    finally:
        with contextlib.suppress(Exception):
            f.close()


def _chunks_https(f: _File, seg, stop):
    """(write position, chunks) for a segment over https; _Restart when the host ignores the range or has changed."""
    start, end, done = seg
    pos = start + done
    h = {}
    if pos or end is not None and f.size is not None and end < f.size:
        h["Range"] = f"bytes={pos}-" + ("" if end is None else str(end - 1))
        if f.validator:
            h["If-Range"] = f.validator                # (the host's copy changed: it sends the whole file, a restart)
        elif done and not f.sum_checked:
            raise _Restart()                           # (bytes here whose copy nothing names: from the start)
    r = _urlopen(f.https, h)
    if h and r.status != 206:
        r.close()
        raise _Restart()
    got = _validator(r.headers)
    with f.lock:                                       # (an answer of an older plan - before a restart or the move to
        current = f.mode != "ftp" and any(sg is seg for sg in f.segs)   # FTP - names nothing of the file now)
        changed = bool(current and f.validator and got and got != f.validator)
        if current and not f.validator and got:
            f.validator = got
    if changed:                                        # (a host ignoring If-Range: another copy's bytes)
        r.close()
        raise _Restart()
    total = None
    cr = r.headers.get("Content-Range") or ""
    m = re.search(r"/(\d+)\s*$", cr)
    if m:
        total = int(m.group(1))
    elif r.headers.get("Content-Length", "").isdigit():
        total = int(r.headers["Content-Length"]) + pos
    if total is not None and f.size is not None and total != f.size and current:
        r.close()
        raise _Restart()
    if f.size is None and total is not None and current:
        with f.lock:
            if f.size is None and any(sg is seg for sg in f.segs) and f.mode != "ftp":
                f.size = total
                seg[1] = total

    rd = getattr(r, "read1", None)

    def chunks():
        with contextlib.closing(r):
            while True:
                b = rd(1 << 20) if rd else r.read(1 << 18)     # (read1: what has come, not a whole MB)
                if not b:
                    return
                yield b
    return chunks()


def _chunks_ftp(f: _File, seg, stop):
    if f.size is None:
        f.size = _ftp_size(f.ftp)
        seg[1] = f.size
    restart, ch = _tut._read_ftp(f.ftp, seg[0] + seg[2], f.size, stop)
    return ch


def _pwrite(fd: int, b: bytes, pos: int) -> None:
    """All of b at pos: os.pwrite where it exists, else (Windows Python has none) seek + write on fd - each segment's
    own descriptor, called under its file's lock."""
    if hasattr(os, "pwrite"):
        while b:
            n = os.pwrite(fd, b, pos)
            b, pos = b[n:], pos + n
        return
    os.lseek(fd, pos, os.SEEK_SET)
    while b:
        n = os.write(fd, b)
        b = b[n:]


def _fetch_segment(f: _File, k: int, gen: int, stop, prog: Progress, ftp_fallback: bool, method: str) -> bool:
    """One segment into the .part; True when complete. Retries with back-off; https -> ftp after RETRIES."""
    order = ["ftp"] if method == "ftp" or f.mode == "ftp" else (["https", "ftp"] if ftp_fallback else ["https"])
    errors = []
    for via in order:
        fails = 0
        while fails < RETRIES:
            if stop.is_set():
                raise Stopped()
            with f.lock:                                 # (a restart makes one segment of the file: an older plan's
                if f.gen != gen or k >= len(f.segs):     # segment k is then gone)
                    return False
                seg = f.segs[k]
                moved = via == "ftp" and f.mode != "ftp"
            if moved:                                    # (from https to FTP: the whole file anew, its https segments
                raise _ToFtp()                           # stopped - FTP names no copy to join them to)
            try:
                ch = (_chunks_https if via == "https" else _chunks_ftp)(f, seg, stop)
                end = seg[1]
                fd = os.open(f.part, os.O_WRONLY | getattr(os, "O_BINARY", 0))   # (Windows: not text mode)
                try:
                    for b in ch:
                        if stop.is_set():
                            with contextlib.suppress(Exception):
                                ch.close()
                            raise Stopped()
                        if f.gen != gen:
                            with contextlib.suppress(Exception):
                                ch.close()
                            return False
                        pos = seg[0] + seg[2]            # (seg[2] and its checksums: changed by this worker only)
                        room = len(b) if end is None else max(0, end - pos)
                        b = b[:room]
                        st = f.crc_ahead(k, b)
                        with f.lock:                     # (a reset of the file cannot come between)
                            if f.gen != gen or (f.lost is not None and f.lost.is_set()) or st is None:
                                return False
                            _pwrite(fd, b, pos)
                            f.crc_apply(k, st)
                            seg[2] += len(b)
                        prog.add(len(b), f.rel)
                        fails = 0
                        f.save()
                        if end is not None and seg[0] + seg[2] >= end:
                            with contextlib.suppress(Exception):
                                ch.close()
                            break
                finally:
                    os.close(fd)
                    f.save(force=True)                   # (stopped, dropped or done: what is written, recorded)
                if via == "ftp":
                    f.via.add("ftp")
                if end is None:
                    end = seg[1] = seg[0] + seg[2]
                    if f.size is None:
                        f.size = end
                        f.size_at_end = True             # (no size from the host: the length the stream ended at)
                if seg[0] + seg[2] >= end:
                    f.save(force=True)
                    return True
                fails += 1
                errors.append(f"{via}: connection closed after {seg[2]:,} bytes")
            except (Stopped, _Restart):
                raise
            except (OSError, EOFError, ftplib.Error, urllib.error.URLError, ValueError, http.client.HTTPException) as e:
                fails += 1
                errors.append(f"{via}: {e}")
            if _pause(stop, min(2 ** fails, 30)):
                raise Stopped()
    raise DownloadError(f"{f.rel}: {errors[-1] if errors else 'no answer'}")


def _download_http(eid, items, dest, s, stop, prog: Progress, ver, sums, manifest, log, method, abort=None, lost=None):
    """Every item over https (ftp), `connections` segments at once; files finished in order of the list."""
    n_conn = max(1, int(s.connections))
    tasks: queue.Queue = queue.Queue(maxsize=n_conn * 2)
    errs, fail_run = [], [0]
    abort = abort or threading.Event()
    lock = threading.Lock()

    def finish(f: _File):
        try:
            if os.path.getsize(f.part) != f.size:
                raise DownloadError(f"{f.rel}: {os.path.getsize(f.part):,} bytes on disk, the host has {f.size:,}")
            it = f.item
            if f.size_at_end and not f.sum_checked and it.approx and it.size and abs(f.size - it.size) > _rounding(it.size):
                _remove_part(f.part)                       # (a stream without a size ended: a closed connection
                                                           # looks the same - the listing tells them apart)
                raise DownloadError(f"{f.rel}: {f.size:,} bytes came, the folder's listing gives about {it.size:,} "
                                    "(the connection closed early); removed, resume fetches it again")
            try:                                        # (every byte on the disk before it is published: a write-back
                if f.sync_error is not None:            # error - now or at a checkpoint - fails the file, kept to resume)
                    raise f.sync_error
                fd = os.open(f.part, os.O_RDWR | getattr(os, "O_BINARY", 0))
                try:
                    _datasync(fd)
                finally:
                    os.close(fd)
            except OSError as e:
                raise DownloadError(f"{f.rel}: its data could not be written to the disk ({e.strerror or e}); resume "
                                    "fetches what is missing") from None
            _forget(ver, f.rel)                         # (an older record of the name: never matched by this copy)
            before = _begin(f.part, ver)                # (settled: _Settle; rename keeps size and mtime)
            chk = _check(f.rel, f.part, sums, stop)
            if chk.get("ok") is False:
                _remove_part(f.part)
                if chk.get("by") == "decode":
                    raise DownloadError(f"{f.rel}: the file does not read as an image ({chk['why']}); removed, resume "
                                        "fetches it again")
                raise DownloadError(f"{f.rel}: {chk['algo']} does not match the published checksum "
                                    f"(expected {chk['expected'][:12]}..., got {chk['got'][:12]}...); removed, resume "
                                    "fetches it again")
            pathmap.replace(f.part, f.full)
            with contextlib.suppress(OSError):
                os.remove(f.part + ".json")
            _remember(ver, f.rel, f.full, _ver_tag(chk), before)
            _record(manifest, f.rel, f.full, f.size, chk, ("ftp" if "ftp" in f.via and method != "ftp" else method),
                    f.https if method != "ftp" else f.ftp)
            prog.end_file(f.rel, True)
            with lock:
                fail_run[0] = 0
        except DownloadError as e:
            prog.end_file(f.rel, False)
            with lock:
                errs.append(str(e))
            log(f"[empiar] {e}")

    def checked(f: _File):                              # (on a _Settle thread: what a worker did with it before)
        try:
            finish(f)
        except Stopped:
            stop.set()
        except Exception as e:                           # noqa: BLE001 - recorded, the others go on
            with lock:
                errs.append(f"{f.rel}: {type(e).__name__}: {e}")
            prog.end_file(f.rel, False)

    settle = _Settle(checked, n_conn, stop, ver)

    def worker():
        while True:
            t = tasks.get()
            if t is None:
                return
            f, k, gen = t
            try:
                while True:                              # (a restart is fetched here: put back into the queue, a
                    if f.failed or f.gen != gen:         # worker waited for room only the workers make - with one
                        break                            # connection, for itself)
                    try:
                        ok = _fetch_segment(f, k, gen, stop, prog, bool(s.ftp_fallback), method)
                    except _Restart as e:
                        to_ftp = isinstance(e, _ToFtp) or (f.restarts >= MAX_RESTARTS and bool(s.ftp_fallback)
                                                           and f.mode != "ftp" and method != "ftp")
                        back = f.reset_single(gen, "ftp" if to_ftp else None)   # (restarts used up over https: FTP)
                        if back is None:
                            break
                        prog.have(-back)
                        if f.restarts > MAX_RESTARTS + 1 or (f.restarts > MAX_RESTARTS and not to_ftp):
                            raise DownloadError(f"{f.rel}: started again from the beginning {f.restarts} times (the "
                                                "host ignores ranges or the file keeps changing)") from None
                        log(f"[empiar] {f.rel}: " + ("https failed: the whole file over FTP from the start" if to_ftp
                                                     else "the host sent the whole file (or it changed): from the start"))
                        with f.lock:
                            k, gen = 0, f.gen
                        continue
                    if ok:
                        with f.lock:
                            if f.gen == gen:
                                f.remaining -= 1
                            last = f.remaining == 0 and f.gen == gen
                        if last:
                            settle.put(f, f.part)
                    break
            except Stopped:
                stop.set()
            except DownloadError as e:
                with f.lock:
                    first = not f.failed
                    f.failed = str(e)
                    f.gen += 1
                if first:
                    prog.end_file(f.rel, False)
                    with lock:
                        errs.append(str(e))
                        fail_run[0] += 1
                    log(f"[empiar] failed: {e}")
                    if fail_run[0] >= 3:                 # three files in a row: the host or the network, not a file
                        abort.set()
                        stop.set()
            except Exception as e:                       # noqa: BLE001 - recorded, the others go on
                with lock:
                    errs.append(f"{f.rel}: {type(e).__name__}: {e}")
                f.failed = str(e)
                prog.end_file(f.rel, False)
            finally:
                tasks.task_done()

    threads = [threading.Thread(target=worker, daemon=True, name=f"empiar-{n}") for n in range(n_conn)]
    for t in threads:
        t.start()
    try:
        for it in items:
            if stop.is_set():
                break
            try:
                f = _File(it, dest, eid)
            except ValueError as e:                    # a listed name that would land outside the folder: skipped
                log(f"[empiar] {e}")
                continue
            f.sum_checked = bool(published(sums, f.rel))
            f.lost = lost
            if method == "ftp":
                f.mode = "ftp"
            if _already(f.rel, f.full, it, ver, sums, stop, manifest, prog, method, f.https if method != "ftp" else f.ftp,
                        log):
                continue
            big = (it.size or 0) >= 1.8 * SEG_MIN or it.size is None
            head = None                                  # (a file with a record: its copy compared with the host's)
            if method != "ftp" and (big or os.path.exists(f.part + ".json")):
                head = lambda f=f: _head(f.https)        # noqa: E731
            elif method == "ftp":
                head = lambda f=f: (_ftp_size(f.ftp), "")  # noqa: E731
            try:
                have = f.plan(n_conn, head)
            except (OSError, ftplib.Error) as e:
                errs.append(f"{f.rel}: {e}")
                prog.end_file(f.rel, False)
                continue
            if f.dropped:
                log(f"[empiar] {f.rel}: {f.dropped:,} bytes of its partial download did not match their checksums "
                    "(a crash before they reached the disk); they are fetched again")
            if f.size is not None and it.size != f.size:
                prog.resize(it.size, f.size)
            prog.have(have)
            prog.start_file(f.rel, have, f.size)
            with f.lock:
                gen0 = f.gen                           # (the plan's generation: a restart meanwhile drops its segments)
                todo = [k for k, sg in enumerate(f.segs) if sg[1] is None or sg[0] + sg[2] < sg[1]]
                f.remaining = len(todo)
            if not todo:
                settle.put(f, f.part)
                continue
            for k in todo:
                while not stop.is_set():
                    try:
                        tasks.put((f, k, gen0), timeout=0.5)
                        break
                    except queue.Full:
                        continue
    finally:
        tasks.join()                                     # (every segment, and those put back by a reset, done or
        for _ in threads:                                # abandoned: stopped workers drain the queue quickly)
            tasks.put(None)
        for t in threads:
            t.join()
        settle.close()                                   # (the last files' checks)
    return errs
