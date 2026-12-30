# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Download from EMPIAR (DownloadEMPIAR): files of a public EMPIAR entry onto this machine, resumable, with the entry's
metadata, then an Import job of the movies (MotionCtf values from the metadata, shown as "from EMPIAR" for the user to
check). A light network job: no GPU (scheduler.LIGHT_JOBS + CPU_JOBS), in a process of its own, local only (a cluster
node's copy of the catalog is no place for a download the dashboard should follow; lanes.LOCAL_ONLY).

    import celeris as cel
    cel.empiar.entry_info("10204")                     # title, image sets, pixel size, voltage, Cs, dose, EMDB / PDB ids
    cel.empiar.listing("10204", "data")                 # one folder of the entry: names, sizes
    prj.download_empiar(entry="10204", files=["data/*.tif"], first_n=3).wait()
    celeris empiar 10204 -o /data/empiar --files 'data/*.tif' --first 3      # the same without a project

Where the files come from:
- the tree: EBI's public listing https://ftp.ebi.ac.uk/empiar/world_availability/<id>/ (HTTP index pages: sizes
  rounded, "54M"; each file's exact size comes from its HEAD / GET, or FTP LIST for aspera when HEAD fails). A download
  asks for a folder up to 6 times over about 10 min (Lister.patient), and keeps each folder's last good listing in the
  job's data/jNNN_listing.json: a folder that then comes back empty, cut short or not at all is taken from it;
- metadata: the EMPIAR REST API https://www.ebi.ac.uk/empiar/api/entry/<id>/ (title, image sets: pixel size, frames,
  format) and the first related EMDB entry's https://www.ebi.ac.uk/emdb/api/entry/EMD-<id> (voltage, Cs, total dose,
  detector, fitted PDB models). Never symmetry or particle size: those are the user's (the sample record may take the
  EMDB / PDB ids, on the user's click: sample.fetch).

Methods (`method`):
- https (default): `connections` parallel connections (EBI serves about 1 MB/s per connection); a file larger than
  SEG_MIN * 2 is cut into segments fetched at once into one preallocated <file>.part with Range requests (If-Range on
  the ETag, so a file that changed on the host starts again); <file>.part.json records each segment's bytes, so a
  stopped, killed or failed job continues where it was (scheduler.RESUMABLE: Resume = the same job queued again); a
  .part without its record starts again from zero.
  Retries with back-off; after RETRIES failures in a row on https the segment goes on over FTP (ftp_fallback);
- ftp: the same over ftp://ftp.ebi.ac.uk (tutorial._read_ftp);
- aspera: the user's own `ascp` and key file (never downloaded, shipped or fetched here): `connections` ascp sessions at
  once, each with a file list (a folder's files dealt over the sessions by size; EBI gives about 1 MB/s per session:
  1 / 4 / 16 sessions 1.2 / 4.2 / 13.1 MB/s), `ascp -QT -l RATE -P33001 -k 2 -i KEY --mode=recv --host=fasp.ebi.ac.uk --user=fasp-public
  --file-list=LIST DESTDIR` (EMPIAR FAQ: fasp-public@fasp.ebi.ac.uk:/empiar/world_availability/<id>/...; -k 2: resume),
  progress from its output and the files' sizes on disk.

Checks: every file's size against the host's (Content-Length / Content-Range, HEAD); MD5 / SHA-1 / SHA-256 where the
entry publishes a checksum file (a file named md5 / sha / checksum, in the entry's root or a chosen folder: some
depositors add one; EBI itself publishes none); without one, image files read through (decode_check: TIFF pages
decoded, MRC not shorter than its header says; check "decode" in the manifest), a damaged file fetched again. Checked files are remembered in <dest>/.verified.json (tutorial's
_Verified: by size and mtime; SETTLE_S keeps a later same-size rewrite from sharing the mtime), so a resume does not
read them again. The manifest (path, size, checksum or "size",
url) goes to the job's data/jNNN_manifest.json and <dest>/EMPIAR-<id>_manifest.json.

Progress: the job's summary `download` (bytes, files, rate over 20 s, ETA, active files), written every PUBLISH_S by
the job's process (Project.write_summary): the page never walks the folder.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import fnmatch
import ftplib
import hashlib
import html
import http.client
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import pathmap
from . import netssl
from . import tutorial as _tut
from .jobspec import params_of, settings_of
from .project import Job, Project, logged
from . import modparts

modparts.include(__name__, (                    # the parts' code runs here, in this module's namespace
    "empiar_entry", "empiar_listing", "empiar_files", "empiar_verify", "empiar_fetch", "empiar_aspera",
    "empiar_lock"))
# (the parts' names, in this namespace already: stated for readers and linters)
from .empiar_entry import (
    DownloadError, Stopped, UA, TIMEOUT_S, RETRIES, MAX_RESTARTS, SEG_MIN, PUBLISH_S, SETTLE_S, SETTLE_WAIT_MAX,
    UNKNOWN_CLOCK_S, SETTLED, LIST_TRIES, LIST_WAIT_S, JOB_LIST_TRIES, JOB_LIST_WAIT_S, LIST_WAIT_MAX_S, LISTING,
    MAX_DIRS, MANIFEST, GB, ASPERA_PORT, CHECKSUM_FILE, MOVIE_EXT, _base, http_root, ftp_root, aspera_host,
    entry_id, _gb, _urlopen, _get_json, _num, _emdb_microscopy, entry_info)
from .empiar_listing import (
    Item, _UNITS, _size, _ROW, _parse_index, LIST_CACHE_S, _lists, _lists_lock, ListingError, _list_sleep, _why,
    _copy, Lister, _fetch_dir, list_dir, listing, _norm, _glob, walk, is_movie, _EXT, _strip_ext, _stem,
    keep_movies, _MIC_SUFFIX, _LEGINON_DW, _UID, deposited_key, COORD_FILES, _coordinate_rows, _looks_star,
    deposited_metadata, rank_movies, select)
from .empiar_files import (
    default_dest, resolve_dest, _probe, _rounding, present_bytes, _regular, _stale_part, stale_part_bytes,
    _remove_stale_parts, _remove_part, _unlink_inside, space, Progress, describe, parse_checksums, published, _hash,
    _sidecar, _File, _strong, _validator)
from .empiar_verify import (
    _head, DECODE_EXTS, DECODED, _ver_tag, _ver_matches, decode_check, _mrc_check, _check, _record, _fs_offset_ns,
    _clock_lock, _clock_ns, _now_ns, _begin, _settle_due, _settle_wait, _Settle, _remember, _forget, _settled_then,
    _already)
from .empiar_fetch import (
    _Restart, _ToFtp, _pause, _ftp_size, _chunks_https, _chunks_ftp, _pwrite, _fetch_segment, _download_http)
from .empiar_aspera import (
    ASCP_LINE, check_aspera, aspera_command, remote_path, _exact_sizes, _ascp_bytes, _download_aspera)
from .empiar_lock import (
    LOCK, CLAIM, LOCK_BEAT_S, LOCK_CHECK_S, LOCK_STALE_S, LOCK_CONFIRM_S, _read_json, _lock_live, GATE, GATE_WAIT_S,
    _gate, _hold, _hold_gated, _create, _release, _release_gated, ENTRY_KEY, _claim_file, _make_claim, _claim)


# ------------------------------------------------------------------------------------------------- one download
def download(eid: str, items: list[Item], dest: str, s, stop=None, publish=None, log=print, set_cmd=None,
             on_done=None) -> dict:
    """The files into dest (checked, resumable); publish(progress dict) every PUBLISH_S. Returns {progress, manifest,
    errors}; raises Stopped (stop set / SIGTERM) after publishing its state. One download writes a folder at a time
    (_hold: another process's download there is refused). on_done(result): run before the folder is let go (the
    folder's manifest)."""
    os.makedirs(dest, exist_ok=True)
    stop = stop or threading.Event()
    held, me = _hold(dest, eid)
    beat, lost, lost_ev = threading.Event(), [], threading.Event()

    def heartbeat():                                     # (renewed while it is this download's; another's there - this one
        last = time.monotonic()                          # was taken for ended, suspended past LOCK_STALE_S: it stops)
        while not beat.wait(LOCK_CHECK_S):
            rec = _read_json(held)
            gone = rec is None and not os.path.exists(held)   # (gone: taken over and ended meanwhile - a live lock is
            if gone or (isinstance(rec, dict) and rec != me):  # never set aside)
                lost.append(rec)
                lost_ev.set()
                stop.set()
                return
            if time.monotonic() - last >= LOCK_BEAT_S:
                last = time.monotonic()
                with contextlib.suppress(OSError):
                    os.utime(held)
    try:
        threading.Thread(target=heartbeat, daemon=True, name="empiar-lock").start()
        try:
            r = _download(eid, items, dest, s, stop, publish, log, set_cmd, lost_ev)
        except Stopped:
            if lost:
                raise DownloadError(f"{dest}: another download took this folder over (this one was taken for ended); "
                                    "stopped") from None
            raise
        if lost:
            raise DownloadError(f"{dest}: another download took this folder over; this one's result is not kept")
        if on_done is not None:
            on_done(r)
        return r
    finally:
        beat.set()
        _release(held, me)


def _download(eid, items, dest, s, stop, publish, log, set_cmd, lost=None) -> dict:
    stop = stop or threading.Event()
    method = str(s.method or "https").lower()
    if method not in METHODS:
        raise ValueError(f"method {s.method!r}: one of {', '.join(METHODS)}")
    if method == "aspera":                               # (sizes to check ascp's files against)
        _exact_sizes(eid, items, log)
    prog = Progress(len(items), sum(i.size or 0 for i in items), method)
    abort = threading.Event()
    ver = _tut._Verified(dest)
    _claim(ver, dest, eid)
    ver.clock_ns = _fs_offset_ns(dest)                   # (mtimes against the clock that stamps them: a file server's)
    if method in ("https", "ftp"):
        _remove_stale_parts(dest, items)                 # (the space check counted them as free)
    manifest = dict(files={}, _lock=threading.Lock())
    publish = publish or (lambda d: None)
    end = threading.Event()

    def ticker():
        while not end.wait(PUBLISH_S):
            with contextlib.suppress(Exception):
                publish(prog.snapshot())
    threading.Thread(target=ticker, daemon=True, name="empiar-progress").start()
    sums = {}
    try:
        sum_items = [i for i in items if CHECKSUM_FILE.search(i.path.rsplit("/", 1)[-1])]
        sum_errs = []                                    # (a checksum list that failed is a failure of the download:
        if sum_items and method != "aspera":             # the files it checks are then checked by size / decoding)
            sum_errs = _download_http(eid, sum_items, dest, s, stop, prog, ver, {}, manifest, log, method, abort, lost)
        elif sum_items:
            sum_errs = _download_aspera(eid, sum_items, dest, s, stop, prog, ver, {}, manifest, log,
                                        set_cmd or (lambda c: None))
        for i in sum_items:
            p = os.path.join(dest, *i.path.split("/"))
            with contextlib.suppress(OSError, UnicodeDecodeError):
                with open(p, encoding="utf-8", errors="replace") as fh:
                    parse_checksums(fh.read(), i.path.rsplit("/", 1)[0] if "/" in i.path else "", sums)
        if sums:
            log(f"[empiar] {sum(1 for k in sums if k[:1] not in '~*')} published checksums")
        rest = [i for i in items if i not in sum_items]
        if stop.is_set():
            raise Stopped()
        if method == "aspera":
            errs = _download_aspera(eid, rest, dest, s, stop, prog, ver, sums, manifest, log, set_cmd or (lambda c: None))
        else:
            errs = _download_http(eid, rest, dest, s, stop, prog, ver, sums, manifest, log, method, abort, lost)
        errs = list(sum_errs or []) + list(errs or [])
        if abort.is_set():
            raise DownloadError(f"{len(errs)} files failed one after the other, so the host or the network is the "
                                f"problem, not a file (last: {errs[-1] if errs else '?'}). What has come is kept: Resume "
                                "continues")
        if stop.is_set():
            raise Stopped()
        prog.set(state="failed" if errs else "done", phase="done", error="; ".join(errs[:3]))
    except Stopped:
        prog.set(state="stopped", phase="stopped")
        publish(prog.snapshot())
        raise
    except DownloadError as e:
        prog.set(state="failed", error=str(e))
        publish(prog.snapshot())
        raise
    finally:
        end.set()
    snap = prog.snapshot()
    publish(snap)
    files = [manifest["files"][k] for k in sorted(manifest["files"])]
    return dict(progress=snap, files=files, errors=errs, via_ftp=sum(1 for f in files if f.get("method") == "ftp"))


METHODS = ("https", "aspera", "ftp")


# ------------------------------------------------------------------------------------------------- the job
@dataclass
class DownloadEMPIARSettings:
    entry: str = ""                     # the EMPIAR entry: 10204 or EMPIAR-10204
    files: tuple[str, ...] = ()         # what to fetch, relative to the entry's folder: folders (data) or patterns
                                        # (data/*.tif, **/*gain*; * also crosses folders); empty: the whole entry
    exclude: tuple[str, ...] = ()       # patterns left out (e.g. *.jpg)
    first_n: int = 0                    # only the first N movies (by name) of the selection, for a quick try, with
                                        # every other file (gain references, metadata) except those of the movies left
                                        # out; 0: all
    best_n: int = 0                     # only the N best movies / micrographs by the entry's own metadata (rank_by): the
                                        # most deposited particles first, then the finest CTF fit; 0: all
    rank_by: tuple[str, ...] = ()       # the entry's RELION star files that rank them (paths in the entry, e.g.
                                        # data/classX_particles.star, data/micrographs_ctf.star): particles stars count
                                        # particles per micrograph (summed), a micrographs star gives each one's CTF
                                        # fit (rlnCtfMaxResolution); per-micrograph pick files (x_autopick.star, .box,
                                        # .coord) count their rows; fetched first, kept with the download
    dest: str = ""                      # the folder the files go to, keeping the entry's tree; empty:
                                        # <project>/downloads/EMPIAR-<id>; any path (another disk) works
    method: str = "https"               # https (resumable, several connections), aspera (your own ascp and key) or
                                        # ftp
    connections: int = 8                # connections at once (https / ftp) or ascp sessions (aspera); EBI serves about
                                        # 1 MB/s per connection (16 aspera sessions: about 13 MB/s); with https / ftp
                                        # large files are cut into segments fetched together
    ftp_fallback: bool = True           # https: a part that fails RETRIES times in a row goes on over FTP
    ascp: str = ""                      # aspera: the path to your ascp program (IBM Aspera; not downloaded or shipped)
    aspera_key: str = ""                # aspera: your key file for EBI's public Aspera server (see EMPIAR's FAQ)
    aspera_user: str = "fasp-public"    # aspera: the login EMPIAR's FAQ gives for public downloads
    aspera_rate: str = "200M"           # aspera: the target rate (-l); lower it if transfers fail


def _settings_check(s: DownloadEMPIARSettings) -> str:
    eid = entry_id(s.entry)
    if str(s.method).lower() not in METHODS:
        raise ValueError(f"method {s.method!r}: one of {', '.join(METHODS)}")
    if str(s.method).lower() == "aspera":
        miss = check_aspera(s.ascp, s.aspera_key)
        if miss:
            raise ValueError("method aspera: " + "; ".join(miss))
    if s.first_n < 0 or s.connections < 1 or s.connections > 32:
        raise ValueError("first_n >= 0 and connections 1..32")
    if s.best_n < 0:
        raise ValueError("best_n >= 0")
    if s.best_n and not [x for x in s.rank_by if _norm(x)]:
        raise ValueError("best_n: name the entry's star files to rank by (rank_by), e.g. data/particles.star")
    if s.best_n and s.first_n:
        raise ValueError("best_n or first_n, not both")
    return eid


def dest_for(project: Project, s: DownloadEMPIARSettings) -> str:
    """The settings checked and the folder the files go to (dest_path), writable: at make and when a queued job's
    settings change (scheduler: the run reads dest_path - an edit of dest that left it downloaded to the old disk)."""
    eid = _settings_check(s)
    dest = resolve_dest(project, s.dest, eid)
    p = _probe(dest)
    if not os.access(p, os.W_OK):
        raise ValueError(f"dest {dest}: {p} is not writable")
    return dest


def make_job(project: Project, s: DownloadEMPIARSettings, label: str = "") -> Job:
    eid = _settings_check(s)
    dest = dest_for(project, s)
    st = dict(params_of(s), entry=f"EMPIAR-{eid}", files=tuple(_norm(x) for x in s.files if _norm(x)),
              exclude=tuple(_norm(x) for x in s.exclude if _norm(x)), method=str(s.method).lower(), dest_path=dest,
              rank_by=tuple(_norm(x) for x in s.rank_by if _norm(x)))
    return project.new_job("DownloadEMPIAR", st, [], label or f"empiar{eid}")


def movies_pattern(dest: str, files: list[dict]) -> str:
    """What Import should take: the movies' folder with their extension (dest/data/*.tif), or the folder they share."""
    mv = [f["path"] for f in files if is_movie(f["path"])]
    if not mv:
        return ""
    dirs = {m.rsplit("/", 1)[0] if "/" in m else "" for m in mv}
    exts = {"." + m.rsplit("/", 1)[-1].split(".", 1)[1] if "." in m.rsplit("/", 1)[-1] else "" for m in mv}
    ext = exts.pop() if len(exts) == 1 else ""
    if len(dirs) == 1:
        d = os.path.join(dest, *next(iter(dirs)).split("/")) if next(iter(dirs)) else dest
        return os.path.join(d, "*" + ext) if ext else d
    common = os.path.commonpath([os.path.join(dest, *d.split("/")) for d in dirs])
    return os.path.join(common, "**", "*" + ext) if ext else common


def gain_files(dest: str, files: list[dict]) -> list[str]:
    from .moviejobs import _GAIN
    return [os.path.join(dest, *f["path"].split("/")) for f in files
            if _GAIN.search(f["path"].rsplit("/", 1)[-1]) and f["path"].lower().endswith((".mrc", ".tif", ".tiff", ".gain", ".dm4"))]


def write_manifest(path: str, eid: str, files: list[dict], info: dict | None):
    _tut._atomic(path, json.dumps(dict(entry=f"EMPIAR-{eid}", written=time.time(), files=files,
                                       title=(info or {}).get("title", "")), indent=1))


@logged
def run_download(project: Project, job: Job, log=print):
    s = settings_of(job, DownloadEMPIARSettings)
    eid = entry_id(s.entry)
    dest = job.params.get("dest_path") or resolve_dest(project, s.dest, eid)
    t0 = time.time()
    stop = threading.Event()
    old = _signals()
    _tut._sigterm_stop(stop)                             # Stop on the page: SIGTERM, the parts stay
    try:
        return _run(project, job, s, eid, dest, t0, stop, log)
    except Stopped:                                      # not a failure: stop() has marked it cancelled already
        j = project.job(job.id)
        summ = project.summary_of(j)
        d = dict(summ.get("download") or {}, state="stopped", active=[], n_active=0, eta_s=None)
        summ["download"] = d
        log(f"[empiar] stopped: {_gb(d.get('bytes_done', 0))} of {_gb(d.get('bytes_total', 0))} kept; Resume "
            "continues from it")
        if j.status == "running":                        # (stopped otherwise: Ctrl-C in an inline run)
            project.set_status(j, "cancelled", summ)
        else:
            project.write_summary(j, summ)
        return summ
    finally:
        _signals(old)


def _selection(job, s, eid, log, how: Lister):
    """select(), or on Resume the first run's selection (listing a large folder of EBI's takes ~40 s; the same
    settings name the same files). Kept in the job's data/jNNN_selection.json, only when it holds files: an empty one
    (a listing EBI answered empty) is listed again on Resume, never taken as "nothing matches"."""
    path = job.out("selection.json")
    key = dict(entry=eid, files=list(s.files), exclude=list(s.exclude), first_n=int(s.first_n))
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d["key"] == key and d["items"]:
            items = [Item(p, False, z, a) for p, z, a in d["items"]]
            log(f"[empiar] the first run's selection: {len(items)} files (not listed again)")
            return dict(d["sel"], files=items)
    try:
        sel = select(eid, s.files, s.exclude, s.first_n, log=log, how=how)
    finally:
        how.save()                                       # (the folders listed so far: a resume's last good listings)
    if not sel["files"]:
        return sel
    rest = {k: v for k, v in sel.items() if k != "files"}
    tmp = f"{path}.tmp{os.getpid()}"
    with contextlib.suppress(OSError):
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(dict(key=key, sel=rest, items=[[i.path, i.size, i.approx] for i in sel["files"]]), f)
        pathmap.replace(tmp, path)
    return sel


def _best(project, job, s, eid, dest, sel, stop, log, how: Lister | None = None) -> dict:
    """The selection cut to the best_n movies by the star files of rank_by (fetched first, into dest like the rest)."""
    want = [_norm(x) for x in s.rank_by if _norm(x)]
    stars = []
    for w in want:
        folder = w.rsplit("/", 1)[0] if "/" in w else ""
        hit = [i for i in list_dir(eid, folder, how) if i.path == w and not i.is_dir]
        if not hit:
            raise ValueError(f"rank_by {w}: no such file in EMPIAR-{eid}")
        stars += hit
    log(f"[empiar] ranking by {', '.join(w.rsplit('/', 1)[-1] for w in want)}: fetching them first "
        f"({_gb(sum(i.size or 0 for i in stars))})")
    r = download(eid, stars, dest, s, stop, None, log)
    if r["errors"]:
        raise DownloadError(f"the star files to rank by did not come: {r['errors'][0]}")
    meta = deposited_metadata([os.path.join(dest, *i.path.split("/")) for i in stars])
    kept, dropped, rows = rank_movies(sel["files"], meta, int(s.best_n))
    have = {i.path for i in kept}
    kept = sorted(kept + [i for i in stars if i.path not in have], key=lambda i: i.path)
    k = [d for d in rows if d["kept"]]
    known = sum(d["known"] for d in rows)
    stat = lambda xs: (None if not xs else [round(float(np.min(xs)), 2), round(float(np.median(xs)), 2),  # noqa: E731
                                            round(float(np.max(xs)), 2)])
    rk = dict(rank_by=[i.path for i in stars], files=meta["files"], movies=len(rows), named=known, kept=len(k),
              particles_kept=sum(d["particles"] or 0 for d in k) if meta["particles"] else None,
              particles_all=sum(meta["particles"].values()) if meta["particles"] else None,
              particles_per_kept=stat([d["particles"] for d in k if d["particles"] is not None]),
              ctf_res_kept=stat([d["ctf_res_a"] for d in k if d["ctf_res_a"]]),
              ctf_res_all=stat([d["ctf_res_a"] for d in rows if d["ctf_res_a"]]),
              table=project.rel(job.out("ranking.csv")))
    with open(job.out("ranking.csv"), "w", encoding="utf-8") as f:
        f.write("rank,kept,path,particles,ctf_res_a\n")
        for d in rows:
            f.write(f"{d['rank']},{int(d['kept'])},{d['path']},{'' if d['particles'] is None else d['particles']},"
                    f"{'' if d['ctf_res_a'] is None else d['ctf_res_a']}\n")
    log(f"[empiar] {known} of {len(rows)} movies named in the star files; kept the best {len(k)}"
        + (f": {rk['particles_kept']:,} of {rk['particles_all']:,} deposited particles" if meta["particles"] else "")
        + (f", CTF fit {rk['ctf_res_kept'][1]} A median (all {rk['ctf_res_all'][1]} A)" if rk["ctf_res_kept"] else ""))
    if known == 0:
        raise ValueError("the star files name none of the selected movies (another naming?): nothing to rank by")
    return dict(sel, files=kept, dropped=sel["dropped"] + len(dropped), movies=sum(is_movie(i.path) for i in kept),
                bytes=sum(i.size or 0 for i in kept), approx=any(i.approx for i in kept), ranking=rk)


def _signals(old=None):
    """The SIGTERM / SIGINT handlers now (old None), or put back (a run inside another program: pytest, the MCP)."""
    if old is None:
        return {k: signal.getsignal(k) for k in (signal.SIGTERM, signal.SIGINT)}
    with contextlib.suppress(ValueError, TypeError):
        for k, h in old.items():
            signal.signal(k, h)


def _run(project, job, s, eid, dest, t0, stop, log):
    summ = {k: v for k, v in project.summary_of(job).items() if k not in ("error",)}
    warnings = []
    summ.update(entry=f"EMPIAR-{eid}", dest=dest, method=s.method, warnings=warnings)
    info = summ.get("info") if isinstance(summ.get("info"), dict) else None
    if info is None:
        try:
            info = entry_info(eid)
        except Exception as e:                           # noqa: BLE001 - the files can still come
            info = dict(entry=f"EMPIAR-{eid}", values={}, notes=[])
            warnings.append(f"the entry's metadata could not be read ({e}); the files are fetched anyway")
        summ["info"] = info
    summ["title"] = info.get("title", "")
    lock = threading.Lock()

    def put(**k):
        with lock:
            summ.update(k)
            project.write_summary(job, summ)
    put(download=dict(state="running", phase="listing"))
    log(f"[empiar] EMPIAR-{eid}: {info.get('title', '')}")
    how = Lister.for_job(job, eid, log=log, stop=stop)
    matched_before = int((summ.get("plan") or {}).get("files") or 0)     # (an earlier run of this job: its plan)
    sel = _selection(job, s, eid, log, how)
    if s.best_n and sel["files"]:
        put(download=dict(state="running", phase="ranking"))
        try:
            sel = _best(project, job, s, eid, dest, sel, stop, log, how)
        finally:
            how.save()
        summ["ranking"] = sel["ranking"]
    items = sel["files"]
    if not items and matched_before:                     # files matched before: the listing failed, not the patterns
        raise ListingError("the EMPIAR file list could not be read (it came back without the files an earlier run "
                           "found); the download stops and can be resumed")
    if not items:
        raise ValueError(f"EMPIAR-{eid}: nothing matches {', '.join(sel['patterns']) or 'the selection'}")
    sp = space(dest, items, s.method)
    put(plan=dict(files=len(items), movies=sel["movies"], bytes=sel["bytes"], approx=sel["approx"],
                  left_out=sel["dropped"], patterns=sel["patterns"]), space=sp)
    log(f"[empiar] {len(items)} files ({sel['movies']} movies), {_gb(sel['bytes'])}; {_gb(sp['free_bytes'])} free at "
        f"{sp['checked']}, {_gb(sp['already_bytes'])} already there")
    if not sp["ok"]:
        put(download=dict(state="failed", phase="disk", error=sp["message"]))
        raise DownloadError(sp["message"])
    if str(s.method).lower() == "aspera":
        miss = check_aspera(s.ascp, s.aspera_key)
        if miss:
            raise DownloadError("aspera: " + "; ".join(miss))
    last = [0.0]

    def publish(d):
        now = time.time()
        if d.get("state") == "running" and now - last[0] < PUBLISH_S * 0.8:
            return
        last[0] = now
        put(download=d)
        if d.get("state") == "running" and int(now) % 30 < PUBLISH_S:
            log(f"[empiar] {describe(d)}")

    def set_cmd(cmd):                                    # the page shows what runs (the key's path, not the key)
        put(aspera_command=" ".join(cmd))
    def in_folder(r):                                    # (under the folder's lock: a later download's is not overwritten)
        with contextlib.suppress(OSError):
            write_manifest(os.path.join(dest, MANIFEST.format(id=eid)), eid, r["files"], info)
    r = download(eid, items, dest, s, stop, publish, log, set_cmd, on_done=in_folder)
    files, errs = r["files"], r["errors"]
    mpath = job.out("manifest.json")
    write_manifest(mpath, eid, files, info)
    movies = movies_pattern(dest, files)
    gains = gain_files(dest, files)
    checked = {}
    for f in files:
        checked[f["check"]] = checked.get(f["check"], 0) + 1
    if r["via_ftp"]:
        warnings.append(f"{r['via_ftp']} files came over FTP after https failed")
    if errs:
        warnings += errs[:20]
    summ.update(files=len(files), bytes=sum(f["size"] or 0 for f in files), movies_path=movies,
                n_movies=sum(is_movie(f["path"]) for f in files), gain_files=gains, checked=checked,
                manifest=project.rel(mpath), seconds=round(time.time() - t0, 1), failed=len(errs),
                fetched_bytes=max(0, r["progress"].get("bytes_done", 0) - sp["already_bytes"]))
    summ["speed_mb_s"] = round(summ["fetched_bytes"] / max(time.time() - t0, 1e-3) / 1e6, 2)    # (this run's, of what it fetched)
    if info.get("notes"):
        warnings += [n for n in info["notes"] if n not in warnings]
    if errs:
        put()
        raise DownloadError(f"{len(errs)} of {len(items)} files failed (first: {errs[0]}); the others are in place - "
                            "Resume fetches the rest")
    log(f"[empiar] done: {len(files)} files, {_gb(summ['bytes'])} in {summ['seconds']:.0f} s"
        + (f"; movies {movies}" if movies else ""))
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    d = s.get("download") or {}
    if s.get("files") is not None:
        return f"{s.get('entry', '')} · {s['files']:,} files · {_gb(s.get('bytes'))}"
    if d.get("state") == "running":
        return f"{s.get('entry', '')} · {describe(d)}"
    return s.get("entry", "")


def spec():
    from .jobspec import JobSpec
    return JobSpec("DownloadEMPIAR", "files of a public EMPIAR entry (all, chosen folders or the first N movies) over "
                   "https, aspera or ftp, resumable and checked, with the entry's metadata", DownloadEMPIARSettings, (),
                   make_job, run_download, key=key, holds=())


# ------------------------------------------------------------------------------------------------- next steps
def job_of_movies(project, movies_path: str):
    """The finished DownloadEMPIAR job whose folder holds these movies (an Import's `movies`), or None."""
    p = os.path.abspath(os.path.expanduser(str(movies_path or "")))
    best = None
    for r in project.jobs("DownloadEMPIAR").itertuples():
        if r.status != "finished":
            continue
        j = project.job(int(r.id))
        d = os.path.abspath(str(j.params.get("dest_path") or ""))
        if d and (p == d or p.startswith(d + os.sep)):
            if best is None or j.id > best.id:
                best = j
    return best


def form_defaults(project, job_type: str, inputs: dict) -> dict:
    """MotionCtf on the movies a DownloadEMPIAR job fetched: the pixel size, voltage, Cs and total dose EMPIAR / EMDB
    state, each with its source ({settings, why, source}), and the gain reference when the download holds exactly one
    (MotionCtf does not take a gain found beside the movies by itself: its form only offers them). Never symmetry or
    particle size."""
    out = dict(settings={}, why={}, source="")
    if job_type != "MotionCtf" or inputs.get("movies") in (None, "", 0):
        return out
    try:
        imp = project.job(inputs["movies"])
    except Exception:                                    # noqa: BLE001 - not a job (yet)
        return out
    if imp.type != "Import":
        return out
    dj = job_of_movies(project, imp.params.get("movies"))
    if dj is None:
        return out
    s = project.summary_of(dj)
    vals = ((s.get("info") or {}).get("values") or {})
    for k in ("apix", "kv", "cs_mm", "dose_total"):
        v = vals.get(k) or {}
        if isinstance(v, dict) and v.get("value") is not None:
            out["settings"][k] = v["value"]
            out["why"][k] = v.get("source") or s.get("entry", "EMPIAR")
    gains = s.get("gain_files") or []
    if len(gains) == 1:
        out["settings"]["gain"] = gains[0]
        out["why"]["gain"] = f"the gain reference downloaded with {s.get('entry', 'the entry')}"
    out["source"] = f"{s.get('entry', 'EMPIAR')} ({dj.name[:3]})"
    return out


# ------------------------------------------------------------------------------------------------- the CLI
def cli(argv) -> int:
    """celeris empiar ID [-o FOLDER] [--files PAT ...] [--exclude PAT ...] [--first N] [--method https|aspera|ftp]
    [--ascp PATH --key FILE] [--list [FOLDER]] [--info]."""
    p = argparse.ArgumentParser(prog="celeris empiar", description="Download files of a public EMPIAR entry "
                                "(resumable: the same command continues; checked by size and published checksums).")
    p.add_argument("entry")
    p.add_argument("-o", "--dest", default="", help="the folder (default: ./EMPIAR-<id>)")
    p.add_argument("--files", nargs="*", default=[], help="folders or patterns, e.g. data 'data/*.tif'")
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--first", type=int, default=0, help="only the first N movies")
    p.add_argument("--method", default="https", choices=list(METHODS))
    p.add_argument("--connections", type=int, default=8)
    p.add_argument("--ascp", default="", help="aspera: your ascp program")
    p.add_argument("--key", default="", help="aspera: your key file")
    p.add_argument("--list", nargs="?", const="", default=None, metavar="FOLDER", help="list a folder and stop")
    p.add_argument("--info", action="store_true", help="the entry's metadata and stop")
    p.add_argument("--yes", action="store_true", help="do not ask before downloading")
    a = p.parse_args(argv)
    try:
        eid = entry_id(a.entry)
        if a.info:
            print(json.dumps(entry_info(eid), indent=1))
            return 0
        if a.list is not None:
            for i in listing(eid, a.list)["items"]:
                print(f"{'d' if i['dir'] else ' '} {'' if i['size'] is None else ('~' if i['approx'] else '') + _gb(i['size']):>10}  {i['path']}")
            return 0
        s = DownloadEMPIARSettings(entry=eid, files=tuple(a.files), exclude=tuple(a.exclude), first_n=a.first,
                                   method=a.method, connections=a.connections, ascp=a.ascp, aspera_key=a.key)
        _settings_check(s)
        dest = os.path.abspath(a.dest or f"EMPIAR-{eid}")
        sel = select(eid, s.files, s.exclude, s.first_n, log=print, how=Lister.patient(log=print))
        sp = space(dest, sel["files"], s.method)
        print(f"EMPIAR-{eid}: {len(sel['files'])} files ({sel['movies']} movies), {_gb(sel['bytes'])}"
              f"{' (rounded sizes)' if sel['approx'] else ''}; {_gb(sp['already_bytes'])} already in {dest}; "
              f"{_gb(sp['free_bytes'])} free")
        if not sp["ok"]:
            print(sp["message"])
            return 2
        if not a.yes and not _tut.ask_yes():
            return 1
        stop = threading.Event()
        _tut._sigterm_stop(stop)
        last = [0.0]

        def pub(d):
            if time.time() - last[0] > 15 or d.get("state") != "running":
                last[0] = time.time()
                print(describe(d), flush=True)
        r = download(eid, sel["files"], dest, s, stop, pub, log=print,
                     on_done=lambda r: write_manifest(os.path.join(dest, MANIFEST.format(id=eid)), eid, r["files"], None))
        for e in r["errors"]:
            print("failed:", e)
        return 1 if r["errors"] else 0
    except (DownloadError, ValueError, FileNotFoundError) as e:
        print(e)
        return 2
    except (Stopped, KeyboardInterrupt):
        print("\nstopped: the same command continues")
        return 1


if __name__ == "__main__":
    raise SystemExit(cli(sys.argv[1:]))
