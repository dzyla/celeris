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

DownloadError, Stopped = _tut.DownloadError, _tut.Stopped
UA = "celeris/1.0 (EMPIAR download)"
TIMEOUT_S = 60                      # a connection silent this long is dropped and tried again
RETRIES = 6                         # failures in a row (no byte received) before a segment moves on (FTP, or gives up)
MAX_RESTARTS = 4                    # a file started again from byte 0 (the host ignored a range, its copy changed, the
                                    # move to FTP) this often in one run: failed, named - a host answering so every time
                                    # restarted it for ever
SEG_MIN = 32 << 20                  # a segment is at least this long; files under 2x are fetched in one piece
PUBLISH_S = 2.0                     # the summary's progress, this often
SETTLE_S = 2.0                      # .verified.json trusts a file by size and mtime: a file is remembered only when its mtime
                                    # was at least this old as its check began (_remember), so any later write moves the
                                    # mtime off the remembered one; a file this job wrote is checked once its mtime is this
                                    # old (_Settle; its mtime is never set: set SETTLE_S back, an incremental scan with a
                                    # cutoff missed a file published just after it). File systems stamp mtimes in steps
                                    # (Linux 5.15 + ext4: the 4 ms kernel tick; ext4 with small inodes 1 s, FAT 2 s): a
                                    # same-size rewrite within the step of the last write before the check kept size and
                                    # mtime and passed unread
SETTLE_WAIT_MAX = 10.0              # the longest a check waits for its file to settle (an mtime ahead of this clock: a
                                    # network file system's server; the file is then checked, not remembered)
UNKNOWN_CLOCK_S = 60.0              # a folder whose clock cannot be measured (no file can be made there) is taken as
                                    # this far behind this one: its files are remembered only when this much older
SETTLED = "settled"                 # .verified.json's fourth field: remembered under SETTLE_S. An older record (three
                                    # fields) is trusted when its file's mtime is SETTLE_S older than the record file's own
                                    # (_already); else checked again
LIST_TRIES = 5                      # a folder's listing for the page / MCP: tries (refused / dropped / 5xx), waiting
LIST_WAIT_S = 2.0                   # LIST_WAIT_S, 2x, 4x ... (at most 30 s) between them
JOB_LIST_TRIES = 6                  # in a download (job, CLI): tries over about 10 min, waiting 20, 40, 80, 160, 300 s
JOB_LIST_WAIT_S = 20.0              # (EBI's listing fails for minutes now and then: 30 s of waits is too short for
LIST_WAIT_MAX_S = 300.0             # a download of hours)
LISTING = "listing.json"            # a job's last good listing of each folder (data/jNNN_listing.json)
MAX_DIRS = 4000                     # folders listed for one selection at most
MANIFEST = "EMPIAR-{id}_manifest.json"
GB = 1e9
ASPERA_PORT = 33001
CHECKSUM_FILE = re.compile(r"(md5|sha1|sha256|sha-256|checksum)", re.I)
# movie files (moviejobs.MOVIE_EXT) and compressed ones as EMPIAR has them; "first N movies" counts these
MOVIE_EXT = (".tif", ".tiff", ".mrc", ".mrcs", ".eer", ".tif.bz2", ".tiff.bz2", ".mrc.bz2", ".mrcs.bz2", ".mrc.gz")


def _base(env: str, default: str) -> str:
    return (os.environ.get(env) or default).rstrip("/") + "/"


def http_root(eid: str) -> str:
    """The entry's public folder over https (CELERIS_EMPIAR_HTTP: another root, the tests' local server)."""
    return _base("CELERIS_EMPIAR_HTTP", "https://ftp.ebi.ac.uk/empiar/world_availability") + f"{eid}/"


def ftp_root(eid: str) -> str:
    return _base("CELERIS_EMPIAR_FTP", "ftp://ftp.ebi.ac.uk/empiar/world_availability") + f"{eid}/"


def aspera_host() -> str:
    return os.environ.get("CELERIS_EMPIAR_ASPERA_HOST") or "fasp.ebi.ac.uk"


def entry_id(entry) -> str:
    """'10204', 'EMPIAR-10204', 'empiar 10204' -> '10204'."""
    s = re.sub(r"^EMPIAR[-_ ]*", "", str(entry or "").strip().upper())
    if not re.fullmatch(r"\d{4,6}", s):
        raise ValueError(f"EMPIAR entry {entry!r}: expected a number such as 10204 or EMPIAR-10204")
    return s


def _gb(b) -> str:
    return f"{(b or 0) / GB:.2f} GB" if (b or 0) < 10 * GB else f"{(b or 0) / GB:.1f} GB"


def _urlopen(url: str, headers=None, method=None, timeout=TIMEOUT_S):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})}, method=method)
    return netssl.urlopen(req, timeout=timeout)


def _get_json(url: str, timeout: float = 30):
    with _urlopen(url, {"Accept": "application/json"}, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


# ------------------------------------------------------------------------------------------------- metadata
def _num(x):
    if isinstance(x, dict):
        x = x.get("valueOf_", x.get("value"))
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _emdb_microscopy(d: dict) -> dict:
    """Voltage, Cs, total dose, detector, fitted models from an EMDB entry's JSON (the first microscopy record)."""
    out = {}
    try:
        sd = (d.get("structure_determination_list") or {}).get("structure_determination") or []
        mic = ((sd[0].get("microscopy_list") or {}).get("microscopy") or [{}])[0] if sd else {}
    except (AttributeError, IndexError, TypeError):
        mic = {}
    if mic:
        out["kv"] = _num(mic.get("acceleration_voltage"))
        out["cs_mm"] = _num(mic.get("nominal_cs"))
        rec = ((mic.get("image_recording_list") or {}).get("image_recording") or [{}])[0]
        out["dose_total"] = _num(rec.get("average_electron_dose_per_image"))
        det = rec.get("film_or_detector_model")
        out["detector"] = (det.get("valueOf_") if isinstance(det, dict) else det) or ""
        out["microscope"] = mic.get("microscope") or ""
    xr = d.get("crossreferences") or {}
    pdbs = ((xr.get("pdb_list") or {}).get("pdb_reference") or [])
    out["pdb"] = sorted({str(p.get("pdb_id") or "").upper() for p in pdbs if p.get("pdb_id")})
    adm = d.get("admin") or {}
    out["emdb_title"] = adm.get("title") or ""
    return {k: v for k, v in out.items() if v not in (None, "")}


def entry_info(entry, get=None) -> dict:
    """What EMPIAR (and the entry's first related EMDB entry) state about the data, each value with where it comes
    from. A network call (only when asked); `get(url)` -> JSON (the tests' stand-in)."""
    eid = entry_id(entry)
    get = get or _get_json
    api = _base("CELERIS_EMPIAR_API", "https://www.ebi.ac.uk/empiar/api/entry")
    d = get(f"{api}{eid}/")
    e = d.get(f"EMPIAR-{eid}") or (next(iter(d.values())) if isinstance(d, dict) and len(d) == 1 else d)
    sets = []
    for s in e.get("imagesets") or []:
        sets.append(dict(name=s.get("name") or "", directory=str(s.get("directory") or "").strip("/"),
                         category=s.get("category") or "", data_format=s.get("data_format") or "",
                         n=s.get("num_images_or_tilt_series"), frames=s.get("frames_per_image"),
                         apix=_num(s.get("pixel_width")), details=s.get("details") or "",
                         width=s.get("image_width"), height=s.get("image_height")))
    emdb = [x for x in (e.get("cross_references") or []) if str(x).upper().startswith("EMD-")]
    cits = e.get("citation") or []
    doi = next((c.get("doi") for c in cits if c.get("doi")), None)
    info = dict(entry=f"EMPIAR-{eid}", id=eid, title=e.get("title") or "", entry_doi=e.get("entry_doi") or "",
                dataset_size=e.get("dataset_size") or "", release_date=e.get("release_date") or "",
                authors=[(a.get("author") or {}).get("name") for a in e.get("authors") or [] if (a.get("author") or {}).get("name")],
                imagesets=sets, emdb=emdb, empiar_refs=list(e.get("empiar_references") or []), citation_doi=doi,
                experiment_type=e.get("experiment_type") or "", url=f"https://www.ebi.ac.uk/empiar/EMPIAR-{eid}/",
                values={}, notes=[])
    vals = info["values"]
    movies = [s for s in sets if "multiframe" in s["category"].lower() or "movie" in s["name"].lower()] or \
             [s for s in sets if "micrograph" in s["category"].lower()]
    if movies and movies[0]["apix"]:
        m = movies[0]
        vals["apix"] = dict(value=m["apix"], source=f"EMPIAR's image set '{m['name']}'")
        if len({s['apix'] for s in movies if s['apix']}) > 1:
            info["notes"].append("the image sets state different pixel sizes: check which one your movies have")
        if m.get("frames"):
            info["frames"] = m["frames"]
    if emdb:
        emdb_api = _base("CELERIS_EMDB_API", "https://www.ebi.ac.uk/emdb/api/entry")
        try:
            em = _emdb_microscopy(get(f"{emdb_api}{emdb[0]}"))
        except Exception as x:                       # noqa: BLE001 - the EMPIAR part stands on its own
            em = {}
            info["notes"].append(f"{emdb[0]} could not be read: {x}")
        src = emdb[0]                                # (the EMDB entry of this data)
        for k in ("kv", "cs_mm", "dose_total"):
            if em.get(k) is not None:
                vals[k] = dict(value=em[k], source=src)
        for k in ("detector", "microscope", "emdb_title"):
            if em.get(k):
                info[k] = em[k]
        info["pdb"] = em.get("pdb", [])
        if len(emdb) > 1:
            info["notes"].append(f"{len(emdb)} related EMDB entries; voltage, Cs and dose are those of {emdb[0]}")
    return info


# ------------------------------------------------------------------------------------------------- the tree
@dataclass
class Item:
    path: str                       # relative to the entry's folder, "/"-separated; folders end without "/"
    is_dir: bool
    size: int | None = None         # bytes (None: unknown)
    approx: bool = True             # the listing's size is rounded ("54M")

    def as_dict(self):
        return dict(path=self.path, name=self.path.rsplit("/", 1)[-1], dir=self.is_dir, size=self.size, approx=self.approx)


_UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


def _size(txt: str) -> tuple[int | None, bool]:
    t = (txt or "").replace("&nbsp;", " ").strip()
    m = re.fullmatch(r"([\d.]+)\s*([KMGT]?)i?B?", t, re.I)
    if not m:
        return None, True
    u = m.group(2).upper()
    return int(float(m.group(1)) * _UNITS[u]), bool(u) or "." in m.group(1)


_ROW = re.compile(r'<a href="([^"]+)"[^>]*>[^<]*</a>(.*?)(?=<a href=|</table>|$)', re.I | re.S)


def _parse_index(text: str) -> list[tuple[str, bool, int | None, bool]]:
    """(name, is_dir, size, approx) of an HTML index page (Apache's table, or a plain <pre> listing)."""
    out = []
    for href, rest in _ROW.findall(text):
        if href.startswith(("?", "/", "#", "..")) or "://" in href:
            continue
        name = urllib.parse.unquote(html.unescape(href))
        is_dir = name.endswith("/")
        name = name.strip("/")
        # checked after decoding: "%2e%2e/" passed the ".." test above and became a folder ".." of the destination
        # control characters: a newline in a name became a second line of ascp's --file-list (another file asked for)
        if not name or "/" in name or "\\" in name or name in (".", "..") or any(ord(c) < 32 or ord(c) == 127 for c in name):
            continue
        cells = [html.unescape(re.sub(r"<[^>]+>", " ", c)).strip() for c in re.split(r"</td>", rest)]
        cells = [c for c in cells if c]
        if not cells:                                  # a <pre> listing: "date time size" after the link
            cells = re.sub(r"<[^>]+>", " ", rest).split()
            cells = [cells[-1]] if cells else []
        size, approx = (None, True) if is_dir or not cells else _size(cells[-1])
        out.append((name, is_dir, size, approx))
    return out


LIST_CACHE_S = 300.0               # a folder's listing kept this long in the process: EBI took ~40 s for 10204's data/
_lists: dict = {}                  # (1338 files), and the form's tree and its size line ask for the same folder at once
_lists_lock = threading.Lock()


class ListingError(DownloadError, OSError):
    """The entry's file list could not be read after the retries (an OSError too: the page's 502 "EBI did not answer")."""


def _list_sleep(seconds: float, stop=None) -> None:
    """The wait between two tries of a listing (the tests make it instant); Stopped when the job is stopped meanwhile."""
    if stop is None:
        time.sleep(seconds)
    elif stop.wait(seconds):
        raise Stopped()


def _why(e: BaseException) -> str:
    """A failed listing's reason in a few words."""
    if isinstance(e, urllib.error.HTTPError):
        return f"HTTP {e.code}"
    if isinstance(e, urllib.error.URLError) and isinstance(e.reason, BaseException):
        e = e.reason
    if isinstance(e, TimeoutError):
        return "no answer in time"
    if isinstance(e, (ConnectionResetError, http.client.RemoteDisconnected)):
        return "the connection was reset"
    if isinstance(e, http.client.IncompleteRead):
        return "the answer was cut short"
    return str(getattr(e, "reason", "") or e) or type(e).__name__


def _copy(items) -> list[Item]:
    return [Item(i.path, i.is_dir, i.size, i.approx) for i in items]


class Lister:
    """How list_dir asks EBI for a folder: tries and the waits between them (bounded exponential back-off), where a
    retry is logged, the job's Stop, and the last good listing of each folder (`known`: a job's record, data/
    jNNN_listing.json). A folder that comes back empty or cut short while its last good listing had entries is asked
    again like a 5xx; when every try fails, the last good listing is used, or ListingError ends the download (it can
    be resumed). The page's tree uses the default (5 quick tries); a download uses patient() (6 tries over ~10 min)."""

    def __init__(self, tries=None, wait_s=None, max_wait_s=30.0, known=None, log=None, stop=None, path=None,
                 then="ask again in a moment", eid=""):
        self.tries = max(1, int(LIST_TRIES if tries is None else tries))
        self.wait_s = LIST_WAIT_S if wait_s is None else float(wait_s)
        self.max_wait_s = float(max_wait_s)
        self.known = dict(known or {})                   # rel -> [Item]: an earlier run's good listings
        self.got: dict = {}                              # rel -> [Item]: listed now
        self.log, self.stop, self.path, self.then, self.eid = log, stop, path, then, eid
        self.lock = threading.Lock()

    @classmethod
    def patient(cls, **k):
        return cls(tries=JOB_LIST_TRIES, wait_s=JOB_LIST_WAIT_S, max_wait_s=LIST_WAIT_MAX_S,
                   then="the download stops and can be resumed", **k)

    @classmethod
    def for_job(cls, job, eid: str, log=None, stop=None):
        """A download job's lister, with the job's record of its last good listings."""
        path = job.out(LISTING)
        known = {}
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            if d.get("entry") == eid:
                known = {rel: [Item(p, bool(dr), z, bool(a)) for p, dr, z, a in rows]
                         for rel, rows in d["folders"].items() if rows}
        return cls.patient(known=known, log=log, stop=stop, path=path, eid=eid)

    def waits(self) -> list[float]:
        return [min(self.max_wait_s, self.wait_s * 2 ** k) for k in range(self.tries - 1)]

    def last_good(self, rel: str):
        with self.lock:
            return self.got.get(rel) or self.known.get(rel)

    def note(self, rel: str, items):
        if items:
            with self.lock:
                self.got[rel] = _copy(items)

    def save(self):
        """The record: every folder's last good listing (this run's over the earlier ones)."""
        if not self.path:
            return
        with self.lock:
            folders = {**self.known, **self.got}
        d = dict(entry=self.eid, folders={rel: [[i.path, i.is_dir, i.size, i.approx] for i in its]
                                           for rel, its in folders.items()})
        with contextlib.suppress(OSError):
            _tut._atomic(self.path, json.dumps(d))


def _fetch_dir(eid: str, rel: str, url: str, how: Lister, prev) -> list[Item] | None:
    """The folder's items from EBI, sorted; None when every try failed and a last good listing stands in."""
    where = f"EMPIAR-{eid} {rel + '/' if rel else '(the entry)'}"
    waits, why = how.waits(), ""
    for attempt in range(how.tries):
        try:
            with _urlopen(url, timeout=TIMEOUT_S) as r:
                text = r.read().decode("utf-8", "replace")
            found = _parse_index(text)
            whole = "</html>" in text.lower()
            if not found and not whole:
                # a 200 without an index (empty or cut short): EBI answered EMPIAR-10737's root so once
                # and the whole entry walked as 0 files; asked again it listed 3,448
                why = f"the answer is not a folder listing ({len(text)} characters)"
            elif prev and not found:
                why = "the listing came back empty"
            elif prev and not whole and len(found) < len(prev):
                why = "the listing was cut short"
            else:
                items = [Item((rel + "/" if rel else "") + n, d, s, a) for n, d, s, a in found]
                return sorted(items, key=lambda i: (not i.is_dir, i.path))
        except urllib.error.HTTPError as e:
            if e.code == 404 and not prev:
                raise FileNotFoundError(f"EMPIAR-{eid}: no folder {rel or '/'} (404)") from None
            if e.code < 500 and e.code not in (404, 408, 429):
                raise
            why = _why(e)
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            why = _why(e)
        if attempt < len(waits):
            if how.log:
                how.log(f"[empiar] the file list of {where} could not be read ({why}); asking again in "
                        f"{waits[attempt]:.0f} s (try {attempt + 2} of {how.tries})")
            _list_sleep(waits[attempt], how.stop)
    if prev:
        if how.log:
            how.log(f"[empiar] the file list of {where} could not be read ({why}); its last good listing is used")
        return None
    raise ListingError(f"the EMPIAR file list could not be read ({where}: {why}); {how.then}")


def list_dir(eid: str, rel: str = "", how: Lister | None = None) -> list[Item]:
    """One folder of the entry (rel: "" = the entry's own), folders first. Asked again within LIST_CACHE_S (or while
    another thread is fetching it): the same answer, fetched once. how: tries, waits and last good listings (Lister)."""
    how = how or Lister()
    rel = rel.strip("/")
    url = http_root(eid) + "/".join(urllib.parse.quote(p) for p in rel.split("/") if p) + ("/" if rel else "")
    with _lists_lock:
        ent = _lists.setdefault(url, [0.0, None, threading.Lock()])
    with ent[2]:
        if ent[1] is None or time.time() - ent[0] > LIST_CACHE_S:
            prev = how.last_good(rel) or ent[1]
            items = _fetch_dir(eid, rel, url, how, prev)
            if items is None:                             # (not cached: asked again next time)
                return _copy(prev)
            ent[0], ent[1] = time.time(), items
        how.note(rel, ent[1])
        return _copy(ent[1])


def listing(entry, rel: str = "") -> dict:
    """The page's tree: one folder at a time."""
    eid = entry_id(entry)
    items = list_dir(eid, rel)
    return dict(entry=f"EMPIAR-{eid}", path=rel.strip("/"), items=[i.as_dict() for i in items],
                bytes=sum(i.size or 0 for i in items if not i.is_dir), approx=any(i.approx for i in items if not i.is_dir))


def _norm(p: str) -> str:
    p = str(p).strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.strip("/")


def _glob(p: str) -> bool:
    return any(c in p for c in "*?[")


def walk(eid: str, bases, log=None, how: Lister | None = None) -> list[Item]:
    """Every file below the given folders (listed MAX_DIRS at most, 8 at once; how: list_dir's Lister)."""
    todo, seen, files = list(dict.fromkeys(bases)), set(), {}
    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="empiar-list") as pool:
        while todo:
            batch = []
            while todo and len(batch) < 64:
                d = todo.pop(0)
                if d not in seen:
                    seen.add(d)
                    batch.append(d)
            if not batch:
                break
            if len(seen) > MAX_DIRS:
                raise ValueError(f"EMPIAR-{eid}: more than {MAX_DIRS} folders to list; choose folders or patterns")
            for d, items in zip(batch, pool.map(lambda x: list_dir(eid, x, how), batch)):
                for i in items:
                    if i.is_dir:
                        todo.append(i.path)
                    else:
                        files[i.path] = i
            if log and len(seen) % 200 < len(batch):
                log(f"[empiar] listed {len(seen)} folders, {len(files)} files")
    return [files[k] for k in sorted(files)]


def is_movie(path: str) -> bool:
    from .moviejobs import is_reference
    return path.lower().endswith(MOVIE_EXT) and not is_reference(path)


_EXT = re.compile(r"\.(mrcs?|tiff?|eer|bz2|gz|xz|zst|frames|st|star|box|cbox|coord|dat|txt|ctf|log|jpe?g|png|xml|mdoc|"
                  r"json|cs|dm4|gain)$", re.I)


def _strip_ext(name: str) -> str:
    """A file name without its known extensions (x.frames.mrc.bz2 -> x), dots inside the name kept: SerialEM names
    movies x_Oct04_20.14.34.tif, and cutting at the first dot gave every movie of a minute one stem."""
    while True:
        c = _EXT.sub("", name)
        if c == name or not c:
            return name
        name = c


def _stem(path: str) -> str:
    return _strip_ext(path.rsplit("/", 1)[-1])


def keep_movies(items: list[Item], keep: set) -> tuple[list[Item], list[Item]]:
    """(kept, left out): the movies not in keep left out with the other files of their name stem (.mdoc, .xml, .jpg
    beside them); every other file kept."""
    loc = lambda i: (i.path.rsplit("/", 1)[0] if "/" in i.path else "", _stem(i.path))     # noqa: E731
    movies = [i for i in items if is_movie(i.path)]
    gone_stems = {loc(i) for i in movies if i.path not in keep}
    keep_stems = {loc(i) for i in movies if i.path in keep}
    out, dropped = [], []
    for i in items:
        if (is_movie(i.path) and i.path not in keep) or \
                (not is_movie(i.path) and loc(i) in gone_stems and loc(i) not in keep_stems):
            dropped.append(i)
        else:
            out.append(i)
    return out, dropped


# ------------------------------------------------------------------------------------- best by deposited metadata
_MIC_SUFFIX = re.compile(r"[_-](dw|nodw|doseweighted|dose_weighted|aligned_mic|aligned|mic|frames|fractions|eer|"
                         r"patch_aligned|rigid_aligned|movie|sum|avg|st|ali|sumcorr|autopick|manualpick|extract)$")
_LEGINON_DW = re.compile(r"-[a-z0-9]{1,3}-dw$")       # Leginon's dose-weighted sums: <movie>-<preset>-DW (x-s-DW, x-b-DW)
_UID = re.compile(r"^\d{12,}_")                       # cryoSPARC's uid before an imported file's name


def deposited_key(name: str) -> str:
    """A movie's / micrograph's name as the deposition's star files and the entry's files share it: the file name without
    folders, extensions (.mrc, .tif, .frames.mrc, .tif.bz2, RELION's ":mrc"), a cryoSPARC uid and the suffixes motion
    correction and picking add (_frames_aligned_mic_DW, _fractions, _st_movie, _ali_DW, -s-DW, _SumCorr, _autopick ...),
    dots as underscores (RELION projects of SerialEM movies x_12.46.42.tif name the micrograph x_12_46_42.mrc), lower
    case. Folders are left out, so two folders with the same file names (EMPIAR-10028's part1/001 and part2/001) share
    a key."""
    b = str(name).replace("\\", "/").rsplit("/", 1)[-1].split(":", 1)[0].lower()
    b = _strip_ext(b).replace(".", "_")
    b = _UID.sub("", b)
    while True:
        c = _MIC_SUFFIX.sub("", _LEGINON_DW.sub("", b))
        if c == b or not c:
            return b
        b = c


COORD_FILES = (".box", ".cbox", ".coord", ".coords", ".dat", ".txt")    # one micrograph's picks, a row per particle


def _coordinate_rows(path: str) -> int | None:
    """Rows of a per-micrograph coordinate file (EMAN .box, .coord, plain x y columns): lines that start with two
    numbers; None when no line does (not a coordinate file)."""
    n = seen = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            t = line.replace(",", " ").split()
            if not t or t[0].startswith(("#", ";", "_", "data_", "loop_")):
                continue
            seen += 1
            try:
                float(t[0]), float(t[1])
            except (ValueError, IndexError):
                continue
            n += 1
    return n if n or not seen else None


def _looks_star(path: str) -> bool:
    """A STAR file whatever its extension (EMPIAR-10025's particles are run1_shiny_mp007_data_dotstar.txt)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            head = fh.read(1 << 16)
    except OSError:
        return False
    return any(ln.lstrip().startswith(("data_", "loop_")) for ln in head.splitlines())


def deposited_metadata(paths: list[str]) -> dict:
    """Per micrograph (deposited_key) from the entry's own files: particles (rows of every particles star:
    rlnCoordinateX or rlnImageName, summed over the files; a star without rlnMicrographName - RELION's per-micrograph
    x_autopick.star / x_extract.star - and a coordinate file (.box, .coord, .dat ...) count for the micrograph its
    file name names), ctf_res (rlnCtfMaxResolution: a micrographs star's, else the particles'), ctf_fom; and what each
    file was read as (per-micrograph files summed into one line per kind)."""
    from .star import read_star
    count, ctf, fom, used = {}, {}, {}, []
    per = {}                                          # per-micrograph files: kind -> [files, rows]

    def one_file(kind, p, rows):
        k = deposited_key(os.path.basename(p))
        count[k] = count.get(k, 0) + rows
        e = per.setdefault(kind, [0, 0, set()])
        e[0] += 1
        e[1] += rows
        e[2].add(k)
    for p in paths:
        if p.lower().endswith(COORD_FILES) and not _looks_star(p):
            try:
                rows = _coordinate_rows(p)
            except OSError as e:
                used.append(dict(file=os.path.basename(p), kind="unreadable", error=str(e)[:200]))
                continue
            if rows is None:
                used.append(dict(file=os.path.basename(p), kind="not coordinates"))
            else:
                one_file("coordinates", p, rows)
            continue
        try:
            blocks = read_star(p)
        except Exception as e:                            # noqa: BLE001 - one unreadable file: the others rank
            used.append(dict(file=os.path.basename(p), kind="unreadable", error=str(e)[:200]))
            continue
        tables = [b for b in blocks.values() if hasattr(b, "columns")]
        t = next((b for b in reversed(tables) if "rlnMicrographName" in b.columns), None)
        if t is None:
            c = next((b for b in reversed(tables) if "rlnCoordinateX" in b.columns), None)
            if c is not None:
                one_file("coordinates (star)", p, len(c))
            else:
                used.append(dict(file=os.path.basename(p), kind="no rlnMicrographName"))
            continue
        keys = [deposited_key(x) for x in t["rlnMicrographName"].astype(str)]
        parts = "rlnCoordinateX" in t.columns or "rlnImageName" in t.columns
        res = t["rlnCtfMaxResolution"].astype(float).to_numpy() if "rlnCtfMaxResolution" in t.columns else None
        fm = t["rlnCtfFigureOfMerit"].astype(float).to_numpy() if "rlnCtfFigureOfMerit" in t.columns else None
        if parts:
            for k in keys:
                count[k] = count.get(k, 0) + 1
        for i, k in enumerate(keys):
            if res is not None and (not parts or k not in ctf) and np.isfinite(res[i]) and res[i] > 0:
                ctf[k] = float(res[i]) if not parts else ctf.get(k, float(res[i]))
            if fm is not None and (not parts or k not in fom):
                fom[k] = float(fm[i])
        used.append(dict(file=os.path.basename(p), kind="particles" if parts else "micrographs", rows=len(t),
                         micrographs=len(set(keys))))
    for kind, (nf, rows, ks) in per.items():
        used.append(dict(file=f"{nf} per-micrograph files", kind=kind, rows=rows, micrographs=len(ks)))
    return dict(particles=count, ctf_res=ctf, ctf_fom=fom, files=used)


def rank_movies(items: list[Item], meta: dict, best_n: int) -> tuple[list[Item], list[Item], list[dict]]:
    """The best_n movies / micrographs of a selection by the deposition's own metadata: most particles first (the
    deposited particle sets: what made it through the authors' processing), then the finest CTF fit (rlnCtfMaxResolution);
    movies the star files do not name come last. Returns (kept items, left out, the ranked table)."""
    have_parts = bool(meta["particles"])
    rows = []
    for i in items:
        if not is_movie(i.path):
            continue
        k = deposited_key(i.path)
        n = meta["particles"].get(k, 0)
        r = meta["ctf_res"].get(k)
        known = k in meta["particles"] or k in meta["ctf_res"]
        rows.append(dict(path=i.path, key=k, particles=n if have_parts else None, ctf_res_a=r, known=known))
    rows.sort(key=lambda d: (not d["known"], -(d["particles"] or 0), d["ctf_res_a"] if d["ctf_res_a"] else 1e9,
                             d["path"]))
    for r_, d in enumerate(rows):
        d["rank"] = r_ + 1
        d["kept"] = r_ < best_n
    kept, dropped = keep_movies(items, {d["path"] for d in rows[:best_n]})
    return kept, dropped, rows


def select(eid: str, files=(), exclude=(), first_n: int = 0, log=None, how: Lister | None = None) -> dict:
    """The files a selection names: folders ("data") or patterns ("data/*.tif", "**/*gain*"; * also crosses "/"),
    nothing = the whole entry; exclude: patterns left out; first_n > 0: only the first N movies (by path), every other
    file kept unless it belongs to a movie left out (same name stem: .mdoc, .xml, .jpg beside it). Checksum files of the
    entry's root and of the chosen folders always come along (small; they check the rest)."""
    pats = [_norm(p) for p in files if _norm(p)] or [""]
    bases, named = set(), set()                          # named: bases the user named as folders / files
    for p in pats:
        if not p:
            bases.add("")
        elif _glob(p):
            head = p.split("/")
            bases.add("/".join(h for h in head[:next(i for i, h in enumerate(head) if _glob(h))]))
        elif "." in p.rsplit("/", 1)[-1]:              # a file: its folder
            bases.add(p.rsplit("/", 1)[0] if "/" in p else "")
            named.add(p.rsplit("/", 1)[0] if "/" in p else "")
        else:                                            # a folder
            bases.add(p)
            named.add(p)
    bases = sorted(bases)
    roots = [b for b in bases if not any(b.startswith(o + "/") for o in bases if o and o != b) and not ("" in bases and b)]
    try:
        items = walk(eid, roots, log=log, how=how)
    except FileNotFoundError:                            # a "folder" that is a file (a name without an extension,
        found = {}                                       # data/NOTES): the files beside it, not its parent's whole
        for b in roots:                                  # tree (walking data/ribosomes of EMPIAR-10045 for NOTES
            try:                                         # listed for 15 min)
                got = walk(eid, [b], log=log, how=how)
            except FileNotFoundError:
                try:
                    list_dir(eid, b, how)
                except FileNotFoundError:                # b itself is no folder: a file of its parent's listing
                    if b not in named:                   # (only a pattern's folder part: nothing matches it, as on
                        continue                         # main - the other names still count)
                    got = [i for i in list_dir(eid, b.rsplit("/", 1)[0] if "/" in b else "", how) if not i.is_dir]
                    if not any(i.path == b for i in got):
                        raise
                else:                                    # b is a folder: a folder below it is missing (an error, not
                    raise                                # a reason to take b for a file and leave it out)
            found.update((i.path, i) for i in got)
        items = [found[k] for k in sorted(found)]

    def chosen(path):
        for p in pats:
            if not p or (path == p or path.startswith(p + "/")) or (_glob(p) and fnmatch.fnmatchcase(path, p)):
                return True
        return False
    ex = [_norm(x) for x in exclude if _norm(x)]
    out = [i for i in items if chosen(i.path) and not any(fnmatch.fnmatchcase(i.path, x) or i.path.startswith(x + "/")
                                                             for x in ex)]
    dropped = []
    if first_n and first_n > 0:
        out, dropped = keep_movies(out, {i.path for i in [i for i in out if is_movie(i.path)][:first_n]})
    dirs = {i.path.rsplit("/", 1)[0] if "/" in i.path else "" for i in out} | {""}
    have = {i.path for i in out}
    extra = [i for i in items if i.path not in have and CHECKSUM_FILE.search(i.path.rsplit("/", 1)[-1])
             and (i.path.rsplit("/", 1)[0] if "/" in i.path else "") in dirs and (i.size or 0) < 64 << 20]
    if "" not in bases:                              # the root's checksum files (and its .xml), not walked
        try:
            extra += [i for i in list_dir(eid, "", how) if not i.is_dir and CHECKSUM_FILE.search(i.path)]
        except Stopped:
            raise
        except Exception:                                # noqa: BLE001 - the files chosen come without them
            pass
    out = sorted({i.path: i for i in out + extra}.values(), key=lambda i: i.path)
    return dict(files=out, dropped=len(dropped), movies=sum(is_movie(i.path) for i in out),
                bytes=sum(i.size or 0 for i in out), approx=any(i.approx for i in out), patterns=pats, exclude=ex)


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
def _sidecar(part: str) -> dict | None:
    try:
        with open(part + ".json", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class _File:
    """One file being fetched: its segments [start, end, done], its .part and .part.json."""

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

    def save(self, force=False) -> bool:
        """The .part.json now (force) or at most every PUBLISH_S; whether it was written."""
        if not force and time.time() - self.saved < PUBLISH_S:
            return False
        if self.lost is not None and self.lost.is_set():
            return False
        with self.lock:                                # (written under the lock: a reset cannot come between the state
            d = dict(size=self.size, etag=self.etag, validator=self.validator,       # taken and its record written)
                     size_at_end=self.size_at_end, mode=self.mode,
                     segments=[list(s) for s in self.segs], url=self.https)
            self.saved = time.time()
            try:
                _tut._atomic(self.part + ".json", json.dumps(d))
                return True
            except OSError:
                return False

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
            self.remaining = 1
            try:                                         # (a record of the new plan, not none: the .part stays shown
                _tut._atomic(self.part + ".json", json.dumps(dict(   # to be Celeris's - a start keeps one without)
                    size=None, etag="", validator="", size_at_end=False, mode=self.mode, segments=[[0, None, 0]],
                    url=self.https)))
                self.saved = time.time()
            except OSError as e:                         # (the old record and the .part stay as they were: emptied
                raise DownloadError(                     # under a record that names old segments, or with none, the
                    f"{self.rel}: its .part.json could not be rewritten ({e.strerror or e}); stopped before its .part "
                    "was emptied - resume fetches it again") from None   # next start could not use it)
            with open(self.part, "wb"):
                pass
        return done


class _Restart(Exception):
    pass


class _ToFtp(_Restart):
    """https failed for a segment: the whole file again from FTP (bytes of two copies are never joined)."""


def _strong(etag: str) -> str:
    """An ETag that may go in If-Range (a strong one), else ""."""
    etag = (etag or "").strip()
    return "" if not etag or etag.startswith("W/") else etag


def _validator(headers) -> str:
    """What names the copy an answer came from: its strong ETag, else its Last-Modified; "" when it has neither."""
    return _strong(headers.get("ETag") or "") or (headers.get("Last-Modified") or "").strip()


def _pause(stop, seconds: float) -> bool:
    """The back-off between attempts; True when stopped meanwhile (tests make it instant)."""
    return stop.wait(seconds)


def _head(url: str):
    """(size, etag, validator) of a file over https - validator as a GET's (_validator: strong ETag, else
    Last-Modified) - (None, "", "") when the host does not say."""
    try:
        with _urlopen(url, method="HEAD", timeout=30) as r:
            n = r.headers.get("Content-Length")
            return (int(n) if n and n.isdigit() else None), (r.headers.get("ETag") or ""), _validator(r.headers)
    except Exception:                                   # noqa: BLE001 - the GET says it then
        return None, "", ""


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
                        with f.lock:                     # (a reset of the file cannot come between)
                            if f.gen != gen or (f.lost is not None and f.lost.is_set()):
                                return False
                            pos = seg[0] + seg[2]
                            room = len(b) if end is None else max(0, end - pos)
                            b = b[:room]
                            _pwrite(fd, b, pos)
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


# Without a published checksum the size alone passed two EMPIAR-10988 tilt movies whose LZW data were damaged in the
# middle (a wget download; fetched again they decoded): image files are read through before they count.
DECODE_EXTS = (".tif", ".tiff", ".eer", ".mrc", ".mrcs", ".st", ".ali", ".map", ".rec")
DECODED = "decoded"                      # .verified.json's third field for a file read through without a checksum


def _ver_tag(chk: dict) -> str:
    """.verified.json's third field for a check: the md5 digest as it is (older files hold it so), another algorithm's
    as "algo:hex", DECODED for a file read through, "" for size alone."""
    if chk.get("algo"):
        return chk.get("got", "") if chk["algo"] == "md5" else f"{chk['algo']}:{chk.get('got', '')}"
    return DECODED if chk.get("by") == "decode" else ""


def _ver_matches(v, c) -> bool:
    """Whether a remembered check (v: size, mtime, field) holds the published checksum c (algo, hex) itself."""
    return len(v) > 2 and v[2] == (c[1] if c[0] == "md5" else f"{c[0]}:{c[1]}")


def decode_check(path: str, name: str = "") -> str | None:
    """None when an image file reads as its format, else what is wrong: TIFF - every page decoded (LZW / zlib damage
    anywhere); EER - the TIFF structure and its pages' list (the frames' own codec is not run); MRC - an MRC header,
    the file at least as long as header, extended header and data, and the last section readable (_mrc_check). name: the file's
    name when path is a partial download (.part)."""
    import logging
    low = (name or path).lower()

    class _Warned(logging.Handler):                          # tifffile logs a broken page chain and reads on: damage
        def __init__(self):
            super().__init__(logging.WARNING)
            self.msgs, self.tid = [], threading.get_ident()

        def emit(self, record):                              # (this check's own: checks of other files run on other
            if record.thread == self.tid:                    # threads, their warnings are theirs)
                self.msgs.append(record.getMessage())
    tlog = logging.getLogger("tifffile")
    warned = _Warned()
    tlog.addHandler(warned)
    try:
        if low.endswith((".tif", ".tiff")):
            import tifffile
            with tifffile.TiffFile(path) as tf:
                if not len(tf.pages):
                    return "no TIFF pages"
                for page in tf.pages:
                    page.asarray()
            if warned.msgs:
                return f"TIFF structure: {warned.msgs[0][:160]}"
        elif low.endswith(".eer"):
            import tifffile
            with tifffile.TiffFile(path) as tf:
                if not len(tf.pages):
                    return "no EER frames"
                _ = tf.pages[-1].shape
        else:
            return _mrc_check(path)
    except Exception as e:                                   # any failure to read is a damaged file
        return f"{type(e).__name__}: {str(e)[:160]}"
    finally:
        tlog.removeHandler(warned)
    if warned.msgs and low.endswith(".eer"):
        return f"EER structure: {warned.msgs[0][:160]}"
    return None


def _mrc_check(path: str) -> str | None:
    """decode_check of an MRC-like file (.mrc / .mrcs / .st / .ali / .map / .rec): damaged only when the header is not
    an MRC header (sizes <= 0, a negative extended header, no MRC data mode) or the file is SHORTER than header +
    extended header + data (cut short), or its last section cannot be read. Valid files that a strict reader refuses
    pass: no 'MAP ' id (older IMOD), bytes after the data (padding), mode 101 (IMOD's 4-bit, two pixels a byte, rows
    padded to a byte)."""
    import warnings

    import mrcfile
    import numpy as np
    from mrcfile.utils import data_dtype_from_header
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mrcfile.open(path, permissive=True, header_only=True) as m:
            h = m.header
            if h is None:
                return "no MRC header"
            nx, ny, nz, mode, nsym = (int(h.nx), int(h.ny), int(h.nz), int(h.mode), int(h.nsymbt))
            if min(nx, ny, nz) <= 0 or nsym < 0:
                return f"not an MRC header: {nx} x {ny} x {nz}, extended header {nsym} bytes"
            if mode == 101:
                dt, sec = None, (nx + 1) // 2 * ny
            else:
                try:
                    dt = data_dtype_from_header(h)
                except ValueError:
                    return f"not an MRC header: mode {mode}"
                sec = nx * ny * dt.itemsize
    want = 1024 + nsym + sec * nz
    got = os.path.getsize(path)
    if got < want:
        return f"{got:,} bytes, the MRC header describes {want:,} (cut short)"
    with open(path, "rb") as f:                              # the last section read through
        f.seek(1024 + nsym + (nz - 1) * sec)
        b = f.read(sec)
    if len(b) < sec:
        return f"the last section reads {len(b):,} of {sec:,} bytes"
    if dt is not None:
        _ = float(np.frombuffer(b, dt).astype("float64").sum())
    return None


def _check(rel: str, path: str, sums: dict, stop) -> dict:
    """The published checksum of rel against the file (when the entry has one); else an image file read through
    (decode_check: {"by": "decode", "ok": ...}), else {"by": "size"}."""
    c = published(sums, rel)
    if not c:
        if rel.lower().endswith(DECODE_EXTS):
            why = decode_check(path, rel)
            return dict(by="decode", ok=why is None, **({"why": why} if why else {}))
        return dict(by="size")
    algo, want = c
    got = _hash(path, algo, stop)
    return dict(by=algo, algo=algo, expected=want, got=got, ok=got == want)


def _record(manifest: dict, rel, full, size, chk, method, url):
    with manifest["_lock"]:
        manifest["files"][rel] = dict(path=rel, local=full, size=size, check=chk.get("by", "size"),
                                      **({chk["algo"]: chk["got"]} if chk.get("algo") else {}), method=method, url=url)


def _fs_offset_ns(dest: str) -> int | None:
    """How far the clock that stamps files in dest runs ahead of this one (ns; a file server's own clock): a file
    made there, its mtime against the time after it was made. None when no file can be made, or this clock stepped
    meanwhile (the time paired with the mtime would be off by the step). A coarse stamp (FAT: 2 s)
    or a slow answer reads the server's clock earlier: files look younger and wait longer, never less."""
    import uuid
    p = os.path.join(dest, f".celeris_clock_{os.getpid()}_{uuid.uuid4().hex[:8]}")
    try:
        t0, w0 = time.time_ns(), time.monotonic_ns()
        with open(p, "wb"):
            pass
        m = os.stat(p).st_mtime_ns
        t = time.time_ns()                               # (after: a slow file server reads as a clock behind, so
        w = time.monotonic_ns()                          # files wait longer, never as one ahead)
    except OSError:
        return None
    finally:
        with contextlib.suppress(OSError):
            os.remove(p)
    if abs((t - t0) - (w - w0)) > 50_000_000:            # (this clock stepped during the probe: not measured)
        return None
    return m - t


_clock_lock = threading.Lock()


def _clock_ns(ver, path: str | None = None) -> int:
    """How far the clock that stamps path's folder runs ahead of this one: measured once per folder (_fs_offset_ns,
    kept on ver: a sub-folder may be another file server's), else the destination's (ver.clock_ns, download)."""
    base = int(getattr(ver, "clock_ns", 0) or 0)
    if ver is None or path is None:
        return base
    d = os.path.dirname(os.path.realpath(path))         # (a link: the clock of the folder its file is in)
    with _clock_lock:
        cache = ver.__dict__.setdefault("clocks", {})
        if d in cache:
            return cache[d]
    off = _fs_offset_ns(d) if os.path.isdir(d) else None
    if off is None:                                      # (not measurable - a read-only folder: its clock taken as
        off = min(base, 0) - int(UNKNOWN_CLOCK_S * 1e9)  # behind, so its files must be older to be remembered)
    with _clock_lock:
        return cache.setdefault(d, int(off))


def _now_ns(ver, path: str | None = None) -> int:
    """Now on the clock that stamps path's folder (_clock_ns)."""
    return time.time_ns() + _clock_ns(ver, path)


def _begin(path: str, ver=None):
    """(stat, time) of a file as its check begins, the time on its folder's clock (_remember: remembered only when the
    mtime was SETTLE_S old then)."""
    return os.stat(path), _now_ns(ver, path)


def _settle_due(path: str, ver=None) -> float:
    """When (time.time()) a file's mtime is SETTLE_S old on its folder's clock; now when that is more than
    SETTLE_WAIT_MAX away (an mtime well ahead of this clock: checked at once, not remembered) or the file cannot be read
    (its check says why). (Capped at SETTLE_S from now, a file stamped a few ms ahead of this clock - coarse
    timestamps, the folder probe read up to a step behind - began its check short of SETTLE_S past its mtime and was
    not remembered.)"""
    try:
        m = (os.stat(path).st_mtime_ns - _clock_ns(ver, path)) / 1e9
    except OSError:
        return time.time()
    now = time.time()                                                     # (after the stat and the clock probe)
    due = m + SETTLE_S + 0.01                                             # (0.01: float seconds round)
    return due if due - now <= SETTLE_WAIT_MAX else now


def _settle_wait(path: str, stop, ver=None, most: float | None = None) -> float:
    """Wait (at most `most` s) until a file this job wrote is settled (_settle_due) before its check; returns early
    when stopped. The time waited. Not settled after it: checked all the same, not remembered (_remember)."""
    w = min(_settle_due(path, ver) - time.time(), SETTLE_WAIT_MAX)
    if most is not None:
        w = min(w, most)
    if w > 0:
        t0 = time.monotonic()
        stop.wait(w)
        return time.monotonic() - t0
    return 0.0


class _Settle:
    """The checks of files this job wrote, each begun once its file is settled (_settle_due; its mtime never set), on
    up to n threads, while the downloads go on: a file finished waits about SETTLE_S, no connection waits for it.
    Stopped: the checks not begun are dropped, also those queued in the pool (each file's .part and record are
    complete: a resume checks it). A thread that cannot be started runs the check on the thread that has it (a check
    is never lost, and runs once)."""

    def __init__(self, run, n: int, stop, ver=None):
        import heapq
        self._heap, self._push, self._pop = [], heapq.heappush, heapq.heappop
        self.run, self.stop, self.ver = run, stop, ver
        self.cv, self.closed, self.seq, self.begun = threading.Condition(), False, 0, {}
        self.pool = ThreadPoolExecutor(max_workers=max(1, n), thread_name_prefix="empiar-check")
        self.futs = []
        self.thread = threading.Thread(target=self._loop, daemon=True, name="empiar-settle")
        try:
            self.thread.start()
        except RuntimeError:                             # (no thread: put runs each check where it is called)
            self.thread = None

    def put(self, f, path: str) -> None:
        if self.stop.is_set():
            return
        if self.thread is None:
            _settle_wait(path, self.stop, self.ver)
            self._once(f)
            return
        wait = min(max(0.0, _settle_due(path, self.ver) - time.time()), SETTLE_WAIT_MAX)   # (a wall-clock step
        due = time.monotonic() + wait                    # meanwhile holds nothing: monotonic, at most SETTLE_WAIT_MAX)
        with self.cv:
            self.seq += 1
            self._push(self._heap, (due, self.seq, f))
            self.cv.notify()

    def _once(self, f) -> None:
        """f's check, once (a submit whose thread could not start may still have queued it) and not after a stop."""
        with self.cv:                                    # (f kept with its id: a freed object's id is reused)
            if id(f) in self.begun or self.stop.is_set():
                return
            self.begun[id(f)] = f
        self.run(f)

    def _submit(self, f) -> None:
        try:
            self.futs.append(self.pool.submit(self._once, f))
        except RuntimeError:                             # (no thread for the pool: here)
            self._once(f)

    def _loop(self):
        with self.cv:
            while True:
                if self.stop.is_set():
                    self._heap.clear()
                now = time.monotonic()
                while self._heap and self._heap[0][0] <= now:
                    f = self._pop(self._heap)[2]
                    self.cv.release()                    # (a check run here must not hold put back)
                    try:
                        self._submit(f)
                    finally:
                        self.cv.acquire()
                if self.closed and not self._heap:
                    return
                self.cv.wait(timeout=min(0.2, max(0.01, self._heap[0][0] - now)) if self._heap else 0.2)
                # (at most 0.2 s: a stop is seen at once - it has no hook to wake this condition)

    def close(self) -> None:
        """Every file put checked (or dropped when stopped); then the threads end."""
        with self.cv:
            self.closed = True
            self.cv.notify()
        if self.thread is not None:
            self.thread.join()
        while self._heap and not self.stop.is_set():     # (left by a scheduler that ended early: here)
            due, _, f = self._pop(self._heap)
            if due > time.monotonic():
                self.stop.wait(due - time.monotonic())
            self._once(f)
        self.pool.shutdown(wait=True)
        for fu in self.futs:
            fu.result()


def _remember(ver, rel: str, full: str, tag: str, begin) -> None:
    """A passed check into .verified.json (ver), only when the file still has the size and mtime it had when its check
    began and that mtime was at least SETTLE_S old then (begin: _begin's) - a younger one may be shared by a write in the
    same timestamp step, before or during the check. Else nothing is kept: the next pass checks the file again."""
    st0, t0 = begin
    try:
        st = os.stat(full)
    except OSError:
        return
    if (st.st_size, st.st_mtime_ns) != (st0.st_size, st0.st_mtime_ns) or st0.st_mtime_ns > t0 - int(SETTLE_S * 1e9):
        return
    ver.add(rel, full, tag, st=st, mark=SETTLED)


def _forget(ver, rel: str) -> None:
    """A failed check: whatever .verified.json held for rel goes (a later mtime may not land on it again)."""
    if rel in ver.d:
        with ver.lock:
            ver.d.pop(rel, None)
            with contextlib.suppress(OSError):     # (not written: a refetch's _remember writes the record anew)
                _tut._atomic(ver.path, json.dumps(ver.d, indent=0))


def _settled_then(ver, v) -> bool:
    """Whether a record without the SETTLED field (an older version's) was of a settled file: its mtime SETTLE_S or
    more before the record file was last written (as this run found it: no earlier than any entry it holds). An older
    record keeps no time of its own; without this every one was checked again after an upgrade - a resume read
    hundreds of GB through. An entry remembered within SETTLE_S of its file's last write before that is checked again."""
    w = getattr(ver, "written_ns", None)
    return w is not None and len(v) > 1 and int(v[1]) <= int(w) - int(SETTLE_S * 1e9)


def _already(rel, full, it: Item, ver, sums, stop, manifest, prog, method, url, log_bad=None) -> bool:
    """A file in place: checked before (.verified.json, by size and mtime) or now (size, published checksum)."""
    c = published(sums, rel)
    try:
        st = os.stat(full)
    except OSError:
        return False
    v = ver.d.get(rel)
    fresh = bool(v) and v[0] == st.st_size and v[1] == st.st_mtime_ns and (
        (len(v) > 3 and v[3] == SETTLED) or _settled_then(ver, v))
    if not c and rel.lower().endswith(DECODE_EXTS):            # checked by size alone before decode_check: again
        fresh = fresh and len(v) > 2 and v[2] == DECODED
    if fresh and (not c or _ver_matches(v, c)) and (it.size is None or it.approx or st.st_size == it.size):
        chk = dict(by=c[0], algo=c[0], got=c[1]) if c else dict(by="decode" if rel.lower().endswith(DECODE_EXTS) else "size")
    else:
        if (it.approx or it.size is None) and method == "https":
            n = _head(url)[0]
            if n is not None:
                it.size, it.approx = n, False
        if it.size is not None and (st.st_size != it.size if not it.approx else abs(st.st_size - it.size) > 0.02 * it.size):
            return False
        begin = st, _now_ns(ver, full)
        chk = _check(rel, full, sums, stop)
        if chk.get("ok") is False:
            _forget(ver, rel)
            if log_bad is not None:
                log_bad(f"[empiar] {rel}: {chk.get('why') or 'checksum differs'} - fetched again")
            return False
        _remember(ver, rel, full, _ver_tag(chk), begin)     # (not when written less than SETTLE_S before: checked again)
    prog.resize(it.size, st.st_size)
    prog.have(st.st_size)
    prog.end_file(rel, True)
    _record(manifest, rel, full, st.st_size, chk, method, url)
    return True


# ------------------------------------------------------------------------------------------------- aspera
ASCP_LINE = re.compile(r"^(?P<name>\S.*?)\s+(?P<pct>\d{1,3})%\s+(?P<amt>[\d.]+\s*[KMGT]?B)\s+(?P<rate>[\d.]+\s*[KMGT]?b/s)")


def check_aspera(ascp: str, key: str) -> list[str]:
    """What is missing for an aspera download (the user's own ascp program and key file)."""
    out = []
    a = os.path.expanduser(str(ascp or "").strip())
    k = os.path.expanduser(str(key or "").strip())
    if not a:
        out.append("give the path to your ascp program (ascp): Celeris does not download or ship it")
    elif not (os.path.isfile(a) and os.access(a, os.X_OK)):
        out.append(f"ascp {a}: not an executable file")
    if not k:
        out.append("give your Aspera key file (aspera_key): Celeris does not download or ship it")
    elif not os.path.isfile(k):
        out.append(f"aspera_key {k}: no such file")
    return out


def aspera_command(s, eid: str, list_file: str, dest_dir: str) -> list[str]:
    """The ascp command for the files of one folder (EMPIAR FAQ's flags; -k 2 resumes a partial file)."""
    netssl.allowed()                                    # (the administrator's policy: downloads)
    return [os.path.expanduser(s.ascp), "-QT", "-l", str(s.aspera_rate or "200M"), f"-P{ASPERA_PORT}", "-k", "2",
            "-i", os.path.expanduser(s.aspera_key), "--mode=recv", f"--host={aspera_host()}",
            f"--user={s.aspera_user or 'fasp-public'}", f"--file-list={list_file}", dest_dir]


def remote_path(eid: str, rel: str) -> str:
    return f"/empiar/world_availability/{eid}/{rel}"


def _exact_sizes(eid: str, items: list[Item], log) -> None:
    """Exact sizes of items with rounded ones (HEAD over https, 16 at once; FTP LIST of the folder when HEAD fails)."""
    need = [i for i in items if i.approx or i.size is None]
    if not need:
        return
    log(f"[empiar] exact sizes of {len(need)} files")

    def one(i):
        q = "/".join(urllib.parse.quote(p) for p in i.path.split("/"))
        n = _head(http_root(eid) + q)[0]
        if n is not None:
            i.size, i.approx = n, False
    with ThreadPoolExecutor(max_workers=16, thread_name_prefix="empiar-head") as pool:
        list(pool.map(one, need))
    left = {}
    for i in need:
        if i.approx:
            left.setdefault(i.path.rsplit("/", 1)[0] if "/" in i.path else "", []).append(i)
    for d, its in left.items():
        try:
            u = urllib.parse.urlparse(ftp_root(eid) + d)
            netssl.allowed()                            # (the administrator's policy: downloads)
            f = ftplib.FTP(u.hostname, timeout=30)
            f.login()
            lines = []
            f.retrlines("LIST " + u.path, lines.append)
            f.close()
            sizes = {}
            for ln in lines:
                parts = ln.split(None, 8)
                if len(parts) == 9 and parts[4].isdigit():
                    sizes[parts[8]] = int(parts[4])
            for i in its:
                n = sizes.get(i.path.rsplit("/", 1)[-1])
                if n is not None:
                    i.size, i.approx = n, False
        except Exception:                                # noqa: BLE001 - the rounded size then (checked within 2 %)
            pass


def _ascp_bytes(txt: str) -> float:
    m = re.match(r"([\d.]+)\s*([KMGT]?)", txt.strip())
    return float(m.group(1)) * _UNITS[m.group(2).upper()] if m else 0.0


def _download_aspera(eid, items, dest, s, stop, prog: Progress, ver, sums, manifest, log, set_cmd):
    miss = check_aspera(s.ascp, s.aspera_key)
    if miss:
        raise DownloadError("aspera: " + "; ".join(miss))
    errs = []
    groups: dict[str, list[Item]] = {}
    for it in items:
        full = os.path.join(dest, *it.path.split("/"))
        if _already(it.path, full, it, ver, sums, stop, manifest, prog, "aspera", remote_path(eid, it.path), log):
            continue
        groups.setdefault(it.path.rsplit("/", 1)[0] if "/" in it.path else "", []).append(it)
    work = os.path.join(dest, ".celeris_aspera")
    os.makedirs(work, exist_ok=True)
    n_sess = max(1, int(getattr(s, "connections", 1) or 1))
    units = []                                            # (folder, files): each folder's files dealt over the sessions
    for d, its in groups.items():
        k = min(n_sess, len(its))
        parts = [[] for _ in range(k)]
        load = [0] * k
        for it in sorted(its, key=lambda i: -(i.size or 0)):   # largest first onto the lightest list
            j = load.index(min(load))
            parts[j].append(it)
            load[j] += it.size or 0
        units += [(d, sorted(x, key=lambda i: i.path)) for x in parts if x]

    def one(gi, d, its):
        if stop.is_set():
            raise Stopped()
        waited = [0.0]                                    # (seconds this list's checks waited for files to settle)
        ddir = os.path.join(dest, *d.split("/")) if d else dest
        os.makedirs(ddir, exist_ok=True)
        lst = os.path.join(work, f"list{gi:04d}.txt")
        with open(lst, "w", encoding="utf-8") as fh:
            fh.write("".join(remote_path(eid, i.path) + "\n" for i in its))
        cmd = aspera_command(s, eid, lst, ddir)
        set_cmd(cmd)
        sizes = {i.path.rsplit("/", 1)[-1]: i for i in its}
        seen = {n: 0 for n in sizes}

        def on_disk(name):
            p = os.path.join(ddir, name)
            for q in (p, p + ".aspx", p + ".partial"):
                with contextlib.suppress(OSError):
                    return os.path.getsize(q)
            return 0
        for n, it in sizes.items():
            got = on_disk(n)
            seen[n] = got
            prog.have(got)
        last_err, ok = "", False
        for attempt in range(1, RETRIES + 1):
            log(f"[empiar] aspera, {len(its)} files into {ddir} (attempt {attempt}): {' '.join(cmd[:1] + ['...'] + cmd[-4:])}")
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            buf, lines = b"", []
            stop_t = threading.Thread(target=lambda: (stop.wait(), p.poll() is None and p.terminate()), daemon=True)
            stop_t.start()

            def take(text):
                m = ASCP_LINE.match(text.strip())
                if m and m.group("name").strip().rsplit("/", 1)[-1] in sizes:
                    name = m.group("name").strip().rsplit("/", 1)[-1]
                    it = sizes[name]
                    n = int(int(m.group("pct")) / 100 * (it.size or _ascp_bytes(m.group("amt"))))
                    n = max(n, on_disk(name))
                    if n > seen[name]:
                        prog.add(n - seen[name])
                        seen[name] = n
                    prog.start_file(it.path, seen[name], it.size)
                elif text.strip():
                    lines.append(text.strip())
            while True:
                b = p.stdout.read1(1 << 14) if hasattr(p.stdout, "read1") else p.stdout.read(1 << 14)
                if not b:
                    break
                buf += b
                parts = re.split(rb"[\r\n]", buf)
                buf = parts.pop()
                for x in parts:
                    take(x.decode("utf-8", "replace"))
            take(buf.decode("utf-8", "replace"))
            rc = p.wait()
            if stop.is_set():
                raise Stopped()
            for n in sizes:                               # what is on disk now (a resumed file, an unparsed line)
                got = on_disk(n)
                if got != seen[n]:
                    prog.add(got - seen[n])
                    seen[n] = got
            if rc == 0:
                ok = True
                break
            last_err = next((x for x in reversed(lines) if re.search(r"error|fail|denied|refused|timeout", x, re.I)),
                            lines[-1] if lines else f"exit code {rc}")
            log(f"[empiar] ascp ended with code {rc}: {last_err}")
            if re.search(r"authenticat|permission denied|key", last_err, re.I):
                break                                     # a key / login problem does not go away by retrying
            if _pause(stop, min(2 ** attempt, 60)):
                raise Stopped()
        for it in its:
            name = it.path.rsplit("/", 1)[-1]
            full = os.path.join(ddir, name)
            if not ok and not os.path.exists(full):
                errs.append(f"{it.path}: ascp: {last_err}")
                prog.end_file(it.path, False)
                continue
            try:
                n = os.path.getsize(full)
            except OSError:
                errs.append(f"{it.path}: not written by ascp ({last_err or 'no error given'})")
                prog.end_file(it.path, False)
                continue
            if it.size is not None and (n != it.size if not it.approx else abs(n - it.size) > 0.02 * it.size):
                errs.append(f"{it.path}: {n:,} bytes on disk, the host has {it.size:,}")
                prog.end_file(it.path, False)
                continue
            _forget(ver, it.path)
            waited[0] += _settle_wait(full, stop, ver, max(0.0, SETTLE_WAIT_MAX - waited[0]))   # (its mtime is never
            if stop.is_set():                             # set; at most SETTLE_WAIT_MAX in all for a file list)
                raise Stopped()
            before = _begin(full, ver)
            chk = _check(it.path, full, sums, stop)
            if chk.get("ok") is False:
                errs.append(f"{it.path}: " + (f"does not read as an image ({chk.get('why')})" if chk.get("by") == "decode"
                                              else f"{chk['algo']} does not match the published checksum"))
                prog.end_file(it.path, False)
                continue
            if it.approx:
                chk.setdefault("note", "size within 2 % of the listing's rounded size")
            _remember(ver, it.path, full, _ver_tag(chk), before)
            _record(manifest, it.path, full, n, chk, "aspera", f"{aspera_host()}:{remote_path(eid, it.path)}")
            prog.end_file(it.path, True)

    if n_sess > 1 and len(units) > 1:
        log(f"[empiar] aspera: {len(units)} file lists, {min(n_sess, len(units))} ascp sessions at once")
    with ThreadPoolExecutor(max_workers=min(n_sess, len(units)) or 1, thread_name_prefix="empiar-ascp") as pool:
        futs = [pool.submit(one, gi, d, its) for gi, (d, its) in enumerate(units)]
        first = None
        for f in futs:
            try:
                f.result()
            except BaseException as e:                    # noqa: BLE001 - the first one raised after all ended
                first = first or e
        if first is not None:
            raise first
    shutil.rmtree(work, ignore_errors=True)
    return errs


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


# ------------------------------------------------------------------------------------------------- the job
@dataclass
class DownloadEMPIARSettings:
    entry: str = ""                     # the EMPIAR entry: 10204 or EMPIAR-10204
    files: tuple = ()                   # what to fetch, relative to the entry's folder: folders (data) or patterns
                                        # (data/*.tif, **/*gain*; * also crosses folders); empty: the whole entry
    exclude: tuple = ()                 # patterns left out (e.g. *.jpg)
    first_n: int = 0                    # only the first N movies (by name) of the selection, for a quick try, with
                                        # every other file (gain references, metadata) except those of the movies left
                                        # out; 0: all
    best_n: int = 0                     # only the N best movies / micrographs by the entry's own metadata (rank_by): the
                                        # most deposited particles first, then the finest CTF fit; 0: all
    rank_by: tuple = ()                 # the entry's RELION star files that rank them (paths in the entry, e.g.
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
        if not a.yes and input("Download now? [y/N] ").strip().lower() not in ("y", "yes"):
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
