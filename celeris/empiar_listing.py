# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Download from EMPIAR (empiar.py), what an entry holds: EBI's index pages read and cached (Lister), the tree walked,
movies recognised, deposited micrograph names and metadata, the files a selection takes."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "empiar")          # (this file's code runs in empiar's namespace: modparts.include)

import contextlib
import fnmatch
import html
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import tutorial as _tut
from .empiar_entry import (
    CHECKSUM_FILE, DownloadError, JOB_LIST_TRIES, JOB_LIST_WAIT_S, LISTING, LIST_TRIES, LIST_WAIT_MAX_S,
    LIST_WAIT_S, MAX_DIRS, MOVIE_EXT, Stopped, TIMEOUT_S, _urlopen, entry_id, http_root)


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
            elif not found and rel == "data":
                # an entry's data/ folder is never empty: a whole page listing nothing there, asked for the first time
                # (no last good listing), walked a 2 TB entry as its XML alone ("1 files (0 movies)") while EBI
                # refused about two of three connections - asked again, and refused when it stays empty
                why = "the data folder's listing came back empty"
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
